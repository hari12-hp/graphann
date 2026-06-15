#include "vamana_index.h"
#include "distance.h"
#include "io_utils.h"
#include "timer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <cstdlib>

// ============================================================================
// Destructor
// ============================================================================

VamanaIndex::~VamanaIndex() {
    if (owns_data_ && data_) {
        std::free(data_);
        data_ = nullptr;
    }
}

// ============================================================================
// Greedy Search
// ============================================================================
// Beam search starting from start_node_. Maintains a candidate set of at most
// L nodes, always expanding the closest unvisited node. Returns when no
// unvisited candidates remain.
//
// Uses std::set<Candidate> as an ordered container — simple, correct, and
// easy for students to understand and modify.

std::pair<std::vector<VamanaIndex::Candidate>, uint32_t>
VamanaIndex::greedy_search(const float* query, uint32_t L) const {
    std::set<Candidate> candidate_set;
    std::vector<bool> visited(npts_, false);
    std::vector<bool> expanded(npts_, false);
    std::vector<float> priority(npts_, std::numeric_limits<float>::infinity());
    uint32_t dist_cmps = 0;
    uint32_t expanded_count = 0;

    float start_dist = compute_l2sq(query, get_vector(start_node_), dim_);
    dist_cmps++;
    candidate_set.insert({start_dist, start_node_});
    visited[start_node_] = true;
    priority[start_node_] = start_dist;

    std::mt19937 rng(1234567u + start_node_);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    while (true) {
        bool phase1_weighted = oap_bias_enabled_ && !edge_utilities_.empty() &&
                               expanded_count < oap_phase1_L_;
        uint32_t best_node = UINT32_MAX;
        float best_pr = std::numeric_limits<float>::infinity();
        for (const auto& [dist, id] : candidate_set) {
            if (expanded[id]) continue;
            float pr = phase1_weighted ? priority[id] : dist;
            if (pr < best_pr) {
                best_pr = pr;
                best_node = id;
            }
        }
        if (best_node == UINT32_MAX) break;
        expanded[best_node] = true;
        expanded_count++;

        std::vector<uint32_t> neighbors;
        {
            std::lock_guard<std::mutex> lock(locks_[best_node]);
            neighbors = graph_[best_node];
        }
        for (size_t ni = 0; ni < neighbors.size(); ni++) {
            uint32_t nbr = neighbors[ni];
            if (visited[nbr]) continue;

            float utility = 0.0f;
            if (phase1_weighted &&
                best_node < edge_utilities_.size() &&
                ni < edge_utilities_[best_node].size()) {
                utility = edge_utilities_[best_node][ni];
                float tau = (best_node < tau_per_node_.size()) ? tau_per_node_[best_node] : 0.0f;
                if (utility < tau && uni(rng) < oap_skip_low_utility_prob_) {
                    continue;  // soft skip low-utility edge in phase 1
                }
            }

            visited[nbr] = true;
            float d = compute_l2sq(query, get_vector(nbr), dim_);
            dist_cmps++;
            priority[nbr] = d - (phase1_weighted ? oap_beta_ * utility : 0.0f);

            if (candidate_set.size() < L) {
                candidate_set.insert({d, nbr});
            } else {
                auto worst = std::prev(candidate_set.end());
                if (d < worst->first) {
                    candidate_set.erase(worst);
                    candidate_set.insert({d, nbr});
                }
            }
        }
    }

    std::vector<Candidate> results(candidate_set.begin(), candidate_set.end());
    return {results, dist_cmps};
}

// ============================================================================
// Robust Prune (Alpha-RNG Rule)
// ============================================================================
// Given a node and a set of candidates, greedily select neighbors that are
// "diverse" — a candidate c is added only if it's not too close to any
// already-selected neighbor (within a factor of alpha).
//
// Formally: add c if for ALL already-chosen neighbors n:
//     dist(node, c) <= alpha * dist(c, n)
//
// This ensures good graph navigability by keeping some long-range edges
// (alpha > 1 makes it easier for a candidate to survive pruning).

void VamanaIndex::robust_prune(uint32_t node, std::vector<Candidate>& candidates,
                               float alpha, uint32_t R) {
    // Remove self from candidates if present
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [node](const Candidate& c) { return c.second == node; }),
        candidates.end());

    // Sort by distance to node (ascending)
    std::sort(candidates.begin(), candidates.end());

    std::vector<uint32_t> new_neighbors;
    new_neighbors.reserve(R);

    for (const auto& [dist_to_node, cand_id] : candidates) {
        if (new_neighbors.size() >= R)
            break;

        // Check alpha-RNG condition against all already-selected neighbors
        bool keep = true;
        for (uint32_t selected : new_neighbors) {
            float dist_cand_to_selected =
                compute_l2sq(get_vector(cand_id), get_vector(selected), dim_);
            if (dist_to_node > alpha * dist_cand_to_selected) {
                keep = false;
                break;
            }
        }

        if (keep)
            new_neighbors.push_back(cand_id);
    }

    graph_[node] = std::move(new_neighbors);
}

// ============================================================================
// Build
// ============================================================================

void VamanaIndex::build(const std::string& data_path, uint32_t R, uint32_t L,
                        float alpha, float gamma) {
    // --- Load data ---
    std::cout << "Loading data from " << data_path << "..." << std::endl;
    FloatMatrix mat = load_fbin(data_path);
    npts_ = mat.npts;
    dim_  = mat.dims;
    data_ = mat.data.release();
    owns_data_ = true;

    std::cout << "  Points: " << npts_ << ", Dimensions: " << dim_ << std::endl;

    if (L < R) {
        std::cerr << "Warning: L (" << L << ") < R (" << R
                  << "). Setting L = R." << std::endl;
        L = R;
    }

    // --- Initialize empty graph and per-node locks ---
    graph_.resize(npts_);
    locks_ = std::vector<std::mutex>(npts_);

    // --- Pick random start node ---
    std::mt19937 rng(42);  // fixed seed for reproducibility
    start_node_ = rng() % npts_;
    std::cout << "  Start node: " << start_node_ << std::endl;

    // --- Create random insertion order ---
    std::vector<uint32_t> perm(npts_);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    // --- Build graph: parallel insertion with per-node locking ---
    uint32_t gamma_R = static_cast<uint32_t>(gamma * R);
    std::cout << "Building index (R=" << R << ", L=" << L
              << ", alpha=" << alpha << ", gamma=" << gamma
              << ", gammaR=" << gamma_R << ")..." << std::endl;

    Timer build_timer;

    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t idx = 0; idx < npts_; idx++) {
        uint32_t point = perm[idx];

        // Step 1: Search for this point in the current graph to find candidates
        auto [candidates, _dist_cmps] = greedy_search(get_vector(point), L);

        // Step 2: Prune candidates to get this point's neighbors
        // We don't need to lock graph_[point] here because each point appears
        // exactly once in the permutation — only this thread writes to it now.
        robust_prune(point, candidates, alpha, R);

        // Step 3: Add backward edges from each new neighbor back to this point
        for (uint32_t nbr : graph_[point]) {
            std::lock_guard<std::mutex> lock(locks_[nbr]);

            // Add backward edge
            graph_[nbr].push_back(point);

            // Step 4: If neighbor's degree exceeds gamma*R, prune its neighborhood
            if (graph_[nbr].size() > gamma_R) {
                // Build candidate list from current neighbors of nbr
                std::vector<Candidate> nbr_candidates;
                nbr_candidates.reserve(graph_[nbr].size());
                for (uint32_t nn : graph_[nbr]) {
                    float d = compute_l2sq(get_vector(nbr), get_vector(nn), dim_);
                    nbr_candidates.push_back({d, nn});
                }
                robust_prune(nbr, nbr_candidates, alpha, R);
            }
        }

        // Progress reporting (from one thread only)
        if (idx % 10000 == 0) {
            #pragma omp critical
            {
                std::cout << "\r  Inserted " << idx << " / " << npts_
                          << " points" << std::flush;
            }
        }
    }

    double build_time = build_timer.elapsed_seconds();

    // Compute average degree
    size_t total_edges = 0;
    for (uint32_t i = 0; i < npts_; i++)
        total_edges += graph_[i].size();
    double avg_degree = (double)total_edges / npts_;

    std::cout << "\n  Build complete in " << build_time << " seconds."
              << std::endl;
    std::cout << "  Average out-degree: " << avg_degree << std::endl;
}

// ============================================================================
// Search
// ============================================================================

SearchResult VamanaIndex::search(const float* query, uint32_t K, uint32_t L) const {
    if (L < K) L = K;

    Timer t;
    auto [candidates, dist_cmps] = greedy_search(query, L);
    double latency = t.elapsed_us();

    // Return top-K results
    SearchResult result;
    result.dist_cmps = dist_cmps;
    result.latency_us = latency;
    result.ids.reserve(K);
    for (uint32_t i = 0; i < K && i < candidates.size(); i++) {
        result.ids.push_back(candidates[i].second);
    }
    return result;
}

void VamanaIndex::set_oap_search_params(float beta, uint32_t phase1_L, float skip_low_utility_prob) {
    oap_beta_ = std::max(0.0f, beta);
    oap_phase1_L_ = std::max<uint32_t>(1, phase1_L);
    oap_skip_low_utility_prob_ = std::min(1.0f, std::max(0.0f, skip_low_utility_prob));
    oap_bias_enabled_ = true;
}

std::vector<std::vector<float>> VamanaIndex::compute_edge_utilities() const {
    std::vector<std::vector<float>> utilities(npts_);

    #pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t i = 0; i < npts_; i++) {
        const auto& nbrs = graph_[i];
        utilities[i].resize(nbrs.size(), 1.0f);
        if (nbrs.empty()) continue;

        float dist_u = 0.0f;
        std::vector<float> dists(nbrs.size(), 0.0f);
        for (size_t k = 0; k < nbrs.size(); k++) {
            float d = compute_l2sq(get_vector(i), get_vector(nbrs[k]), dim_);
            dists[k] = d;
            dist_u += d;
        }
        dist_u /= static_cast<float>(nbrs.size());

        constexpr float eps = 0.01f;
        for (size_t k = 0; k < nbrs.size(); k++) {
            // Improvement-weighted utility:
            //   edge_utility += (dist_u - dist_v)
            // where dist_u is mean local distance and dist_v is this edge distance.
            // Higher utility means stronger local improvement.
            float improvement = dist_u - dists[k];
            utilities[i][k] = (improvement > eps) ? improvement : 0.0f;
        }
    }
    return utilities;
}

void VamanaIndex::refine_graph_oap(
    const std::vector<std::vector<float>>& utilities,
    uint32_t R,
    uint32_t K_min_after_prune,
    float lambda) {
    if (utilities.size() != graph_.size()) {
        throw std::runtime_error("OAP refine: utility size mismatch.");
    }

    size_t old_edges = 0;
    for (const auto& nbrs : graph_) old_edges += nbrs.size();
    edge_utilities_ = utilities;
    tau_per_node_.assign(npts_, 0.0f);
    size_t useful_edges = 0;
    size_t waste_edges = 0;

    #pragma omp parallel for schedule(dynamic, 256) reduction(+:useful_edges,waste_edges)
    for (uint32_t i = 0; i < npts_; i++) {
        const auto& nbrs = graph_[i];
        const auto& u = utilities[i];
        if (nbrs.empty() || u.size() != nbrs.size()) continue;

        float mean_u = 0.0f;
        for (float x : u) mean_u += x;
        mean_u /= static_cast<float>(u.size());
        float tau_u = 0.7f * mean_u;
        tau_per_node_[i] = tau_u;
        for (float x : u) {
            if (x >= tau_u) useful_edges++;
            else waste_edges++;
        }
    }
    size_t new_edges = old_edges; // soft bias: no edge removal
    size_t total_classified = useful_edges + waste_edges;
    std::cout << "OAP refine_graph_oap: edges " << old_edges
              << " -> " << new_edges << " ("
              << std::fixed << std::setprecision(2)
              << (old_edges ? (100.0 * new_edges / old_edges) : 0.0)
              << "% kept)" << std::endl;
    std::cout << "OAP edge utility summary: useful=" << useful_edges
              << ", waste=" << waste_edges
              << ", useful%="
              << std::fixed << std::setprecision(2)
              << (total_classified ? (100.0 * useful_edges / total_classified) : 0.0)
              << ", kept=" << new_edges
              << ", floor=max(R/3,K)=" << std::max<uint32_t>(R / 3, K_min_after_prune)
              << ", lambda=" << lambda << std::endl;
    oap_bias_enabled_ = true;
}

// ============================================================================
// Save / Load
// ============================================================================
// Binary format:
//   [uint32] npts
//   [uint32] dim
//   [uint32] start_node
//   For each node i in [0, npts):
//     [uint32] degree
//     [uint32 * degree] neighbor IDs

void VamanaIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open())
        throw std::runtime_error("Cannot open file for writing: " + path);

    out.write(reinterpret_cast<const char*>(&npts_), 4);
    out.write(reinterpret_cast<const char*>(&dim_), 4);
    out.write(reinterpret_cast<const char*>(&start_node_), 4);

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg = graph_[i].size();
        out.write(reinterpret_cast<const char*>(&deg), 4);
        if (deg > 0) {
            out.write(reinterpret_cast<const char*>(graph_[i].data()),
                      deg * sizeof(uint32_t));
        }
    }

    std::cout << "Index saved to " << path << std::endl;
}

void VamanaIndex::load(const std::string& index_path,
                       const std::string& data_path) {
    // Load data vectors
    FloatMatrix mat = load_fbin(data_path);
    npts_ = mat.npts;
    dim_  = mat.dims;
    data_ = mat.data.release();
    owns_data_ = true;

    // Load graph
    std::ifstream in(index_path, std::ios::binary);
    if (!in.is_open())
        throw std::runtime_error("Cannot open index file: " + index_path);

    uint32_t file_npts, file_dim;
    in.read(reinterpret_cast<char*>(&file_npts), 4);
    in.read(reinterpret_cast<char*>(&file_dim), 4);
    in.read(reinterpret_cast<char*>(&start_node_), 4);

    if (file_npts != npts_ || file_dim != dim_)
        throw std::runtime_error(
            "Index/data mismatch: index has " + std::to_string(file_npts) +
            "x" + std::to_string(file_dim) + ", data has " +
            std::to_string(npts_) + "x" + std::to_string(dim_));

    graph_.resize(npts_);
    locks_ = std::vector<std::mutex>(npts_);

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg;
        in.read(reinterpret_cast<char*>(&deg), 4);
        graph_[i].resize(deg);
        if (deg > 0) {
            in.read(reinterpret_cast<char*>(graph_[i].data()),
                    deg * sizeof(uint32_t));
        }
    }

    std::cout << "Index loaded: " << npts_ << " points, " << dim_
              << " dims, start=" << start_node_ << std::endl;
}
