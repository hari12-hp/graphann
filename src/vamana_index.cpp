#include "vamana_index.h"
#include "distance.h"
#include "io_utils.h"
#include "timer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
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

std::pair<std::vector<VamanaIndex::Candidate>, uint32_t>
VamanaIndex::greedy_search(const float* query, uint32_t L, SearchMode mode,
                           float beta, float geo_gamma,
                           float phase1_delta_threshold,
                           uint32_t phase1_stall_k,
                           uint32_t utility_top_k) const {
    (void)beta;
    (void)geo_gamma;
    std::set<Candidate> candidate_set;
    std::vector<bool> visited(npts_, false);
    std::set<uint32_t> expanded;

    uint32_t dist_cmps = 0;

    float start_dist = compute_l2sq(query, get_vector(start_node_), dim_);
    dist_cmps++;
    candidate_set.insert({start_dist, start_node_});
    visited[start_node_] = true;

    uint32_t expanded_count = 0;
    bool phase1_active = (mode == SearchMode::Final);
    float prev_best_dist = std::numeric_limits<float>::infinity();
    uint32_t stall_iters = 0;

    while (true) {
        bool phase1 = phase1_active;

        uint32_t best_node = UINT32_MAX;
        float best_priority = std::numeric_limits<float>::infinity();
        float best_node_dist = std::numeric_limits<float>::infinity();

        for (const auto& [dist, id] : candidate_set) {
            if (expanded.find(id) != expanded.end())
                continue;

            float priority = dist;

            if (priority < best_priority) {
                best_priority = priority;
                best_node = id;
                best_node_dist = dist;
            }
        }

        if (best_node == UINT32_MAX)
            break;

        expanded.insert(best_node);
        expanded_count++;

        if (mode == SearchMode::Final && phase1_active) {
            if (std::isfinite(prev_best_dist)) {
                float delta = prev_best_dist - best_node_dist;
                if (delta < phase1_delta_threshold) {
                    stall_iters++;
                } else {
                    stall_iters = 0;
                }
                if (stall_iters >= phase1_stall_k) {
                    phase1_active = false;
                }
            }
            prev_best_dist = best_node_dist;
        }

        std::vector<uint32_t> neighbors;
        std::vector<float> utilities;
        {
            std::lock_guard<std::mutex> lock(locks_[best_node]);
            neighbors = graph_[best_node];
            if (best_node < edge_utility_.size()) {
                utilities = edge_utility_[best_node];
            }
        }

        if ((mode == SearchMode::OAP || phase1) && !neighbors.empty() && !utilities.empty()) {
            std::vector<size_t> order(neighbors.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return utilities[a] > utilities[b];
            });

            std::vector<uint32_t> reordered_neighbors;
            reordered_neighbors.reserve(neighbors.size());

            size_t topk = std::min<size_t>(utility_top_k, order.size());
            for (size_t i = 0; i < topk; i++) {
                reordered_neighbors.push_back(neighbors[order[i]]);
            }
            for (size_t i = topk; i < order.size(); i++) {
                reordered_neighbors.push_back(neighbors[order[i]]);
            }
            neighbors.swap(reordered_neighbors);
        }

        auto try_insert = [&](uint32_t nbr, float d) -> bool {
            if (candidate_set.size() < L) {
                candidate_set.insert({d, nbr});
                return true;
            }
            auto worst = std::prev(candidate_set.end());
            if (d < worst->first) {
                candidate_set.erase(worst);
                candidate_set.insert({d, nbr});
                return true;
            }
            return false;
        };

        size_t topk = std::min<size_t>(utility_top_k, neighbors.size());
        bool improved_from_topk = false;

        for (size_t ei = 0; ei < topk; ei++) {
            uint32_t nbr = neighbors[ei];
            if (visited[nbr])
                continue;
            visited[nbr] = true;

            float d = compute_l2sq(query, get_vector(nbr), dim_);
            dist_cmps++;
            improved_from_topk = try_insert(nbr, d) || improved_from_topk;
        }

        bool need_fallback = !phase1 || candidate_set.size() < L || improved_from_topk;
        // In early phase-1 (before any stall is observed), keep full expansion
        // to preserve ranking stability. Once progress stalls, allow skipping
        // low-utility fallback expansions.
        if (phase1 && stall_iters == 0) {
            need_fallback = true;
        }
        if (!need_fallback)
            continue;

        std::vector<Candidate> fallback_candidates;
        fallback_candidates.reserve(neighbors.size() - topk);
        for (size_t ei = topk; ei < neighbors.size(); ei++) {
            uint32_t nbr = neighbors[ei];
            if (visited[nbr])
                continue;
            visited[nbr] = true;

            float d = compute_l2sq(query, get_vector(nbr), dim_);
            dist_cmps++;
            fallback_candidates.push_back({d, nbr});
        }

        // Fallback expansion is pure Euclidean (distance ascending).
        std::sort(fallback_candidates.begin(), fallback_candidates.end());
        for (const auto& [d, nbr] : fallback_candidates) {
            try_insert(nbr, d);
        }
    }

    std::vector<Candidate> results;
    results.reserve(candidate_set.size());
    for (const auto& [score_dist, id] : candidate_set) {
        float true_dist = compute_l2sq(query, get_vector(id), dim_);
        dist_cmps++;
        results.push_back({true_dist, id});
    }
    std::sort(results.begin(), results.end());
    return {results, dist_cmps};
}

// ============================================================================
// Robust Prune (Alpha-RNG Rule)
// ============================================================================

void VamanaIndex::robust_prune(uint32_t node, std::vector<Candidate>& candidates,
                               float alpha, uint32_t R) {
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [node](const Candidate& c) { return c.second == node; }),
        candidates.end());

    std::sort(candidates.begin(), candidates.end());

    std::vector<uint32_t> new_neighbors;
    new_neighbors.reserve(R);

    for (const auto& [dist_to_node, cand_id] : candidates) {
        if (new_neighbors.size() >= R)
            break;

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
    edge_utility_[node].assign(graph_[node].size(), 0.0f);
}

void VamanaIndex::compute_adaptive_degree_limits(uint32_t base_R) {
    node_degree_limits_.assign(npts_, base_R);

    std::vector<float> densities(npts_, 0.0f);
    for (uint32_t u = 0; u < npts_; u++) {
        if (graph_[u].empty())
            continue;
        float sum = 0.0f;
        for (uint32_t v : graph_[u]) {
            sum += std::sqrt(compute_l2sq(get_vector(u), get_vector(v), dim_));
        }
        densities[u] = sum / graph_[u].size();
    }

    std::vector<float> nonzero = densities;
    nonzero.erase(std::remove_if(nonzero.begin(), nonzero.end(),
                                 [](float x) { return x <= 0.0f; }),
                  nonzero.end());
    if (nonzero.empty())
        return;

    std::nth_element(nonzero.begin(), nonzero.begin() + nonzero.size() / 2,
                     nonzero.end());
    float median_density = nonzero[nonzero.size() / 2];

    uint32_t dense_R = std::max<uint32_t>(1, static_cast<uint32_t>(std::round(0.7f * base_R)));
    uint32_t sparse_R = std::max<uint32_t>(dense_R, static_cast<uint32_t>(std::round(1.3f * base_R)));

    for (uint32_t u = 0; u < npts_; u++) {
        if (densities[u] <= 0.0f)
            continue;
        node_degree_limits_[u] = (densities[u] <= median_density) ? dense_R : sparse_R;
    }
}

void VamanaIndex::recompute_node_average_edge_lengths() {
    node_avg_edge_len_.assign(npts_, 0.0f);
    for (uint32_t u = 0; u < npts_; u++) {
        if (graph_[u].empty())
            continue;
        float sum = 0.0f;
        for (uint32_t v : graph_[u]) {
            sum += std::sqrt(compute_l2sq(get_vector(u), get_vector(v), dim_));
        }
        node_avg_edge_len_[u] = sum / graph_[u].size();
    }
}

void VamanaIndex::compute_edge_utilities(const std::string& replay_queries_path,
                                         float epsilon) {
    edge_utility_.assign(npts_, {});
    for (uint32_t u = 0; u < npts_; u++) {
        edge_utility_[u].assign(graph_[u].size(), 0.0f);
    }

    if (replay_queries_path.empty()) {
        recompute_node_average_edge_lengths();
        return;
    }

    FloatMatrix replay = load_fbin(replay_queries_path);
    if (replay.dims != dim_) {
        throw std::runtime_error("Replay query dim mismatch: " +
                                 std::to_string(replay.dims) + " vs " +
                                 std::to_string(dim_));
    }

    uint32_t replay_L = std::min<uint32_t>(100, std::max<uint32_t>(20, npts_ > 0 ? 32 : 20));

    for (uint32_t qi = 0; qi < replay.npts; qi++) {
        const float* query = replay.row(qi);

        std::set<Candidate> candidate_set;
        std::vector<bool> visited(npts_, false);
        std::set<uint32_t> expanded;

        float d0 = compute_l2sq(query, get_vector(start_node_), dim_);
        candidate_set.insert({d0, start_node_});
        visited[start_node_] = true;

        while (true) {
            uint32_t best = UINT32_MAX;
            float best_dist = std::numeric_limits<float>::infinity();
            for (const auto& [d, id] : candidate_set) {
                if (expanded.find(id) == expanded.end()) {
                    best = id;
                    best_dist = d;
                    break;
                }
            }
            if (best == UINT32_MAX)
                break;
            expanded.insert(best);

            const auto& nbrs = graph_[best];
            for (size_t i = 0; i < nbrs.size(); i++) {
                uint32_t v = nbrs[i];
                float dv = compute_l2sq(query, get_vector(v), dim_);
                float gain = best_dist - dv;
                if (gain > epsilon) {
                    edge_utility_[best][i] += gain;
                }

                if (!visited[v]) {
                    visited[v] = true;
                    if (candidate_set.size() < replay_L) {
                        candidate_set.insert({dv, v});
                    } else {
                        auto worst = std::prev(candidate_set.end());
                        if (dv < worst->first) {
                            candidate_set.erase(worst);
                            candidate_set.insert({dv, v});
                        }
                    }
                }
            }
        }
    }

    float inv = replay.npts > 0 ? 1.0f / replay.npts : 1.0f;
    for (uint32_t u = 0; u < npts_; u++) {
        for (float& util : edge_utility_[u]) {
            util *= inv;
        }
    }

    recompute_node_average_edge_lengths();
}

// ============================================================================
// Build
// ============================================================================

void VamanaIndex::build(const std::string& data_path, uint32_t R, uint32_t L,
                        float alpha, float gamma,
                        const std::string& replay_queries_path,
                        float utility_epsilon) {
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

    graph_.resize(npts_);
    edge_utility_.assign(npts_, {});
    node_degree_limits_.assign(npts_, R);
    node_avg_edge_len_.assign(npts_, 0.0f);
    locks_ = std::vector<std::mutex>(npts_);

    std::mt19937 rng(42);
    start_node_ = rng() % npts_;
    std::cout << "  Start node: " << start_node_ << std::endl;

    std::vector<uint32_t> perm(npts_);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    uint32_t gamma_R = static_cast<uint32_t>(gamma * R);
    std::cout << "Building index (R=" << R << ", L=" << L
              << ", alpha=" << alpha << ", gamma=" << gamma
              << ", gammaR=" << gamma_R << ")..." << std::endl;

    Timer build_timer;

    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t idx = 0; idx < npts_; idx++) {
        uint32_t point = perm[idx];

        auto [candidates, _dist_cmps] = greedy_search(get_vector(point), L,
                                                      SearchMode::Baseline,
                                                      0.0f, 0.0f, 0.0f, 0, 0);

        robust_prune(point, candidates, alpha, R);

        for (uint32_t nbr : graph_[point]) {
            std::lock_guard<std::mutex> lock(locks_[nbr]);

            graph_[nbr].push_back(point);
            edge_utility_[nbr].push_back(0.0f);

            if (graph_[nbr].size() > gamma_R) {
                std::vector<Candidate> nbr_candidates;
                nbr_candidates.reserve(graph_[nbr].size());
                for (uint32_t nn : graph_[nbr]) {
                    float d = compute_l2sq(get_vector(nbr), get_vector(nn), dim_);
                    nbr_candidates.push_back({d, nn});
                }
                robust_prune(nbr, nbr_candidates, alpha, R);
            }
        }

        if (idx % 10000 == 0) {
            #pragma omp critical
            {
                std::cout << "\r  Inserted " << idx << " / " << npts_
                          << " points" << std::flush;
            }
        }
    }

    compute_adaptive_degree_limits(R);
    #pragma omp parallel for schedule(dynamic, 256)
    for (uint32_t node = 0; node < npts_; node++) {
        std::vector<Candidate> candidates;
        candidates.reserve(graph_[node].size());
        for (uint32_t nbr : graph_[node]) {
            float d = compute_l2sq(get_vector(node), get_vector(nbr), dim_);
            candidates.push_back({d, nbr});
        }
        robust_prune(node, candidates, alpha, node_degree_limits_[node]);
    }

    compute_edge_utilities(replay_queries_path, utility_epsilon);

    double build_time = build_timer.elapsed_seconds();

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

SearchResult VamanaIndex::search(const float* query, uint32_t K, uint32_t L,
                                 SearchMode mode, float beta,
                                 float geo_gamma,
                                 float phase1_delta_threshold,
                                 uint32_t phase1_stall_k,
                                 uint32_t utility_top_k) const {
    if (L < K) L = K;

    Timer t;
    auto [candidates, dist_cmps] = greedy_search(
        query, L, mode, beta, geo_gamma, phase1_delta_threshold,
        phase1_stall_k, utility_top_k);
    double latency = t.elapsed_us();

    SearchResult result;
    result.dist_cmps = dist_cmps;
    result.latency_us = latency;
    result.ids.reserve(K);
    for (uint32_t i = 0; i < K && i < candidates.size(); i++) {
        result.ids.push_back(candidates[i].second);
    }
    return result;
}

// ============================================================================
// Save / Load
// ============================================================================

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

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg = graph_[i].size();
        if (deg > 0) {
            out.write(reinterpret_cast<const char*>(edge_utility_[i].data()),
                      deg * sizeof(float));
        }
    }

    out.write(reinterpret_cast<const char*>(node_avg_edge_len_.data()),
              npts_ * sizeof(float));

    std::cout << "Index saved to " << path << std::endl;
}

void VamanaIndex::load(const std::string& index_path,
                       const std::string& data_path) {
    FloatMatrix mat = load_fbin(data_path);
    npts_ = mat.npts;
    dim_  = mat.dims;
    data_ = mat.data.release();
    owns_data_ = true;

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
    edge_utility_.assign(npts_, {});
    node_degree_limits_.assign(npts_, 0);
    node_avg_edge_len_.assign(npts_, 0.0f);
    locks_ = std::vector<std::mutex>(npts_);

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg;
        in.read(reinterpret_cast<char*>(&deg), 4);
        graph_[i].resize(deg);
        if (deg > 0) {
            in.read(reinterpret_cast<char*>(graph_[i].data()),
                    deg * sizeof(uint32_t));
        }
        edge_utility_[i].assign(deg, 0.0f);
        node_degree_limits_[i] = deg;
    }

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg = graph_[i].size();
        if (deg == 0)
            continue;
        std::streampos before = in.tellg();
        in.read(reinterpret_cast<char*>(edge_utility_[i].data()), deg * sizeof(float));
        if (!in.good()) {
            in.clear();
            in.seekg(before);
            for (uint32_t j = i; j < npts_; j++) {
                edge_utility_[j].assign(graph_[j].size(), 0.0f);
            }
            break;
        }
    }

    std::streampos before_avg = in.tellg();
    in.read(reinterpret_cast<char*>(node_avg_edge_len_.data()), npts_ * sizeof(float));
    if (!in.good()) {
        in.clear();
        in.seekg(before_avg);
        recompute_node_average_edge_lengths();
    }

    std::cout << "Index loaded: " << npts_ << " points, " << dim_
              << " dims, start=" << start_node_ << std::endl;
}
