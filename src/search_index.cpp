#include "vamana_index.h"
#include "io_utils.h"
#include "timer.h"

#include <algorithm>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <string>
#include <sstream>
#include <vector>
#include <cstdlib>

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --index <index_path>"
              << " --data <fbin_path>"
              << " --queries <query_fbin_path>"
              << " --gt <ground_truth_ibin_path>"
              << " --K <num_neighbors>"
              << " --L <comma_separated_L_values>"
              << " [--compute_edge_utilities]"
              << " [--refine_graph_oap]"
              << " [--oap_lambda <0.7>]"
              << " [--oap_beta <0.2>]"
              << " [--oap_phase1_L <20>]"
              << " [--oap_skip_prob <0.15>]"
              << " [--R <graph_max_degree_hint=32>]"
              << std::endl;
}

// Parse comma-separated L values like "10,20,50,100"
static std::vector<uint32_t> parse_L_values(const std::string& s) {
    std::vector<uint32_t> values;
    std::istringstream stream(s);
    std::string token;
    while (std::getline(stream, token, ',')) {
        values.push_back(std::atoi(token.c_str()));
    }
    std::sort(values.begin(), values.end());
    return values;
}

// Compute recall@K: fraction of true top-K neighbors found in result
static double compute_recall(const std::vector<uint32_t>& result,
                             const uint32_t* gt, uint32_t K) {
    uint32_t found = 0;
    for (uint32_t i = 0; i < K && i < result.size(); i++) {
        for (uint32_t j = 0; j < K; j++) {
            if (result[i] == gt[j]) {
                found++;
                break;
            }
        }
    }
    return (double)found / K;
}

int main(int argc, char** argv) {
    std::string index_path, data_path, query_path, gt_path, L_str;
    uint32_t K = 10;
    bool compute_edge_utilities = false;
    bool refine_graph_oap = false;
    float oap_lambda = 0.7f;
    float oap_beta = 0.2f;
    uint32_t oap_phase1_L = 20;
    float oap_skip_prob = 0.15f;
    uint32_t R_hint = 32;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--index" && i + 1 < argc)    index_path = argv[++i];
        else if (arg == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (arg == "--queries" && i + 1 < argc) query_path = argv[++i];
        else if (arg == "--gt" && i + 1 < argc)   gt_path = argv[++i];
        else if (arg == "--K" && i + 1 < argc)    K = std::atoi(argv[++i]);
        else if (arg == "--L" && i + 1 < argc)    L_str = argv[++i];
        else if (arg == "--compute_edge_utilities") compute_edge_utilities = true;
        else if (arg == "--refine_graph_oap") refine_graph_oap = true;
        else if (arg == "--oap_lambda" && i + 1 < argc) oap_lambda = std::atof(argv[++i]);
        else if (arg == "--oap_beta" && i + 1 < argc) oap_beta = std::atof(argv[++i]);
        else if (arg == "--oap_phase1_L" && i + 1 < argc) oap_phase1_L = std::atoi(argv[++i]);
        else if (arg == "--oap_skip_prob" && i + 1 < argc) oap_skip_prob = std::atof(argv[++i]);
        else if (arg == "--R" && i + 1 < argc) R_hint = std::atoi(argv[++i]);
        else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (index_path.empty() || data_path.empty() || query_path.empty() ||
        gt_path.empty() || L_str.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::vector<uint32_t> L_values = parse_L_values(L_str);
    if (L_values.empty()) {
        std::cerr << "Error: no L values provided." << std::endl;
        return 1;
    }

    // --- Load index ---
    std::cout << "Loading index..." << std::endl;
    VamanaIndex index;
    index.load(index_path, data_path);

    if (compute_edge_utilities || refine_graph_oap) {
        std::cout << "Running OAP preprocessing..." << std::endl;
        auto utilities = index.compute_edge_utilities();
        if (compute_edge_utilities) {
            std::cout << "  compute_edge_utilities: done." << std::endl;
        }
        if (refine_graph_oap) {
            std::cout << "  refine_graph_oap: lambda=" << oap_lambda
                      << ", R=" << R_hint << ", K=" << K
                      << " (safety keeps >= max(R/3, K) edges)" << std::endl;
            index.refine_graph_oap(utilities, R_hint, K, oap_lambda);
            index.set_oap_search_params(oap_beta, oap_phase1_L, oap_skip_prob);
            std::cout << "  oap_search_params: beta=" << oap_beta
                      << ", phase1_L=" << oap_phase1_L
                      << ", skip_prob=" << oap_skip_prob << std::endl;
        }
    }

    // --- Load queries ---
    std::cout << "Loading queries from " << query_path << "..." << std::endl;
    FloatMatrix queries = load_fbin(query_path);
    std::cout << "  Queries: " << queries.npts << " x " << queries.dims << std::endl;

    if (queries.dims != index.get_dim()) {
        std::cerr << "Error: query dimension (" << queries.dims
                  << ") != index dimension (" << index.get_dim() << ")" << std::endl;
        return 1;
    }

    // --- Load ground truth ---
    std::cout << "Loading ground truth from " << gt_path << "..." << std::endl;
    IntMatrix gt = load_ibin(gt_path);
    std::cout << "  Ground truth: " << gt.npts << " x " << gt.dims << std::endl;

    if (gt.npts != queries.npts) {
        std::cerr << "Error: ground truth rows (" << gt.npts
                  << ") != number of queries (" << queries.npts << ")" << std::endl;
        return 1;
    }
    if (gt.dims < K) {
        std::cerr << "Warning: ground truth has " << gt.dims
                  << " neighbors per query but K=" << K << std::endl;
        K = gt.dims;
    }

    uint32_t nq = queries.npts;

    // --- Run search for each L value ---
    std::cout << "\n=== Search Results (K=" << K << ") ===" << std::endl;
    std::cout << std::setw(8) << "L"
              << std::setw(14) << "Recall@" + std::to_string(K)
              << std::setw(16) << "Avg Dist Cmps"
              << std::setw(18) << "Avg Latency (us)"
              << std::setw(18) << "P99 Latency (us)"
              << std::endl;
    std::cout << std::string(74, '-') << std::endl;

    for (uint32_t L : L_values) {
        std::vector<double> recalls(nq);
        std::vector<uint32_t> dist_cmps(nq);
        std::vector<double> latencies(nq);

        #pragma omp parallel for schedule(dynamic, 16)
        for (uint32_t q = 0; q < nq; q++) {
            SearchResult res = index.search(queries.row(q), K, L);

            recalls[q] = compute_recall(res.ids, gt.row(q), K);
            dist_cmps[q] = res.dist_cmps;
            latencies[q] = res.latency_us;
        }

        // Aggregate statistics
        double avg_recall = std::accumulate(recalls.begin(), recalls.end(), 0.0) / nq;
        double avg_cmps = (double)std::accumulate(dist_cmps.begin(), dist_cmps.end(), 0ULL) / nq;
        double avg_lat = std::accumulate(latencies.begin(), latencies.end(), 0.0) / nq;

        // P99 latency
        std::sort(latencies.begin(), latencies.end());
        double p99_lat = latencies[(size_t)(0.99 * nq)];

        std::cout << std::setw(8) << L
                  << std::setw(14) << std::fixed << std::setprecision(4) << avg_recall
                  << std::setw(16) << std::fixed << std::setprecision(1) << avg_cmps
                  << std::setw(18) << std::fixed << std::setprecision(1) << avg_lat
                  << std::setw(18) << std::fixed << std::setprecision(1) << p99_lat
                  << std::endl;
    }

    std::cout << "\nDone." << std::endl;
    return 0;
}
