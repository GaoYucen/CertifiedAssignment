#include "graph.h"
#include "hungarian.h"
std::chrono::microseconds duration{0};
std::chrono::microseconds old_duration{0};
std::chrono::high_resolution_clock::time_point start_time;
std::chrono::high_resolution_clock::time_point end_time;

int old_matching_size{0};
double average_time{0};
int matching_size{0};
int delta_matching_size{0};
int useful_search{0};
int useless_search{0};
int change_num_of_threads{0};
int turn_on_mode{1};
int not_change_side{0};

int flag_left = 1;
int max_thread = 1;
int old_exposed = 0;
bool in_mode = false;
bool change_mode = false;
double time_flag;
double L_average_time = 0;
double R_average_time = 0;
double L_average_time_mode = 0;
double R_average_time_mode = 0;
bool perfect = false;
int time_flag_x = 3;


// Dual Label Initialization
void initialize_label(Graph& G, std::vector<int>& L, std::vector<int>& label){
    for(auto k:L){
        int start_edge = G.rowOffsets[k];
        int end_edge = G.rowOffsets[k + 1];
        int max_weight = 0;
        for (int j = start_edge; j < end_edge; j++) {
            int current_weight = G.weights[j];
            if(current_weight > max_weight){
                max_weight = current_weight;
            }
        }
        label[k] = max_weight;
    }
}


// Verify the feasibility of final label values
bool verify_label(Graph& G, std::vector<int>& label){
    for(int i=0; i<G.rowOffsets.size()-1; i++){
        int start_edge = G.rowOffsets[i];
        int end_edge = G.rowOffsets[i + 1];
        for (int j = start_edge; j < end_edge; j++) {
            int second_node = G.columnIndices[j];
            int current_weight = G.weights[j];
            if (label[i] + label[second_node] - current_weight < 0){
                std::cout << "label [" << i <<"] = " <<label[i]<< " label [" << second_node << "] = "
                          << label[second_node] << " weight =" << current_weight << std::endl;
                return false;
            }
        }
    }
    return true;
}


// Load Graph from Edge Test File
bool buildGraphFromEdgeList(const std::string& path, Graph& GW) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "Failed to open " << path << "\n";
        return false;
    }

    int u, v, w;
    int max_id = -1;
    std::vector<std::tuple<int, int, int>> edges;
    edges.reserve(1 << 20); // reserve ~1M edges

    while (in >> u >> v >> w) {
        edges.emplace_back(u, v, w);
        if (u > max_id) max_id = u;
        if (v > max_id) max_id = v;
    }

    in.close();
    if (max_id < 0) {
        std::cerr << "No edges read from " << path << "\n";
        return false;
    }

    GW = Graph(max_id + 1);
    for (auto& [u, v, w] : edges) {
        GW.addWeightedEdge(u, v, w);
    }
    GW.buildCSRFromWeightedAdjList();
    return true;
}


template<class Fn> static inline void for_each_neighbor_CSR(const Graph& G, int u, const Fn& fn) {
    const auto& row = G.rowOffsets;      // size: num_nodes + 1
    const auto& col = G.columnIndices;   // size: #edges
    for (int e = row[u]; e < row[u + 1]; ++e) fn(col[e]);
}


// Bipartite Partition
std::pair<std::vector<int>, std::vector<int>> extractBipartitePartitions(const Graph& G) {
    const int n = G.num_of_nodes;
    std::vector<int> color(n, -1);
    std::queue<int> q;

    for (int s = 0; s < n; ++s) {
        if (color[s] != -1) continue;
        color[s] = 0;
        q.push(s);

        while (!q.empty()) {
            int u = q.front(); q.pop();
            for_each_neighbor_CSR(G, u, [&](int v) {
                if (color[v] == -1) {
                    color[v] = color[u] ^ 1;   // alternate colors
                    q.push(v);
                } else if (color[v] == color[u]) {
                    throw std::runtime_error(
                            "Graph is not bipartite (odd cycle detected)."
                    );
                }
            });
        }
    }

    // Collect both sides
    std::vector<int> L, R;
    L.reserve(n);
    R.reserve(n);
    for (int i = 0; i < n; ++i) {
        if (color[i] == 0)      L.push_back(i);
        else if (color[i] == 1) R.push_back(i);
    }
    return {L, R};
}


// Compute the total weight of final MWPM
long long matchingWeight(const Graph& G, const std::vector<int>& M) {
    long long total = 0;
    const int N = static_cast<int>(M.size());
    for (int u = 0; u < N; ++u) {
        int v = M[u];
        if (v < 0) continue;         // u is unmatched
        if (u > v) continue;         // count each edge once

        int w = -1;
        auto it = G.adjListsW.find(u);
        if (it != G.adjListsW.end()) {
            for (const auto& [nbr, wt] : it->second) {
                if (nbr == v) { w = wt; break; }
            }
        }

        if (w == -1) {
            std::cerr << "Warning: matching edge (" << u << "," << v << ") not found in graph.\n";
            continue;
        }
        total += w;
    }
    return total;
}

