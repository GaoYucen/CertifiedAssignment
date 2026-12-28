#ifndef HUNGRIAN_HUNGARIAN_H
#define HUNGRIAN_HUNGARIAN_H

#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <fstream>

extern std::chrono::microseconds duration;
extern std::chrono::microseconds old_duration;
extern std::chrono::high_resolution_clock::time_point start_time;
extern std::chrono::high_resolution_clock::time_point end_time;
extern std::chrono::microseconds accumulated_time;
extern int matching_size;
extern int delta_matching_size;
extern int time_flag_x;
extern int not_change_side;
extern bool perfect;
extern int useful_search;
extern int useless_search;
extern int old_matching_size;
extern double average_time;
extern int flag_left;
extern int max_thread;
extern int old_exposed;
extern bool in_mode;
extern bool change_mode;
extern double time_flag;
extern double L_average_time;
extern double R_average_time;
extern double L_average_time_mode;
extern double R_average_time_mode;
extern int change_num_of_threads;
extern int turn_on_mode;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Some functions
void initialize_label(Graph& G, std::vector<int>& L, std::vector<int>& label);
bool verify_label(Graph& G, std::vector<int>& label);
bool buildGraphFromEdgeList(const std::string& path, Graph& GW);
template<class Fn> static inline void for_each_neighbor_CSR(const Graph& G, int u, const Fn& fn);
std::pair<std::vector<int>, std::vector<int>> extractBipartitePartitions(const Graph& G);
long long matchingWeight(const Graph& G, const std::vector<int>& M);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Core functions of X-Wim
void x_wim_find_biparatite_MWPM(Graph& G, std::vector<int>& M, std::vector<int>& L, std::vector<int>& label, std::vector<int>& R);
void find_multiple_augmenting_paths(Graph& G, std::vector<int>& M, std::vector<int>& L, std::vector<int>& label, std::vector<int>& R,
                            std::vector<std::atomic<int>>& check,
                            std::vector<std::vector<int>>& threads_delta,
                            std::vector<std::vector<int>>& is_even,
                            std::vector<std::vector<int>>& slacks,
                            std::vector<std::vector<int>>& tree_nodes,
                            std::vector<std::vector<int>>& parent,
                            std::vector<int>& delta, int& num_of_threads,
                            std::vector<std::vector<int>>& q1,
                            std::vector<std::vector<int>>& q2,
                            std::vector<std::vector<bool>>& in_queues,
                            std::vector<std::vector<int>>& all_paths, std::vector<int>& all_paths_size);
void add_path_to_collection(const std::vector<int>& parent, int target_v, int target, std::vector<int>& path_collection, int& path_size);

#endif //HUNGRIAN_HUNGARIAN_H
