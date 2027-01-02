#include "graph.h"
#include "hungarian.h"

void x_wim_find_biparatite_MWPM(Graph& G, std::vector<int>& M, std::vector<int>& L, std::vector<int>& label, std::vector<int>& R){

    // initialize arrays
    int num_of_threads = max_thread;
    std::vector<std::atomic<int>> check(G.num_of_nodes);
    for (int i = 0; i < G.num_of_nodes; i++) {
        check[i].store(0);
    }
    std::vector<std::vector<int>> threads_delta(num_of_threads,std::vector<int>(G.num_of_nodes, 0));
    std::vector<std::vector<int>> is_even(num_of_threads,std::vector<int>(G.num_of_nodes, -1));
    std::vector<std::vector<int>> slacks(num_of_threads,std::vector<int>(G.num_of_nodes, INT_MAX));
    std::vector<std::vector<int>> tree_nodes(num_of_threads,std::vector<int>(G.num_of_nodes, -1));
    std::vector<std::vector<int>> parent(num_of_threads,std::vector<int>(G.num_of_nodes, -1));
    std::vector<std::vector<int>> q1(num_of_threads,std::vector<int>(G.num_of_nodes, -1));
    std::vector<std::vector<int>> q2(num_of_threads,std::vector<int>(G.num_of_nodes, -1));
    std::vector<std::vector<bool>> in_queues(num_of_threads,std::vector<bool>(G.num_of_nodes, false));
    std::vector<std::vector<int>> all_paths(num_of_threads,std::vector<int>(G.num_of_nodes, -1));
    std::vector<int> all_paths_size(num_of_threads, 0);
    std::vector<int> delta(G.num_of_nodes, 0);

    while (true) {
        find_multiple_augmenting_paths(G, M, L, label, R, check,
                               threads_delta, is_even, slacks, tree_nodes, parent, delta,
                               num_of_threads, q1, q2, in_queues, all_paths, all_paths_size);
        if (perfect) {
            break;
        } else {
            // Augmenting the matching by using disjoint augmenting paths
            for (int t = 0; t < num_of_threads; t++) {
                int current_size = all_paths_size[t];
                for (int j = 0; j < current_size; j += 2) {
                    int node1 = all_paths[t][j];
                    int node2 = all_paths[t][j + 1];
                    M[node1] = node2;
                    M[node2] = node1;
                }
            }
        }
    }
}


void add_path_to_collection(const std::vector<int>& parent, int target_v, int target, std::vector<int>& path_collection, int& path_size) {
    path_collection[path_size] = target;
    path_size++;
    int v = target_v;
    while(v != -1){
        path_collection[path_size] = v;
        path_size++;
        v = parent[v];
    }
}


// Parallel search for multiple disjoint augmenting paths
void parallel_search(Graph& G, std::vector<int>& M, std::vector<int>& label, int begin, int end, int thread_index,
                    std::vector<std::vector<int>>& delta, std::vector<std::atomic<int>>& check,
                    std::vector<std::vector<int>>& is_even, std::vector<std::vector<int>>& slacks,
                    std::vector<int>& exposed, std::vector<int>& tree_nodes, std::vector<int>& parent,
                    int& local_useful_search, int& local_useless_search, std::vector<int>& q1_vector, std::vector<int>& q2_vector,
                    std::vector<bool>& in_queue, std::vector<int>& path, int& path_size){
    int count = 0;
    int q1_vector_size = 0;
    int q2_vector_size = 0;
    local_useful_search = 0;
    local_useless_search = 0;
    int try_search = 0;
    int threshold = -1;
    path_size = 0;

    for (int k = begin; k<end; k++) {
        if(time_flag >= 0.01*time_flag_x && time_flag < 0.05*time_flag_x){
            threshold = 5;
        }else if (time_flag >= 0.05*time_flag_x && time_flag < 0.1*time_flag_x){
            threshold = 3;
        } else if(time_flag >= 0.1*time_flag_x){
            threshold = 1;
        }
        if(threshold != -1 && change_mode){
            if(try_search>=threshold){
                break;
            }
        }

        q1_vector_size = 0;
        q2_vector_size = 0;
        count = 0;
        int root = exposed[k];
        tree_nodes[count++] = root;
        is_even[thread_index][root] = 1;
        slacks[thread_index][root] = 0;
        q1_vector[q1_vector_size++] = root;
        int max_slack = INT_MAX;
        int target = -1;
        int target_v = -1;

        while (q1_vector_size != 0){
            int queue_size = q1_vector_size;
            for(int f = 0; f<queue_size; f++){
                int v = q1_vector[f];
                int start_edge = G.rowOffsets[v];
                int end_edge = G.rowOffsets[v + 1];

                int slack_v = slacks[thread_index][v];
                if(slack_v > max_slack){continue;}
                int label_v = label[v];
                int Mv = M[v];

                for (int i = start_edge; i < end_edge; i++) {
                    int w = G.columnIndices[i];
                    if(Mv == w){continue;}

                    int v_w_weight = G.weights[i];
                    int v_w_slack = label_v + label[w] - v_w_weight;
                    int current_edge_slack = v_w_slack + slack_v;
                    if(current_edge_slack > max_slack){continue;}

                    if(M[w] == -1){
                        if(current_edge_slack < max_slack){
                            max_slack = current_edge_slack;
                            target = w;
                            target_v = v;
                            continue;
                        }
                        if(current_edge_slack == max_slack && max_slack!=INT_MAX){
                            if(w < target){
                                target = w;
                                target_v = v;
                                continue;
                            }
                        }

                    } else {
                        int x = M[w];
                        if(is_even[thread_index][w] == -1){
                            tree_nodes[count++] = w;
                            tree_nodes[count++] = x;
                            is_even[thread_index][w] = 0;     // w is odd node
                            is_even[thread_index][x] = 1;     // x is even node
                            parent[w] = v;
                            parent[x] = w;
                            slacks[thread_index][w] = current_edge_slack;
                            slacks[thread_index][x] = current_edge_slack;
                            if(!in_queue[x]){
                                q2_vector[q2_vector_size++] = x;
                                in_queue[x] = true;
                            }

                        }else {
                            if (current_edge_slack < slacks[thread_index][w]) {
                                parent[w] = v;
                                parent[x] = w;
                                slacks[thread_index][w] = current_edge_slack;
                                slacks[thread_index][x] = current_edge_slack;
                                if(!in_queue[x]){
                                    q2_vector[q2_vector_size++] = x;
                                    in_queue[x] = true;
                                }
                            }

                        }
                    }
                }
            }
            for(int f=0;f<q2_vector_size; f++){
                in_queue[q2_vector[f]] = false;
            }
            q1_vector.swap(q2_vector);
            q1_vector_size = q2_vector_size;
            q2_vector_size = 0;
        }

        if(k == begin){
            try_search++;
        }

        if (target != -1){
            int expected = 0;
            if (check[target].compare_exchange_strong(expected, 1)) {
                add_path_to_collection(parent, target_v, target, path, path_size);
                local_useful_search++;
                try_search = 1;
            } else {
                local_useless_search++;
                try_search++;
            }
        }

        for(int x=0; x<count; x++){
            int i = tree_nodes[x];
            int result = max_slack-slacks[thread_index][i];
            if(max_slack != INT_MAX && result>0){
                if(is_even[thread_index][i] == 1){
                    delta[thread_index][i] = std::min (-(result), delta[thread_index][i]);
                }else{
                    delta[thread_index][i] = std::max ((result), delta[thread_index][i]);
                }
            }
            is_even[thread_index][i] = -1;
            slacks[thread_index][i] = INT_MAX;
            parent[i] = -1;
        }
    }
}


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
                            std::vector<std::vector<int>>& all_paths, std::vector<int>& all_paths_size){

    std::vector<int> exposed;
    exposed.reserve(L.size());
    matching_size = 0;
    for(int e = 0; e<M.size(); e++){
        if(M[e] != -1){
            matching_size++;
        }
    }
    matching_size = matching_size/2;
    delta_matching_size = matching_size - old_matching_size;
    average_time = ((int)old_duration.count())/(1000.0*delta_matching_size);
    change_mode = true;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Adaptive Search Mechanism
    if(useful_search+useless_search != old_exposed && useful_search != 0){
        in_mode = true;
    }

    if(!in_mode){
        if(flag_left == 1){
            L_average_time = average_time;
            if(R_average_time < average_time){
                flag_left = -1;
                time_flag = R_average_time;
            } else {
                time_flag = average_time;
            }
        } else{
            R_average_time = average_time;
            if(L_average_time < average_time){
                flag_left = 1;
                time_flag = L_average_time;
            }else {
                time_flag = average_time;
            }
        }
    }

    if(in_mode){
        if(flag_left == 1){
            L_average_time_mode = average_time;
            if(R_average_time_mode < average_time && R_average_time_mode != 0){
                flag_left = -1;
                time_flag = R_average_time_mode;
            }else if(R_average_time_mode == 0){
                flag_left = -1;
                time_flag = R_average_time;
            } else {
                time_flag = average_time;
            }

        }else{
            R_average_time_mode = average_time;
            if(L_average_time_mode < average_time && L_average_time_mode != 0){
                flag_left = 1;
                time_flag = L_average_time_mode;
            }else if(L_average_time_mode == 0){
                flag_left = 1;
                time_flag = L_average_time;
            } else {
                time_flag = average_time;
            }
        }
    }

    if(in_mode){
        if(L_average_time < 0.01 && L_average_time < R_average_time){
            flag_left = 1;
            change_mode = false;
        }
        if(R_average_time < 0.01 && R_average_time < L_average_time){
            flag_left = 1;
            change_mode = false;
        }
    }

    if(in_mode){
        if(time_flag < 0.01){
            change_mode = false;
        }
    }

    if(useful_search == 0){
        flag_left = 1;
        change_mode = false;
    }


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Change # of Threads
    if(useful_search < num_of_threads && useful_search != 0){
        num_of_threads = useful_search;
    } else {
        if(useful_search == num_of_threads){
            num_of_threads += 1;
        }
        if(num_of_threads > max_thread){
            num_of_threads = max_thread;
        }
    }
    if(!change_num_of_threads){
        num_of_threads = max_thread;
    }

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Turn on/off Adaptive Search Mechanism
    if(not_change_side == 1){
        flag_left = 1;
        time_flag = average_time;
        change_mode = true;
    }

    if(not_change_side == 2){
        flag_left = -1;
        time_flag = average_time;
        change_mode = true;
    }

    if(!turn_on_mode){
        change_mode = false;
    }

    if(flag_left == 1) {
        for (int x = 0; x < L.size(); x++) {
            int current_left = L[x];
            if (M[current_left] == -1) {
                exposed.push_back(current_left);
            }
        }
    }else{
        for (int x = 0; x < R.size(); x++) {
            int current_right = R[x];
            if (M[current_right] == -1) {
                exposed.push_back(current_right);
            }
        }
    }

    if(exposed.empty()){
        perfect = true;
        return;
    }


////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Primal Phase -- Parallel
    std::vector<int> useful_searches(num_of_threads, 0);
    std::vector<int> useless_searches(num_of_threads, 0);
    std::vector<std::thread> threads;
    threads.reserve(num_of_threads);

    start_time = std::chrono::high_resolution_clock::now();
    int base = (int) exposed.size() / num_of_threads;   // minimum items per thread
    int rem  = (int) exposed.size() % num_of_threads;   // first 'rem' threads get one extra
    for (int t = 0; t < num_of_threads; ++t) {
        int start = t * base + std::min(t, rem);
        int end = start + base + (t < rem ? 1 : 0);

        threads.emplace_back(
                parallel_search,
                std::ref(G), std::ref(M), std::ref(label),
                start, end, t,
                std::ref(threads_delta), std::ref(check),
                std::ref(is_even), std::ref(slacks),
                std::ref(exposed), std::ref(tree_nodes[t]), std::ref(parent[t]),
                std::ref(useful_searches[t]), std::ref(useless_searches[t]),
                std::ref(q1[t]), std::ref(q2[t]), std::ref(in_queues[t]),
                std::ref(all_paths[t]), std::ref(all_paths_size[t])
        );
    }
    for (auto &thread: threads) {
        thread.join();
    }
    end_time = std::chrono::high_resolution_clock::now();
    auto  current_duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    duration = current_duration + duration;
    threads.clear();

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Time for the current iteration
    useful_search = 0;
    useless_search = 0;
    for(int t=0; t<num_of_threads;t++){
        useful_search = useful_search + useful_searches[t];
        useless_search = useless_search + useless_searches[t];
    }
    old_exposed = (int)exposed.size();
    old_duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    old_matching_size = matching_size;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Dual Phase
    for(int m = 0 ; m< num_of_threads; m++){
        for( int n = 0 ; n<G.num_of_nodes; n++){
            if (threads_delta[m][n] > 0){
                delta[n] = std::max(delta[n], threads_delta[m][n]);
                threads_delta[m][n] = 0;
            }
            if (threads_delta[m][n] < 0){
                delta[n] = std::min(delta[n], threads_delta[m][n]);
                threads_delta[m][n] = 0;
            }
        }
    }
    for (int s = 0; s < G.num_of_nodes; s++) {
        if(delta[s] != 0){
            label[s] = label[s] + delta[s];
            delta[s] = 0;
        }
    }

}


