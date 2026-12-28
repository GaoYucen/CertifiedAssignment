#ifndef HUNGARIAN_GRAPH_H
#define HUNGARIAN_GRAPH_H

#include <iostream>
#include <list>
#include <unordered_map>
#include <queue>
#include <random>
#include <fstream>
#include <set>
#include <unordered_set>

class Graph {

public:

    std::unordered_map<int, std::list<int>> adjLists; // Adjacency lists with label as key
    int num_of_nodes = 0;

    Graph(int num_nodes){
        num_of_nodes = num_nodes;
    }
    Graph(){}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


    void addNode(int label) {
        adjLists[label];
    }


    // Add an edge
    void addEdge(int srcLabel, int destLabel) {
        addNode(srcLabel);
        addNode(destLabel);
        adjLists[srcLabel].push_back(destLabel);
        adjLists[destLabel].push_back(srcLabel);
    }


    // Remove an edge
    void removeEdge(int srcLabel, int destLabel) {
        if (adjLists.find(srcLabel) != adjLists.end())
            adjLists[srcLabel].remove(destLabel);
        if (adjLists.find(destLabel) != adjLists.end())
            adjLists[destLabel].remove(srcLabel);
    }


    // Remove a node
    void removeNode(int label) {
        auto it = adjLists.find(label);
        if (it == adjLists.end()) {
            return;
        }

        for (auto& neighbor : it->second) {
            adjLists[neighbor].remove(label);
        }
        adjLists.erase(it);
    }




    // Check the number of nodes the graph has
    int countNodes() {
        return adjLists.size();
    }


    // Print graph
    void printGraph() {
        std::cout << std::endl;
        std::cout << "The Graph is shown as below: " << std::endl;
        for (auto& pair : adjLists) {
            std::cout << "Adjacency list of vertex " << pair.first << ": ";
            for (int& neighbor : pair.second) {
                std::cout << neighbor << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }


    // Find the shortest path
    std::list<int> findShortestPath(int srcLabel, int destLabel) {
        if (adjLists.find(srcLabel) == adjLists.end() ||
            adjLists.find(destLabel) == adjLists.end()) {
            return {};
        }

        std::queue<int> queue;
        std::unordered_map<int, int> predecessor;
        std::unordered_map<int, bool> visited;

        queue.push(srcLabel);
        visited[srcLabel] = true;
        predecessor[srcLabel] = -1; // -1 denotes no predecessor

        while (!queue.empty()) {
            int current = queue.front();
            queue.pop();

            if (current == destLabel) {
                break;
            }

            for (auto& neighbor : adjLists[current]) {
                if (!visited[neighbor]) {
                    queue.push(neighbor);
                    visited[neighbor] = true;
                    predecessor[neighbor] = current;
                }
            }
        }

        std::list<int> path;
        for (int at = destLabel; at != -1; at = predecessor[at]) {
            path.push_front(at);
        }
        return path;
    }


    // Save a graph
    void saveGraphToFile(std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cout << "Failed to open file for writing." << std::endl;
            return;
        }

        for (auto& pair : adjLists) {
            int src = pair.first;
            for (int dest : pair.second) {
                if (src < dest) {
                    file << src << " " << dest << std::endl;
                }
            }
        }
        file.close();
    }


    // Load a stored graph
    void loadGraphFromFile(std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cout << "Failed to open file for reading." << std::endl;
            return;
        }

        int src, dest;
        while (file >> src >> dest) {
            addEdge(src, dest);
        }
        file.close();
    }


    //Generate a random graph
    void generateRandomGraph(int n, double density) {
        std::random_device rd;  // Obtain a random number from hardware
        std::mt19937 gen(rd()); // Seed the generator
        std::uniform_real_distribution<> dis(0.0, 1.0);

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (dis(gen) < density) {
                    addEdge(i, j);
                }
            }
        }
    }




////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    std::vector<int> columnIndices;
    std::vector<int> rowOffsets;

    Graph(const std::vector<int>& csrRowOffsets, const std::vector<int>& csrColumnIndices) {
        rowOffsets = csrRowOffsets;
        columnIndices = csrColumnIndices;
        num_of_nodes = rowOffsets.size() - 1;
    }

    void buildAdjListFromCSR() {
        adjLists.clear();

        for (int i = 0; i < num_of_nodes; ++i) {
            for (int j = rowOffsets[i]; j < rowOffsets[i + 1]; ++j) {
                int neighbor = columnIndices[j];
                adjLists[i].push_back(neighbor);
            }
        }
    }

    void buildCSRFromAdjList() {
        rowOffsets.clear();
        columnIndices.clear();
        rowOffsets.push_back(0);

        int edgeCount = 0;

        if(num_of_nodes == 0){
            std::cout << "ERROR: size = 0" << std::endl;
        }

        for (int i = 0; i < num_of_nodes; ++i) {
            if (adjLists.find(i) != adjLists.end()) {
                for (int neighbor : adjLists[i]) {
                    columnIndices.push_back(neighbor);
                    edgeCount++;
                }
            }
            rowOffsets.push_back(edgeCount);
        }
    }


    void printCSR(){
        std::cout << "rowOffsets: ";
        for (int val : rowOffsets) {
            std::cout << val << " ";
        }
        std::cout << std::endl;
        std::cout << "columnIndices: ";
        for (int val : columnIndices) {
            std::cout << val << " ";
        }
        std::cout << std::endl;
    }

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    std::unordered_map<int, std::list<std::pair<int,int>>> adjListsW;
    std::vector<int> weights;
    void addWeightedEdge(int u, int v, int w) {
        addNode(u);
        addNode(v);
        adjListsW[u].push_back({v, w});
        adjListsW[v].push_back({u, w});
    }

    void buildCSRFromWeightedAdjList() {
        rowOffsets.clear();
        columnIndices.clear();
        weights.clear();
        rowOffsets.push_back(0);

        int edgeCount = 0;

        if (num_of_nodes == 0) {
            std::cout << "ERROR: size = 0" << std::endl;
        }

        for (int u = 0; u < num_of_nodes; ++u) {
            auto it = adjListsW.find(u);
            if (it != adjListsW.end()) {
                for (const auto& vw : it->second) {
                    columnIndices.push_back(vw.first); // v
                    weights.push_back(vw.second);      // w
                    ++edgeCount;
                }
            }
            rowOffsets.push_back(edgeCount);
        }
    }

    void printCSRWeighted() {
        std::cout << "rowOffsets: ";
        for (int val : rowOffsets) {
            std::cout << val << " ";
        }
        std::cout << "\ncolumnIndices: ";
        for (int val : columnIndices) {
            std::cout << val << " ";
        }
        std::cout << "\nweights: ";
        for (int val : weights) {
            std::cout << val << " ";
        }
        std::cout << std::endl;
    }


};


#endif //HUNGARIAN_GRAPH_H
