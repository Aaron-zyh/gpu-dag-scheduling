// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#include <cuda_runtime.h>
#include "workload.cuh"
#include <iostream>
#include <fstream>
#include <vector>
#include <map>
#include <set>
#include <string>
#include <sstream>
#include <algorithm>
#include <regex>
#include <chrono>
#include <cmath>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#include <cstdio>
#endif
#include <queue>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

struct NodeSegment {
    std::string id;
    float work;
    float parallel;
};

struct Node {
    int id;
    int workload;
    int parallelism;
    std::vector<NodeSegment> segments;
};

struct DeviceConfig {
    int numSMs;
    int maxThreadsPerSM;
    int maxBlocksPerSM;
};

DeviceConfig getOptimalConfig(int parallelism) {
    DeviceConfig config;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    config.numSMs = prop.multiProcessorCount;
    config.maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
    if (prop.major >= 3) {
        config.maxBlocksPerSM = (prop.major >= 7) ? 32 : 16;
    } else {
        config.maxBlocksPerSM = 8;
    }
    return config;
}


class CUDAGraphScheduler {
private:
    std::vector<Node> nodes;
    std::map<int, std::vector<int>> originalDeps;

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    std::map<int, cudaGraphNode_t> nodeMap;  // 改为 int -> node (只用节点ID)
    std::map<int, Node> nodeById;

    std::map<int, std::set<int>> adjList;  // 改为 int -> int

    int* d_output;
    int* d_counters;
    int maxKernelInstances;

public:
    int exe_time = -1;
    CUDAGraphScheduler() : graph(nullptr), graphExec(nullptr), d_output(nullptr), d_counters(nullptr){}

    ~CUDAGraphScheduler() {
        cleanup();
    }

    void cleanup() {
        if (graphExec) cudaGraphExecDestroy(graphExec);
        if (graph) cudaGraphDestroy(graph);
        if (d_output) cudaFree(d_output);
        if (d_counters) cudaFree(d_counters);
    }

    bool loadFromJSON(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open " << filename << std::endl;
            return false;
        }
        std::string content((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
        file.close();
        return parseJSON(content);
    }

    bool parseJSON(const std::string& content) {
        if (!parseNodes(content)) {
            std::cerr << "Failed to parse nodes" << std::endl;
            return false;
        }
        if (!parseOriginalDeps(content)) {
            std::cerr << "Failed to parse original dependencies" << std::endl;
            return false;
        }
        std::cout << "Loaded " << nodes.size() << " nodes" << std::endl;
        std::cout << "Loaded " << originalDeps.size() << " original dependency entries" << std::endl;
        return true;
    }

    bool parseOriginalDeps(const std::string& content) {
        size_t depsPos = content.find("\"original_dependencies\"");
        if (depsPos == std::string::npos) {
            std::cout << "Warning: No original_dependencies found" << std::endl;
            return true;
        }
        size_t objStart = content.find("{", depsPos);
        size_t objEnd = findMatchingBracket(content, objStart, '{', '}');
        std::string depsSection = content.substr(objStart + 1, objEnd - objStart - 1);

        std::regex depRegex("\"(\\d+)\":\\s*\\[([^\\]]+)\\]");
        std::smatch match;
        std::string::const_iterator searchStart(depsSection.cbegin());

        while (std::regex_search(searchStart, depsSection.cend(), match, depRegex)) {
            int nodeId = std::stoi(match[1]);
            std::string successorStr = match[2];
            std::vector<int> successors;
            parseSuccessorsEnhanced(successorStr, successors);
            if (!successors.empty()) {
                originalDeps[nodeId] = successors;
            }
            searchStart = match.suffix().first;
        }
        return true;
    }

    bool parseNodes(const std::string& content) {
        size_t nodesPos = content.find("\"nodes\"");
        if (nodesPos == std::string::npos) return false;

        size_t nodeStart = content.find("[", nodesPos);
        size_t nodeEnd = findMatchingBracket(content, nodeStart, '[', ']');
        std::string nodesSection = content.substr(nodeStart + 1, nodeEnd - nodeStart - 1);

        size_t pos = 0;
        while ((pos = nodesSection.find("{", pos)) != std::string::npos) {
            size_t endPos = findMatchingBracket(nodesSection, pos, '{', '}');
            std::string nodeStr = nodesSection.substr(pos, endPos - pos + 1);
            Node node;
            parseNodeObject(nodeStr, node);
            nodes.push_back(node);
            nodeById[node.id] = node;
            pos = endPos + 1;
        }
        return !nodes.empty();
    }

    void parseNodeObject(const std::string& nodeStr, Node& node) {
        std::regex idRegex("\"id\":\\s*(\\d+)");
        std::smatch match;
        if (std::regex_search(nodeStr, match, idRegex)) {
            node.id = std::stoi(match[1]);
        }
        std::regex wlRegex("\"workload\":\\s*(\\d+)");
        if (std::regex_search(nodeStr, match, wlRegex)) {
            node.workload = std::stoi(match[1]);
        }
        std::regex parRegex("\"parallelism\":\\s*(-?\\d+)");
        if (std::regex_search(nodeStr, match, parRegex)) {
            node.parallelism = std::stoi(match[1]);
        }

        size_t segPos = nodeStr.find("\"segments\":");
        if (segPos != std::string::npos) {
            size_t segStart = nodeStr.find("[", segPos);
            size_t segEnd = findMatchingBracket(nodeStr, segStart, '[', ']');
            std::string segSection = nodeStr.substr(segStart, segEnd - segStart + 1);

            size_t spos = 0;
            while ((spos = segSection.find("{", spos)) != std::string::npos) {
                size_t sendPos = findMatchingBracket(segSection, spos, '{', '}');
                std::string segStr = segSection.substr(spos, sendPos - spos + 1);
                NodeSegment seg;

                std::regex sidRegex("\"id\":\\s*\"([^\"]+)\"");
                if (std::regex_search(segStr, match, sidRegex)) {
                    seg.id = match[1];
                }
                std::regex swRegex("\"work\":\\s*([\\d.]+)");
                if (std::regex_search(segStr, match, swRegex)) {
                    seg.work = std::stof(match[1]);
                }
                std::regex spRegex("\"parallel\":\\s*([\\d.]+)");
                if (std::regex_search(segStr, match, spRegex)) {
                    seg.parallel = std::stof(match[1]);
                }
                node.segments.push_back(seg);
                spos = sendPos + 1;
            }
        }
    }

    void parseSuccessorsEnhanced(const std::string& successorStr, std::vector<int>& successors) {
        if (successorStr.find('[') != std::string::npos) {
            std::regex pairRegex("\\[(\\d+),\\s*\\d+\\]");
            std::smatch match;
            std::string::const_iterator searchStart(successorStr.cbegin());
            std::set<int> uniqueSuccessors;

            while (std::regex_search(searchStart, successorStr.cend(), match, pairRegex)) {
                int nodeId = std::stoi(match[1]);
                if (nodeId > 0) {
                    uniqueSuccessors.insert(nodeId);
                }
                searchStart = match.suffix().first;
            }
            if (!uniqueSuccessors.empty()) {
                successors.assign(uniqueSuccessors.begin(), uniqueSuccessors.end());
                return;
            }
        }

        std::regex numRegex("(\\d+)");
        std::smatch match;
        std::string::const_iterator searchStart(successorStr.cbegin());
        std::set<int> uniqueSuccessors;

        while (std::regex_search(searchStart, successorStr.cend(), match, numRegex)) {
            int num = std::stoi(match[1]);
            if (num > 0) {
                uniqueSuccessors.insert(num);
            }
            searchStart = match.suffix().first;
        }
        successors.assign(uniqueSuccessors.begin(), uniqueSuccessors.end());
    }

    size_t findMatchingBracket(const std::string& str, size_t start, char open, char close) {
        int count = 1;
        size_t i = start + 1;
        while (i < str.length() && count > 0) {
            if (str[i] == open) count++;
            else if (str[i] == close) count--;
            i++;
        }
        return i - 1;
    }

    bool wouldCreateCycle(int from, int to) {
        if (from == to) return true;

        std::queue<int> q;
        std::set<int> visited;
        q.push(to);
        visited.insert(to);

        while (!q.empty()) {
            int current = q.front();
            q.pop();

            if (current == from) return true;

            if (adjList.find(current) != adjList.end()) {
                for (int neighbor : adjList[current]) {
                    if (visited.find(neighbor) == visited.end()) {
                        visited.insert(neighbor);
                        q.push(neighbor);
                    }
                }
            }
        }
        return false;
    }

    bool buildGraph() {
        CUDA_CHECK(cudaGraphCreate(&graph, 0));

        size_t maxParallelism = calculateMaxParallelism();
        CUDA_CHECK(cudaMalloc(&d_output, maxParallelism * sizeof(int)));

        maxKernelInstances = nodes.size();  // 简化：假设每个node一个实例
        CUDA_CHECK(cudaMalloc(&d_counters, maxKernelInstances * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_counters, 0, maxKernelInstances * sizeof(int)));

        std::cout << "\nPhase 1: Creating graph nodes..." << std::endl;
        createAllGraphNodes();

        std::cout << "\nPhase 2: Adding dependencies (original DAG only)..." << std::endl;
        addOriginalDependencies();

        std::cout << "\nPhase 3: Instantiating graph..." << std::endl;
        cudaError_t err = cudaGraphInstantiateWithFlags(&graphExec, graph, 0);
        if (err != cudaSuccess) {
            std::cerr << "Failed to instantiate graph: " << cudaGetErrorString(err) << std::endl;
            return false;
        }

        std::cout << "Graph built successfully!" << std::endl;
        return true;
    }

    void addOriginalDependencies() {
        std::cout << "\n=== Processing Original Dependencies Only ===" << std::endl;

        int successCount = 0;
        int failCount = 0;
        int cycleCount = 0;

        for (auto it = originalDeps.begin(); it != originalDeps.end(); ++it) {
            int srcId = it->first;
            const std::vector<int>& successors = it->second;

            if (nodeMap.find(srcId) == nodeMap.end()) {
                std::cerr << "  Warning: Source node " << srcId << " not found" << std::endl;
                continue;
            }

            for (int destId : successors) {
                if (nodeMap.find(destId) == nodeMap.end()) {
                    std::cerr << "  Warning: Destination node " << destId << " not found" << std::endl;
                    continue;
                }

                if (srcId == destId) {
                    failCount++;
                    continue;
                }

                // 检测环路
                if (wouldCreateCycle(srcId, destId)) {
                    std::cerr << "  CYCLE DETECTED: " << srcId << " -> " << destId
                              << " (SKIPPED)" << std::endl;
                    cycleCount++;
                    continue;
                }

                cudaGraphNode_t fromNode = nodeMap[srcId];
                cudaGraphNode_t toNode = nodeMap[destId];

                cudaError_t err = cudaGraphAddDependencies(graph, &fromNode, &toNode, NULL, 1);
                if (err != cudaSuccess) {
                    std::cerr << "  Error: " << srcId << " -> " << destId
                              << ": " << cudaGetErrorString(err) << std::endl;
                    failCount++;
                    continue;
                }

                // 更新邻接表
                adjList[srcId].insert(destId);
                successCount++;
            }
        }

        std::cout << "\n=== Summary ===" << std::endl;
        std::cout << "Successfully added edges: " << successCount << std::endl;
        std::cout << "Cycles detected (skipped): " << cycleCount << std::endl;
        if (failCount > 0) {
            std::cout << "Failed edges: " << failCount << std::endl;
        }
    }

    size_t calculateMaxParallelism() {
        size_t maxPar = 0;
        for (const auto& node : nodes) {
            int nodeParallelism = getEffectiveParallelism(node);
            maxPar = std::max(maxPar, (size_t)nodeParallelism);
        }
        return maxPar * 1536;
    }

    // 计算节点的有效并行度
    int getEffectiveParallelism(const Node& node) {
        // Maximum useful parallelism per original node. Preserve only the
        // original DAG edges; never reuse Proposed's segment allocations.
        DeviceConfig config = getOptimalConfig(1);
        return std::max(1, std::min(node.workload, config.numSMs));
    }

    void createAllGraphNodes() {
        for (const auto& node : nodes) {
            float workload = node.workload;
            int parallelism = getEffectiveParallelism(node);

            std::cout << "Creating node " << node.id
                      << ": workload=" << workload
                      << ", parallelism=" << parallelism;

            if (!node.segments.empty()) {
                std::cout << " (aggregated from " << node.segments.size() << " segments)";
            }
            std::cout << std::endl;

            createGraphNode(node.id, workload, parallelism);
        }
    }

    void createGraphNode(int nodeId, float workload, int parallelism) {
        if (parallelism <= 0) parallelism = 1;

        DeviceConfig config = getOptimalConfig(parallelism);
        dim3 blockSize(256);
        dim3 gridSize(parallelism*config.maxThreadsPerSM/256);

        int segmentIdx = 0;  // 固定为0，因为我们只创建一个整体节点
        void* kernelArgs[] = {&nodeId, &segmentIdx, &workload, &parallelism, &d_output, &d_counters};

        cudaKernelNodeParams kernelParams = {};
        kernelParams.func = (void*)workKernel;
        kernelParams.gridDim = gridSize;
        kernelParams.blockDim = blockSize;
        kernelParams.sharedMemBytes = 0;
        kernelParams.kernelParams = kernelArgs;
        kernelParams.extra = NULL;

        cudaGraphNode_t graphNode;
        CUDA_CHECK(cudaGraphAddKernelNode(&graphNode, graph, NULL, 0, &kernelParams));
        nodeMap[nodeId] = graphNode;
    }

    void execute() {
        if (!graphExec) {
            std::cerr << "Graph not built!" << std::endl;
            return;
        }

        // 重置所有counter为0
        CUDA_CHECK(cudaMemset(d_counters, 0, maxKernelInstances * sizeof(int)));

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        std::cout << "\n=== Executing Graph ===" << std::endl;

        auto start = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();

        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        float time = duration.count();
        std::cout << "Graph execution completed in " <<  time / 1000.0 << " ms" << std::endl;
        exe_time = (int)time;

        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    void printStats() {
        std::cout << "\n=== Scheduling Statistics ===" << std::endl;
        std::cout << "Total nodes: " << nodes.size() << std::endl;
        std::cout << "Graph nodes created: " << nodeMap.size() << std::endl;

        int nodesWithSegments = 0;
        for (const auto& node : nodes) {
            if (!node.segments.empty()) {
                nodesWithSegments++;
            }
        }
        std::cout << "Nodes with segments: " << nodesWithSegments << std::endl;
    }

    int rst_json_writer() {
#ifdef _WIN32
        auto pid = GetCurrentProcessId();
#else
        auto pid = getpid();
#endif
        std::string tmp_path = "result.tmp." + std::to_string(pid);
        std::ofstream out(tmp_path);
        if (!out.is_open()) {
            std::cerr << "Failed to create temp file: " << tmp_path << std::endl;
            return 1;
        }
        out << "{\n  \"main_return_value\": " << exe_time << "\n}\n";
        out.close();
#ifdef _WIN32
        bool renamed = MoveFileExA(tmp_path.c_str(), "result.json", MOVEFILE_REPLACE_EXISTING);
#else
        bool renamed = std::rename(tmp_path.c_str(), "result.json") == 0;
#endif
        if (!renamed) {
            std::cerr << "Failed to rename file" << std::endl;
            return 1;
        }
        return 0;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <scheduling_result.json>" << std::endl;
        return 1;
    }

    std::cout << "CUDA Graph Task Scheduler (Original Dependencies Only - Aggregated Mode)" << std::endl;
    std::cout << "=======================================" << std::endl;

    CUDAGraphScheduler scheduler;

    if (!scheduler.loadFromJSON(argv[1])) {
        std::cerr << "Failed to load JSON file" << std::endl;
        return 1;
    }

    if (!scheduler.buildGraph()) {
        std::cerr << "Failed to build CUDA Graph" << std::endl;
        return 1;
    }

    scheduler.printStats();
    scheduler.execute();

    if (scheduler.exe_time > 0) {
        return scheduler.rst_json_writer();
    }

    return 0;
}