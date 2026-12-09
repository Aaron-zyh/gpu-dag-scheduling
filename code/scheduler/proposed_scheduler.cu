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

struct ScheduledDep {
    int nodeId;
    int segmentIdx;
    std::vector<int> successors;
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
    std::vector<ScheduledDep> scheduledDeps;

    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    std::map<std::string, cudaGraphNode_t> nodeMap;
    std::map<int, Node> nodeById;

    // 新增：用于环路检测的邻接表
    std::map<std::string, std::set<std::string>> adjList;

    int* d_output;
    int* d_counters;      // 每个kernel实例的独立计数器数组
    int maxKernelInstances; // 最大kernel实例数

public:
    int exe_time = -1;
    CUDAGraphScheduler() : graph(nullptr), graphExec(nullptr), d_output(nullptr) {}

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
        if (!parseScheduledDeps(content)) {
            std::cerr << "Failed to parse scheduled dependencies" << std::endl;
            return false;
        }
//         std::cout << "Loaded " << nodes.size() << " nodes" << std::endl;
//         std::cout << "Loaded " << originalDeps.size() << " original dependency entries" << std::endl;
//         std::cout << "Loaded " << scheduledDeps.size() << " scheduled dependency entries" << std::endl;
        return true;
    }

    bool parseOriginalDeps(const std::string& content) {
        size_t depsPos = content.find("\"original_dependencies\"");
        if (depsPos == std::string::npos) {
//             std::cout << "Warning: No original_dependencies found" << std::endl;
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

    bool parseScheduledDeps(const std::string& content) {
        size_t depsPos = content.find("\"scheduled_dependencies\"");
        if (depsPos == std::string::npos) {
//             std::cout << "Warning: No scheduled_dependencies found" << std::endl;
            return true;
        }

        size_t objStart = content.find("{", depsPos);
        size_t objEnd = findMatchingBracket(content, objStart, '{', '}');
        std::string depsSection = content.substr(objStart + 1, objEnd - objStart - 1);

        std::regex depRegex("\"\\((\\d+),\\s*(\\d+)\\)\":\\s*\\[([^\\]]+)\\]");
        std::smatch match;
        std::string::const_iterator searchStart(depsSection.cbegin());

        while (std::regex_search(searchStart, depsSection.cend(), match, depRegex)) {
            ScheduledDep dep;
            dep.nodeId = std::stoi(match[1]);
            dep.segmentIdx = std::stoi(match[2]);
            std::string successorStr = match[3];
            parseSuccessorsEnhanced(successorStr, dep.successors);
            scheduledDeps.push_back(dep);
            searchStart = match.suffix().first;
        }
        return true;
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

    // 新增：检测是否会形成环路
    bool wouldCreateCycle(const std::string& from, const std::string& to) {
        if (from == to) return true;

        // BFS检测是否存在 to -> ... -> from 的路径
        std::queue<std::string> q;
        std::set<std::string> visited;
        q.push(to);
        visited.insert(to);

        while (!q.empty()) {
            std::string current = q.front();
            q.pop();

            if (current == from) return true; // 找到环路

            if (adjList.find(current) != adjList.end()) {
                for (const auto& neighbor : adjList[current]) {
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

        // 分配counter数组：为每个node预留空间
        maxKernelInstances = nodes.size();  // 简化：假设每个node一个实例
        CUDA_CHECK(cudaMalloc(&d_counters, maxKernelInstances * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_counters, 0, maxKernelInstances * sizeof(int)));

//         std::cout << "\nPhase 1: Creating graph nodes..." << std::endl;
        createAllGraphNodes();

//         std::cout << "\nPhase 2: Adding dependencies with cycle detection..." << std::endl;
        addAllDependenciesUnified();

//         std::cout << "\nPhase 3: Instantiating graph..." << std::endl;
        cudaError_t err = cudaGraphInstantiateWithFlags(&graphExec, graph, 0);
        if (err != cudaSuccess) {
            return false;
        }

//         std::cout << "Graph built successfully!" << std::endl;
        return true;
    }

    void addAllDependenciesUnified() {
//         std::cout << "\n=== Unified Dependency Processing (with Cycle Detection) ===" << std::endl;

        std::map<std::pair<std::string, std::string>, std::string> allEdges;

        // Step 1: 收集原始DAG边
//         std::cout << "\n[Step 1] Collecting original DAG edges..." << std::endl;
        int originalCount = 0;

        for (auto it = originalDeps.begin(); it != originalDeps.end(); ++it) {
            int srcId = it->first;
            const std::vector<int>& successors = it->second;
            std::vector<std::string> fromKeys = findNodeKeys(srcId);

            for (const auto& fromKey : fromKeys) {
                for (int destId : successors) {
                    std::vector<std::string> toKeys = findNodeKeys(destId);
                    for (const auto& toKey : toKeys) {
                        auto edgeKey = std::make_pair(fromKey, toKey);
                        if (allEdges.find(edgeKey) == allEdges.end()) {
                            allEdges[edgeKey] = "original";
                            originalCount++;
                        }
                    }
                }
            }
        }
//         std::cout << "  Collected " << originalCount << " edges from original DAG" << std::endl;

        // Step 2: 收集调度边（带冲突检测）
//         std::cout << "\n[Step 2] Collecting scheduled edges (checking conflicts)..." << std::endl;
        int scheduledCount = 0;
        int overlapCount = 0;
        int conflictCount = 0;

        for (const auto& dep : scheduledDeps) {
            std::string fromKey = makeKey(dep.nodeId, dep.segmentIdx);

            if (nodeMap.find(fromKey) == nodeMap.end()) {
                std::string mappedKey = findClosestNodeKey(dep.nodeId, dep.segmentIdx);
                if (!mappedKey.empty() && nodeMap.find(mappedKey) != nodeMap.end()) {
                    fromKey = mappedKey;
                } else {
                    continue;
                }
            }

            for (int succId : dep.successors) {
                if (succId <= 0 || succId > (int)nodes.size() || succId == dep.nodeId) {
                    continue;
                }

                std::vector<std::string> toKeys = findNodeKeys(succId);
                for (const auto& toKey : toKeys) {
                    auto edgeKey = std::make_pair(fromKey, toKey);

                    if (allEdges.find(edgeKey) != allEdges.end()) {
                        overlapCount++;
                    } else {
                        // 检查是否与原始DAG冲突（反向边）
                        auto reverseEdge = std::make_pair(toKey, fromKey);
                        if (allEdges.find(reverseEdge) != allEdges.end()) {
                            std::cerr << "  WARNING: Scheduled edge " << fromKey << " -> " << toKey
                                      << " conflicts with original edge " << toKey << " -> " << fromKey
                                      << " (SKIPPED)" << std::endl;
                            conflictCount++;
                            continue;
                        }

                        allEdges[edgeKey] = "scheduled";
                        scheduledCount++;
                    }
                }
            }
        }

//         std::cout << "  Collected " << scheduledCount << " new scheduled edges" << std::endl;
//         std::cout << "  Found " << overlapCount << " overlapping edges" << std::endl;
//         std::cout << "  Skipped " << conflictCount << " conflicting edges" << std::endl;

        // Step 3: 添加边到图（带环路检测）
//         std::cout << "\n[Step 3] Adding " << allEdges.size() << " edges to CUDA Graph..." << std::endl;
        int successCount = 0;
        int failCount = 0;
        int cycleCount = 0;

        for (const auto& edge : allEdges) {
            const std::string& fromKey = edge.first.first;
            const std::string& toKey = edge.first.second;

            if (nodeMap.find(fromKey) == nodeMap.end() || nodeMap.find(toKey) == nodeMap.end()) {
                failCount++;
                continue;
            }

            if (fromKey == toKey) {
                failCount++;
                continue;
            }

            // 检测环路
            if (wouldCreateCycle(fromKey, toKey)) {
                std::cerr << "  CYCLE DETECTED: " << fromKey << " -> " << toKey
                          << " (SKIPPED)" << std::endl;
                cycleCount++;
                continue;
            }

            cudaGraphNode_t fromNode = nodeMap[fromKey];
            cudaGraphNode_t toNode = nodeMap[toKey];

            cudaError_t err = cudaGraphAddDependencies(graph, &fromNode, &toNode, NULL, 1);
            if (err != cudaSuccess) {
                std::cerr << "  Error: " << fromKey << " -> " << toKey
                          << ": " << cudaGetErrorString(err) << std::endl;
                failCount++;
                continue;
            }

            // 更新邻接表
            adjList[fromKey].insert(toKey);
            successCount++;
        }

//         std::cout << "\n=== Summary ===" << std::endl;
//         std::cout << "Total unique edges collected: " << allEdges.size() << std::endl;
//         std::cout << "  - From original DAG: " << originalCount << std::endl;
//         std::cout << "  - From scheduling: " << scheduledCount << std::endl;
//         std::cout << "  - Overlapping: " << overlapCount << std::endl;
//         std::cout << "  - Conflicting (skipped): " << conflictCount << std::endl;
//         std::cout << "Successfully added to graph: " << successCount << std::endl;
//         std::cout << "Cycles detected (skipped): " << cycleCount << std::endl;
        if (failCount > 0) {
//             std::cout << "Failed: " << failCount << std::endl;
        }
    }

    size_t calculateMaxParallelism() {
        size_t maxPar = 0;
        for (const auto& node : nodes) {
            if (node.parallelism > 0) {
                maxPar = std::max(maxPar, (size_t)node.parallelism);
            }
            for (const auto& seg : node.segments) {
                maxPar = std::max(maxPar, (size_t)seg.parallel);
            }
        }
        return maxPar * 1536;
    }

    void createAllGraphNodes() {
        for (const auto& node : nodes) {
            if (node.segments.empty()) {
                std::string key = makeKey(node.id, 0);
                createGraphNode(key, node.id, 0, node.workload, node.parallelism);
            } else {
                for (size_t i = 0; i < node.segments.size(); i++) {
                    const auto& seg = node.segments[i];
                    std::string key = makeKey(node.id, i);
                    createGraphNode(key, node.id, i, seg.work, (int)seg.parallel);
                }
            }
        }
    }

    std::vector<std::string> findNodeKeys(int nodeId) {
        std::vector<std::string> keys;
        if (nodeById.find(nodeId) == nodeById.end()) {
            return keys;
        }

        const Node& node = nodeById[nodeId];
        if (node.segments.empty()) {
            keys.push_back(makeKey(nodeId, 0));
        } else {
            for (size_t i = 0; i < node.segments.size(); i++) {
                keys.push_back(makeKey(nodeId, i));
            }
        }
        return keys;
    }

    std::string findClosestNodeKey(int nodeId, int sparseIdx) {
        if (nodeById.find(nodeId) == nodeById.end()) {
            return "";
        }
        const Node& node = nodeById[nodeId];
        if (node.segments.empty()) {
            return makeKey(nodeId, 0);
        }
        int actualIdx = sparseIdx / 2;
        if (actualIdx >= (int)node.segments.size()) {
            actualIdx = node.segments.size() - 1;
        }
        return makeKey(nodeId, actualIdx);
    }

    std::string makeKey(int nodeId, int segmentIdx) {
        return "(" + std::to_string(nodeId) + ", " + std::to_string(segmentIdx) + ")";
    }

    void createGraphNode(const std::string& key, int nodeId, int segmentIdx,
                        float workload, int parallelism) {
        if (parallelism <= 0) parallelism = 1;

        DeviceConfig config = getOptimalConfig(parallelism);
        dim3 blockSize(256);
        dim3 gridSize(min(parallelism,config.numSMs)*config.maxThreadsPerSM/256);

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
        nodeMap[key] = graphNode;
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
//         std::cout << "\n=== Executing Graph ===" << std::endl;

        auto start = std::chrono::high_resolution_clock::now();
        CUDA_CHECK(cudaGraphLaunch(graphExec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();

        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        float time = duration.count();
//         std::cout << "Graph execution completed in " <<  time / 1000.0 << " ms" << std::endl;
        exe_time = (int)time;

        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    void printStats() {
//         std::cout << "\n=== Scheduling Statistics ===" << std::endl;
//         std::cout << "Total nodes: " << nodes.size() << std::endl;
//         std::cout << "Graph nodes created: " << nodeMap.size() << std::endl;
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

//     std::cout << "CUDA Graph Task Scheduler" << std::endl;
//     std::cout << "=======================================" << std::endl;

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