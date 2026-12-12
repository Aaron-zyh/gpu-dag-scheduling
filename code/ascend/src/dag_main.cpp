// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#include "dag.h"
#include "replay_chains.h"
#include "workload.h"
#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

void check(aclError status, const char* operation) {
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

int number(std::istream& in, int low, int high) {
    int n;
    if (!(in >> n) || n < low || n > high) throw std::runtime_error("invalid DAG plan");
    return n;
}

struct Node {
    int tiles;
    std::vector<int> parents;
    int iterations;
    int outputTiles{};
};

struct Step {
    int node, first, count, blocks;
    std::vector<int> waits;
    int outputFirst{};
};

struct Plan {
    int budget, iterations, warmup, repeats;
    int formulaUpdates{};
    bool balancedUpdates{};
    bool greedy;
    bool referenceGraph{};
    std::vector<Node> nodes;
    std::vector<Step> steps;
};

Plan readPlan(const char* filename) {
    std::ifstream in(filename);
    Plan p{};
    in >> std::ws;
    if (in.peek() == 'r') {
        std::string format;
        in >> format;
        if (format != "reference_graph") throw std::runtime_error("unknown graph format");
        p.referenceGraph = true;
    }
    p.budget = number(in, 1, 64);
    p.iterations = number(in, 1, 65536);
    p.warmup = number(in, 0, 100);
    p.repeats = number(in, 1, 1000);
    p.greedy = number(in, 0, 1);
    constexpr int maxSteps = 66 * 7;
    const int nodes = number(in, 1, 66), steps = number(in, nodes, maxSteps);
    for (int i = 0; i < nodes; ++i) {
        Node n{number(in, 1, 4096), {}, p.iterations};
        const int parents = number(in, 0, std::min(i, int(kDagParents)));
        for (int j = 0; j < parents; ++j) n.parents.push_back(number(in, 0, i - 1));
        p.nodes.push_back(n);
    }
    std::vector<int> covered(nodes), last(nodes, -1);
    std::vector<std::vector<bool>> occupied;
    for (const auto& node : p.nodes) occupied.emplace_back(node.tiles, false);
    std::vector<std::bitset<maxSteps>> ancestors(steps);
    for (int i = 0; i < steps; ++i) {
        const int node = number(in, 0, nodes - 1);
        const int first = p.referenceGraph ? number(in, 0, p.nodes[node].tiles - 1) :
                                             number(in, covered[node], covered[node]);
        Step s{node, first, number(in, 1, p.nodes[node].tiles - first), number(in, 1, p.budget), {}};
        for (int t = first; t < first + s.count; ++t) {
            if (occupied[node][t]) throw std::runtime_error("overlapping segments");
            occupied[node][t] = true;
        }
        const int waits = number(in, 0, i);
        for (int j = 0; j < waits; ++j) {
            const int w = number(in, 0, i - 1);
            s.waits.push_back(w);
            ancestors[i] |= ancestors[w];
            ancestors[i].set(w);
        }
        auto requirePredecessor = [&](int w) {
            if (w < 0 || !ancestors[i].test(w))
                throw std::runtime_error("missing plan dependency");
        };
        for (int parent : p.nodes[node].parents) {
            if (covered[parent] != p.nodes[parent].tiles) throw std::runtime_error("unfinished parent");
            if (p.referenceGraph) {
                for (int k = 0; k < i; ++k)
                    if (p.steps[k].node == parent) requirePredecessor(k);
            } else requirePredecessor(last[parent]);
        }
        if (last[node] >= 0 && !p.referenceGraph) requirePredecessor(last[node]);
        last[node] = i;
        covered[node] += s.count;
        p.steps.push_back(s);
    }
    for (int i = 0; i < nodes; ++i)
        if (covered[i] != p.nodes[i].tiles) throw std::runtime_error("incomplete node");
    std::string trailing;
    if (in >> trailing) {
        if (trailing == "iterations") {
            for (auto& node : p.nodes) node.iterations = number(in, 1, 1048576);
        } else if (trailing == "formula_updates" || trailing == "balanced_updates") {
            p.balancedUpdates = trailing == "balanced_updates";
            p.formulaUpdates = number(in, 1, 1048576);
            if (p.balancedUpdates && (!p.referenceGraph || p.greedy))
                throw std::runtime_error("balanced updates require a fixed-block reference graph");
        } else throw std::runtime_error("unexpected trailing plan data");
        if (in >> trailing) throw std::runtime_error("unexpected trailing plan data");
    }
    for (auto& s : p.steps) {
        auto& n = p.nodes[s.node];
        s.outputFirst = p.balancedUpdates ? n.outputTiles : s.first;
        n.outputTiles += p.balancedUpdates ? std::max(s.blocks, s.count) : s.count;
    }
    return p;
}

struct Events {
    aclrtEvent begin{}, end{}, done{};
};

struct Runtime {
    aclrtContext context{};
    bool initialized{}, device{};
    std::vector<aclrtStream> streams;
    std::vector<void*> buffers;
    std::vector<Events> events;
    aclrtEvent origin{}, gate{}, finish{};

    std::vector<int> capacities;
    int64_t cores{};

    static void timed(aclrtEvent& e) {
        check(aclrtCreateEventExWithFlag(&e, ACL_EVENT_TIME_LINE), "create timing event");
    }

    void initialize() {
        check(aclInit(nullptr), "aclInit");
        initialized = true;
        check(aclrtSetDevice(0), "set device");
        device = true;
        const char* target = aclrtGetSocName();
        if (!target || std::string(target).rfind("Ascend310P", 0) != 0)
            throw std::runtime_error("Ascend310P required");
        check(aclrtCreateContext(&context, 0), "create context");
        check(aclrtGetDeviceInfo(0, ACL_DEV_ATTR_AICORE_CORE_NUM, &cores), "query AI cores");
        timed(origin);
        timed(finish);
        check(aclrtCreateEvent(&gate), "create gate");
    }

    void setup(const Plan& p) {
        if (p.budget > cores) throw std::runtime_error("budget exceeds available AI cores");
        while (streams.size() < p.nodes.size() + 1) {
            streams.emplace_back();
            check(aclrtCreateStream(&streams.back()), "create stream");
        }
        while (events.size() < p.steps.size()) {
            events.emplace_back();
            auto& e = events.back();
            timed(e.begin);
            timed(e.end);
            check(aclrtCreateEvent(&e.done), "create completion event");
        }
        buffers.resize(streams.size());
        capacities.resize(streams.size());
        int seedTiles = 0;
        for (const auto& n : p.nodes) if (n.parents.empty()) seedTiles = std::max(seedTiles, n.tiles);
        for (size_t i = 0; i <= p.nodes.size(); ++i) {
            int tiles = i ? p.nodes[i-1].outputTiles : seedTiles;
            if (capacities[i] >= tiles) continue;
            if (buffers[i]) check(aclrtFree(buffers[i]), "grow tensor");
            buffers[i] = nullptr;
            capacities[i] = tiles;
            check(aclrtMalloc(&buffers[i], tiles * kTileElements * sizeof(float),
                              ACL_MEM_MALLOC_NORMAL_ONLY), "allocate tensor");
        }
        const char* soc = aclrtGetSocName();
        if (!soc) throw std::runtime_error("missing SoC name");
        std::cout << "{\"kind\":\"configuration\",\"soc\":\"" << soc
                  << "\",\"cores\":" << cores << ",\"streams\":[";
        for (size_t i = 1; i <= p.nodes.size(); ++i) {
            int32_t id;
            check(aclrtStreamGetId(streams[i], &id), "get stream ID");
            std::cout << (i == 1 ? "" : ",") << id;
        }
        std::cout << "]}\n";
    }

    ~Runtime() {
        for (auto s : streams) if (s) aclrtSynchronizeStream(s);
        for (auto b : buffers) if (b) aclrtFree(b);
        for (auto e : events)
            for (auto handle : {e.begin, e.end, e.done}) if (handle) aclrtDestroyEvent(handle);
        for (auto e : {origin, gate, finish}) if (e) aclrtDestroyEvent(e);
        for (auto s : streams) if (s) aclrtDestroyStream(s);
        if (context) aclrtDestroyContext(context);
        if (device) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};

using Tensors = std::vector<std::vector<float>>;

Tensors prepare(const Plan& p, Runtime& rt, int run) {
    Tensors ref(1);
    int seedTiles = 0;
    for (const auto& n : p.nodes) if (n.parents.empty()) seedTiles = std::max(seedTiles, n.tiles);
    ref[0].resize(seedTiles * kTileElements);
    for (size_t i = 0; i < ref[0].size(); ++i)
        ref[0][i] = p.formulaUpdates ? float(i % kTileElements) :
            static_cast<float>((i * 17 + i / kTileElements + run) % 251);
    size_t bytes = ref[0].size() * sizeof(float);
    check(aclrtMemcpy(rt.buffers[0], bytes, ref[0].data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "seed");
    std::vector<std::vector<uint32_t>> counts;
    if (p.formulaUpdates) {
        for (const auto& n : p.nodes) counts.emplace_back(n.outputTiles, p.formulaUpdates);
        if (p.balancedUpdates) for (const auto& s : p.steps) {
            const uint64_t total = uint64_t(p.formulaUpdates) * s.count;
            for (int block = 0; block < s.blocks; ++block) {
                const auto quota = total / s.blocks + (uint64_t(block) < total % s.blocks);
                const int tiles = (std::max(s.count, s.blocks) - block + s.blocks - 1) / s.blocks;
                for (int k = 0; k < tiles; ++k)
                    counts[s.node][s.outputFirst + block + k * s.blocks] = quota / tiles + (uint64_t(k) < quota % tiles);
            }
        }
    }
    for (const auto& n : p.nodes) {
        std::vector<float> values(n.outputTiles * kTileElements);
        if (p.formulaUpdates) {
            static std::map<uint32_t, std::array<float, kTileElements>> cache;
            for (int tile = 0; tile < n.outputTiles; ++tile) {
                const uint32_t iterations = counts[ref.size()-1][tile];
                auto [it, inserted] = cache.try_emplace(iterations);
                if (inserted) for (uint32_t lane = 0; lane < kTileElements; ++lane) {
                    float x = float(lane);
                    for (uint32_t j = lane; j < iterations; j += kTileElements)
                        x = std::sin(x) * std::cos(x) + std::sqrt(x + 1.0f);
                    it->second[lane] = x;
                }
                std::copy(it->second.begin(), it->second.end(), values.begin() + tile * kTileElements);
            }
        } else for (size_t i = 0; i < values.size(); ++i) {
            values[i] = 1.0f + static_cast<float>((i / kTileElements + ref.size()) % 8);
            if (n.parents.empty()) values[i] += ref[0][i];
            for (int parent : n.parents) {
                const auto& input = ref[parent + 1];
                values[i] += input[i % input.size()];
            }
            if (n.iterations > 1) {
                constexpr float unitLimit = 16777216.0f;
                if (values[i] >= unitLimit) values[i] += 1.0f;
                else values[i] = std::min(unitLimit, values[i] + float(n.iterations - 1));
            }
        }
        bytes = values.size() * sizeof(float);
        check(aclrtMemset(rt.buffers[ref.size()], bytes, 0xff, bytes), "poison output");
        ref.push_back(std::move(values));
    }
    return ref;
}

void launchKernel(const Plan& p, Runtime& rt, size_t i, int blocks, aclrtStream stream, bool batchTiles = false) {
    const auto& s = p.steps[i];
    if (p.formulaUpdates) {
        DagFormulaLaunch(blocks, stream, rt.buffers[0], rt.buffers[s.node + 1],
                         s.outputFirst, s.count, p.formulaUpdates, p.balancedUpdates, batchTiles);
        check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "launch DAG formula kernel");
        return;
    }
    const auto& parents = p.nodes[s.node].parents;
    DagInputs shape{{}, uint32_t(s.first), uint32_t(s.count), uint32_t(p.nodes[s.node].iterations), uint32_t(s.node + 1)};
    std::array<void*, kDagParents> args{};
    args.fill(rt.buffers[0]);
    shape.sizes[0] = p.nodes[s.node].tiles;
    for (size_t j = 0; j < parents.size(); ++j) {
        args[j] = rt.buffers[parents[j] + 1];
        shape.sizes[j] = p.nodes[parents[j]].tiles;
    }
    DagLaunch(blocks, stream, args.data(), rt.buffers[s.node + 1], shape);
    check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "launch DAG kernel");
}

void launch(const Plan& p, Runtime& rt, size_t i, int blocks) {
    const auto& s = p.steps[i];
    const auto stream = rt.streams[s.node + 1];
    if (s.waits.empty()) check(aclrtStreamWaitEvent(stream, rt.gate), "wait for start");
    for (int w : s.waits) check(aclrtStreamWaitEvent(stream, rt.events[w].done), "wait for dependency");
    auto& e = rt.events[i];
    check(aclrtRecordEvent(e.begin, stream), "record start");
    launchKernel(p, rt, i, blocks, stream);
    check(aclrtRecordEvent(e.end, stream), "record end");
    check(aclrtRecordEvent(e.done, stream), "record completion");
}

double elapsed(aclrtEvent a, aclrtEvent b) {
    float ms;
    check(aclrtEventElapsedTime(&ms, a, b), "read device time");
    if (!std::isfinite(ms) || ms < 0) throw std::runtime_error("invalid event interval");
    return ms;
}

void verify(Runtime& rt, const Tensors& ref, bool formula) {
    for (size_t i = 1; i < ref.size(); ++i) {
        std::vector<float> output(ref[i].size());
        const size_t bytes = output.size() * sizeof(float);
        check(aclrtMemcpy(output.data(), bytes, rt.buffers[i], bytes, ACL_MEMCPY_DEVICE_TO_HOST), "read output");
        for (size_t j = 0; j < output.size(); ++j) {
            if (!(std::abs(output[j] - ref[i][j]) <= (formula ? 1e-4f : 0.0f)))
                throw std::runtime_error("incorrect tensor at node " + std::to_string(i) +
                    " element " + std::to_string(j) + ": " + std::to_string(output[j]) +
                    " expected " + std::to_string(ref[i][j]));
        }
    }
}

void execute(const Plan& p, Runtime& rt, int run) {
    const auto ref = prepare(p, rt, run);
    const size_t n = p.steps.size();
    std::vector<int> blocks(n);
    std::vector<bool> done(n), sink(n, true);
    for (const auto& s : p.steps) for (int w : s.waits) sink[w] = false;
    const auto begin = Clock::now();
    const auto control = rt.streams[0];
    check(aclrtRecordEvent(rt.origin, control), "record origin");
    check(aclrtRecordEvent(rt.gate, control), "release workers");
    int free = p.budget;
    size_t submitted = 0;
    Clock::duration launchApiTime{};
    while (submitted < n) {
        for (size_t i = 0; i < n; ++i) {
            if (!blocks[i] || done[i]) continue;
            aclrtEventRecordedStatus status;
            check(aclrtQueryEventStatus(rt.events[i].done, &status), "query completion");
            if (status == ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                done[i] = true;
                free += blocks[i];
            }
        }
        for (size_t i = 0; i < n && free > 0; ++i) {
            const auto& s = p.steps[i];
            if (blocks[i] || (!p.greedy && free < s.blocks)) continue;
            if (!std::all_of(s.waits.begin(), s.waits.end(), [&](int w) { return done[w]; })) continue;
            blocks[i] = std::min(s.blocks, free);
            const auto beforeLaunch = Clock::now();
            launch(p, rt, i, blocks[i]);
            launchApiTime += Clock::now() - beforeLaunch;
            free -= blocks[i];
            ++submitted;
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (sink[i]) check(aclrtStreamWaitEvent(control, rt.events[i].done), "join sink");
    check(aclrtRecordEvent(rt.finish, control), "record graph completion");
    const auto submittedAt = Clock::now();
    check(aclrtSynchronizeStream(control), "wait for graph");
    const auto end = Clock::now();
    for (size_t i = 1; i <= p.nodes.size(); ++i)
        check(aclrtSynchronizeStream(rt.streams[i]), "collect worker timestamps");
    verify(rt, ref, p.formulaUpdates != 0);
    const double device = elapsed(rt.origin, rt.finish);
    std::vector<double> stops(n);
    auto ms = [&](auto time) { return std::chrono::duration<double, std::milli>(time - begin).count(); };
    std::cout << "{\"kind\":\"sample\",\"run\":" << run << ",\"warmup\":" << (run < p.warmup ? "true" : "false")
              << ",\"correct\":true,\"device_ms\":" << device << ",\"host_ms\":" << ms(end)
              << ",\"submit_ms\":" << ms(submittedAt) << ",\"launch_api_ms\":"
              << std::chrono::duration<double, std::milli>(launchApiTime).count() << ",\"steps\":[";
    for (size_t i = 0; i < n; ++i) {
        const auto& e = rt.events[i];
        const double start = elapsed(rt.origin, e.begin);
        stops[i] = elapsed(rt.origin, e.end);
        for (int w : p.steps[i].waits)
            if (stops[w] > start + 0.001) throw std::runtime_error("dependency order violation");
        if (stops[i] > device + 0.001 || stops[i] < start)
            throw std::runtime_error("invalid graph timeline");
        std::cout << (i ? "," : "") << "{\"blocks\":" << blocks[i] << ",\"start_ms\":" << start
                  << ",\"end_ms\":" << stops[i] << ",\"duration_ms\":" << elapsed(e.begin, e.end) << "}";
    }
    std::cout << "]}\n";
}

struct ReplayGraph {
    aclmdlRI model{};
    std::vector<aclrtStream> streams;
    std::vector<aclrtNotify> signals;
    std::vector<int> stepStreams;

    void build(const Plan& p, Runtime& rt, bool reuse, bool batchTiles) {
        size_t streamCount = p.referenceGraph ? p.steps.size() : p.nodes.size();
        if (reuse) {
            if (!p.referenceGraph) throw std::runtime_error("stream reuse requires explicit reference graph dependencies");
            std::vector<std::vector<int>> waits;
            for (const auto& step : p.steps) waits.push_back(step.waits);
            stepStreams = replayChains(waits);
            streamCount = 1 + *std::max_element(stepStreams.begin(), stepStreams.end());
        } else {
            for (size_t i = 0; i < p.steps.size(); ++i)
                stepStreams.push_back(p.referenceGraph ? static_cast<int>(i) : p.steps[i].node);
        }
        check(aclmdlRIBuildBegin(&model, 0), "begin replay graph");
        streams.resize(streamCount);
        for (auto& stream : streams) {
            check(aclrtCreateStreamWithConfig(&stream, 0, ACL_STREAM_PERSISTENT), "create model stream");
            check(aclmdlRIBindStream(model, stream, ACL_MODEL_STREAM_FLAG_HEAD), "bind model stream");
        }
        const size_t end = p.steps.size();
        auto streamIndex = [&](size_t step) -> size_t {
            step = std::min(step, end - 1);
            return stepStreams[step];
        };
        std::vector<std::vector<aclrtNotify>> before(end + 1), after(end);
        std::vector<bool> sink(end, true);
        auto connect = [&](size_t first, size_t second) {
            if (streamIndex(first) == streamIndex(second)) return;
            signals.emplace_back();
            check(aclrtCreateNotify(&signals.back(), ACL_NOTIFY_DEFAULT), "create graph dependency");
            before[second].push_back(signals.back());
            after[first].push_back(signals.back());
        };
        for (size_t i = 0; i < end; ++i)
            for (int w : p.steps[i].waits) {
                sink[w] = false;
                connect(w, i);
            }
        for (size_t i = 0; i < end; ++i) if (sink[i]) connect(i, end);
        for (size_t i = 0; i <= end; ++i) {
            auto stream = streams[streamIndex(i)];
            for (auto signal : before[i])
                check(aclrtWaitAndResetNotify(signal, stream, 0), "encode graph wait");
            if (i == end) {
                check(aclmdlRIEndTask(model, stream), "encode graph completion");
            } else {
                launchKernel(p, rt, i, p.steps[i].blocks, stream, batchTiles);
                for (auto signal : after[i]) check(aclrtRecordNotify(signal, stream), "encode graph signal");
            }
        }
        check(aclmdlRIBuildEnd(model, nullptr), "finalize replay graph");
    }

    ~ReplayGraph() {
        for (auto stream : streams) if (stream && model) aclmdlRIUnbindStream(model, stream);
        if (model) aclmdlRIDestroy(model);
        for (auto stream : streams) if (stream) aclrtDestroyStream(stream);
        for (auto signal : signals) if (signal) aclrtDestroyNotify(signal);
    }
};

void replayPair(Runtime& rt, const char* a, const char* b, bool profile, int reusePlans, int batchPlans) {
    const std::array<Plan, 2> plans{readPlan(a), readPlan(b)};
    const auto& first = plans[0];
    if (first.warmup != plans[1].warmup || first.repeats != plans[1].repeats ||
        first.budget != plans[1].budget || first.formulaUpdates != plans[1].formulaUpdates ||
        first.nodes.size() != plans[1].nodes.size())
        throw std::runtime_error("mismatched graph pair");
    for (size_t i = 0; i < first.nodes.size(); ++i) {
        const auto& x = first.nodes[i];
        const auto& y = plans[1].nodes[i];
        if (x.tiles != y.tiles || x.iterations != y.iterations || x.parents != y.parents)
            throw std::runtime_error("mismatched node workload");
    }
    for (auto& p : plans) rt.setup(p);
    std::array<ReplayGraph, 2> graphs;
    for (int j = 0; j < 2; ++j) {
        graphs[j].build(plans[j], rt, j < reusePlans, j < batchPlans);
        if (profile) {
            std::vector<int32_t> ids;
            for (auto stream : graphs[j].streams) {
                int32_t id;
                check(aclrtStreamGetId(stream, &id), "get replay stream ID");
                ids.push_back(id);
            }
            std::cout << "{\"kind\":\"replay_streams\",\"plan\":" << j << ",\"steps\":[";
            for (size_t i = 0; i < plans[j].steps.size(); ++i)
                std::cout << (i ? "," : "") << ids[graphs[j].stepStreams[i]];
            std::cout << "]}\n";
        }
    }
    const auto stream = rt.streams[0];
    for (int run = 0; run < first.warmup + first.repeats; ++run) {
        for (int j = 0; j < 2; ++j) {
            int idx = (run + j) % 2;
            const auto ref = prepare(plans[idx], rt, run);
            const auto begin = Clock::now();
            check(aclmdlRIExecuteAsync(graphs[idx].model, stream), "submit replay graph");
            check(aclrtSynchronizeStream(stream), "synchronize replay graph");
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            verify(rt, ref, first.formulaUpdates != 0);
            std::cout << "{\"kind\":\"replay\",\"plan\":" << idx << ",\"run\":" << run
                      << ",\"correct\":true,\"host_ms\":" << ms << "}\n";
        }
    }
}

}

int main(int argc, char** argv) {
    try {
        const bool pair = (argc == 4 || argc == 5) &&
            (std::string(argv[1]) == "--replay-pair" || std::string(argv[1]) == "--profile-replay-pair");
        if (argc != 2 && !pair)
            throw std::runtime_error("usage: dag_bench PLAN | --paired-worker | [--replay-pair|--profile-replay-pair] PLAN PLAN [--reuse-first|--reuse-both|--batch-first|--batch-both]");
        int reusePlans = 0, batchPlans = 0;
        if (argc == 5) {
            const std::string option = argv[4];
            if (option == "--reuse-first") reusePlans = 1;
            else if (option == "--reuse-both") reusePlans = 2;
            else if (option == "--batch-first") batchPlans = 1;
            else if (option == "--batch-both") batchPlans = 2;
            else throw std::runtime_error("unknown replay option: " + option);
        }
        Runtime rt;
        std::cout.precision(9);
        rt.initialize();
        if (pair) {
            replayPair(rt, argv[2], argv[3], std::string(argv[1]) == "--profile-replay-pair", reusePlans, batchPlans);
        } else if (std::string(argv[1]) == "--paired-worker") {
            std::string first, second;
            while (std::getline(std::cin, first)) {
                if (!std::getline(std::cin, second)) throw std::runtime_error("missing paired plan");
                const std::array<Plan, 2> plans{readPlan(first.c_str()), readPlan(second.c_str())};
                if (plans[0].warmup != plans[1].warmup || plans[0].repeats != plans[1].repeats)
                    throw std::runtime_error("unmatched paired sample counts");
                for (const auto& plan : plans) rt.setup(plan);
                for (int run = 0; run < plans[0].warmup + plans[0].repeats; ++run)
                    for (int j = 0; j < 2; ++j) execute(plans[(run + j) % 2], rt, run);
                std::cout << "complete" << std::endl;
            }
        } else {
            const auto plan = readPlan(argv[1]);
            rt.setup(plan);
            for (int i = 0; i < plan.warmup + plan.repeats; ++i) execute(plan, rt, i);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "dag_bench: " << e.what() << '\n';
        return 1;
    }
}
