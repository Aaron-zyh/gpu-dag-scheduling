// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#include "dag.h"
#include "workload.h"
#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void dag_node(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e, GM_ADDR f, GM_ADDR g, GM_ADDR h,
    GM_ADDR output, DagInputs shape) {
    const float tags[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    GlobalTensor<float> source[kDagParents], destination;
    GM_ADDR addresses[] = {a, b, c, d, e, f, g, h};
    for (uint32_t i = 0; i < kDagParents && shape.sizes[i]; ++i)
        source[i].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(addresses[i]));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    pipe.InitBuffer(inputs, 1, kTileElements * sizeof(float));
    pipe.InitBuffer(outputs, 1, kTileElements * sizeof(float));
    for (uint32_t local = GetBlockIdx(); local < shape.count; local += GetBlockNum()) {
        const uint32_t tile = shape.first + local;
        auto result = outputs.AllocTensor<float>();
        for (uint32_t i = 0; i < kDagParents && shape.sizes[i]; ++i) {
            auto buffer = inputs.AllocTensor<float>();
            DataCopy(buffer, source[i][tile % shape.sizes[i] * kTileElements], kTileElements);
            inputs.EnQue(buffer);
            auto x = inputs.DeQue<float>();
            if (i == 0)
                Adds(result, x, tags[(tile + shape.node) % 8], kTileElements);
            else
                Add(result, result, x, kTileElements);
            PipeBarrier<PIPE_V>();
            inputs.FreeTensor(x);
        }
        for (uint32_t iteration = 1; iteration < shape.iterations; ++iteration) {
            Adds(result, result, 1.0f, kTileElements);
            PipeBarrier<PIPE_V>();
        }
        outputs.EnQue(result);
        auto ready = outputs.DeQue<float>();
        DataCopy(destination[tile * kTileElements], ready, kTileElements);
        outputs.FreeTensor(ready);
    }
}

void DagLaunch(uint32_t blocks, void* stream, void* const* inputs, void* output, DagInputs shape) {
    auto address = [&](int i) { return static_cast<uint8_t*>(inputs[i]); };
    dag_node<<<blocks, nullptr, stream>>>(address(0), address(1), address(2), address(3),
        address(4), address(5), address(6), address(7), static_cast<uint8_t*>(output), &shape);
}
