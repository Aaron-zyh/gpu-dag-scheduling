// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#include "dag.h"
#include "workload.h"
#include "kernel_operator.h"
#include "lib/math/sin.h"
#include "lib/math/cos.h"

using namespace AscendC;

__aicore__ inline void formulaRound(LocalTensor<float> x, LocalTensor<float> sine, LocalTensor<float> cosine,
                                    LocalTensor<float> root, LocalTensor<uint8_t> shared, uint32_t lanes) {
    Sin<float>(sine, x, shared, lanes);
    PipeBarrier<PIPE_V>();
    Cos<float>(cosine, x, shared, lanes);
    PipeBarrier<PIPE_V>();
    Mul(sine, sine, cosine, lanes);
    Adds(root, x, 1.0f, lanes);
    PipeBarrier<PIPE_V>();
    Sqrt(root, root, lanes);
    PipeBarrier<PIPE_V>();
    Add(x, sine, root, lanes);
    PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void dag_formula(GM_ADDR seed, GM_ADDR output,
    uint32_t first, uint32_t count, uint32_t updates, uint32_t quotient, uint32_t remainder) {
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(seed));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> temporaries, scratch;
    constexpr uint32_t bytes = kTileElements * sizeof(float);
    pipe.InitBuffer(inputs, 1, bytes);
    pipe.InitBuffer(outputs, 1, bytes);
    pipe.InitBuffer(temporaries, 3 * bytes);
    pipe.InitBuffer(scratch, 32 * 1024);
    auto sine = temporaries.Get<float>();
    auto cosine = sine[kTileElements];
    auto root = sine[2 * kTileElements];
    auto shared = scratch.Get<uint8_t>();
    uint32_t perTile = updates, extraTiles = 0;
    if (quotient || remainder) {
        const uint32_t block = GetBlockIdx();
        const uint32_t tiles = count / GetBlockNum() + (block < count % GetBlockNum());
        const uint32_t share = quotient + (block < remainder);
        perTile = share / tiles;
        extraTiles = share % tiles;
    }
    for (uint32_t local = GetBlockIdx(); local < count; local += GetBlockNum()) {
        const uint32_t tileUpdates = perTile + (extraTiles > 0);
        if (extraTiles > 0) --extraTiles;
        auto input = inputs.AllocTensor<float>();
        DataCopy(input, source, kTileElements);
        inputs.EnQue(input);
        auto initial = inputs.DeQue<float>();
        auto x = outputs.AllocTensor<float>();
        Adds(x, initial, 0.0f, kTileElements);
        PipeBarrier<PIPE_V>();
        inputs.FreeTensor(initial);
        for (uint32_t done = 0; done < tileUpdates; done += kTileElements) {
            const uint32_t lanes = tileUpdates - done < kTileElements ? tileUpdates - done : kTileElements;
            formulaRound(x, sine, cosine, root, shared, lanes);
        }
        outputs.EnQue(x);
        auto ready = outputs.DeQue<float>();
        DataCopy(destination[(first + local) * kTileElements], ready, kTileElements);
        outputs.FreeTensor(ready);
    }
}

extern "C" __global__ __aicore__ void dag_formula_batch(GM_ADDR seed, GM_ADDR output,
    uint32_t first, uint32_t count, uint32_t updates, uint32_t quotient, uint32_t remainder) {
    GlobalTensor<float> source, destination;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(seed));
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputs;
    TQue<QuePosition::VECOUT, 1> outputs;
    TBuf<QuePosition::VECCALC> temporaries, scratch;
    constexpr uint32_t width = 2 * kTileElements;
    constexpr uint32_t bytes = width * sizeof(float);
    pipe.InitBuffer(inputs, 1, bytes / 2);
    pipe.InitBuffer(outputs, 1, bytes);
    pipe.InitBuffer(temporaries, 3 * bytes);
    pipe.InitBuffer(scratch, 64 * 1024);
    auto sine = temporaries.Get<float>();
    auto cosine = sine[width];
    auto root = sine[2 * width];
    auto shared = scratch.Get<uint8_t>();
    const uint32_t block = GetBlockIdx(), blocks = GetBlockNum();
    const uint32_t tiles = count / blocks + (block < count % blocks);
    const uint32_t share = quotient + (block < remainder);
    const uint32_t perTile = quotient || remainder ? share / tiles : updates;
    const uint32_t extra = share % tiles;
    for (uint32_t k = 0; k < tiles; k += 2) {
        const bool paired = k + 1 < tiles;
        auto input = inputs.AllocTensor<float>();
        DataCopy(input, source, kTileElements);
        inputs.EnQue(input);
        auto initial = inputs.DeQue<float>();
        auto x = outputs.AllocTensor<float>();
        Adds(x, initial, 0.0f, kTileElements);
        if (paired) Adds(x[kTileElements], initial, 0.0f, kTileElements);
        PipeBarrier<PIPE_V>();
        inputs.FreeTensor(initial);
        const uint32_t firstUpdates = perTile + (k < extra);
        const uint32_t lastUpdates = perTile + (k + uint32_t(paired) < extra);
        const uint32_t rounds = lastUpdates / kTileElements;
        for (uint32_t j = 0; j < rounds; ++j)
            formulaRound(x, sine, cosine, root, shared, paired ? width : kTileElements);
        const uint32_t firstTail = firstUpdates - rounds * kTileElements;
        const uint32_t lastTail = lastUpdates % kTileElements;
        if (firstTail) formulaRound(x, sine, cosine, root, shared, firstTail);
        if (paired && lastTail) formulaRound(x[kTileElements], sine, cosine, root, shared, lastTail);
        outputs.EnQue(x);
        auto ready = outputs.DeQue<float>();
        const uint32_t tile = first + block + k * blocks;
        DataCopy(destination[tile * kTileElements], ready, kTileElements);
        if (paired) DataCopy(destination[(tile + blocks) * kTileElements], ready[kTileElements], kTileElements);
        outputs.FreeTensor(ready);
    }
}

void DagFormulaLaunch(uint32_t blocks, void* stream, void* seed, void* output,
                      uint32_t first, uint32_t count, uint32_t updates, bool balanced, bool batchTiles) {
    const uint64_t total = balanced && count % blocks ? uint64_t(count) * updates : 0;
    if (batchTiles && balanced && count >= 2 * blocks) {
        dag_formula_batch<<<blocks, nullptr, stream>>>(static_cast<uint8_t*>(seed), static_cast<uint8_t*>(output),
            first, count, updates, uint32_t(total / blocks), uint32_t(total % blocks));
        return;
    }
    if (balanced && blocks > count) count = blocks;
    dag_formula<<<blocks, nullptr, stream>>>(static_cast<uint8_t*>(seed),
        static_cast<uint8_t*>(output), first, count, updates, uint32_t(total / blocks), uint32_t(total % blocks));
}

void DagFormulaLaunch(uint32_t blocks, void* stream, void* seed, void* output,
                      uint32_t first, uint32_t count, uint32_t updates, bool balanced) {
    DagFormulaLaunch(blocks, stream, seed, output, first, count, updates, balanced, false);
}
