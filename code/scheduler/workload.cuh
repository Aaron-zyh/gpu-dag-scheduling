// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cuda_runtime.h>
#include <cmath>

// Shared synthetic workload used by the CUDA schedulers.
__global__ void workKernel(int nodeId, int segmentIdx, float workload,
                          int parallelism, int* output, int* counters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 计算这个kernel实例的counter索引（简单映射：使用nodeId）
    int counterIdx = nodeId;

    // 总工作量
    int totalWork = (int)(workload) * 1000000;
    int threadWork = totalWork / (gridDim.x * blockDim.x);
    float x = (float)idx;
    int threadWorkDone = 0;
    // 每个线程循环工作，直到全局counter达到目标
    // while (atomicAdd(&counters[counterIdx], 0) < totalWork) {  // 原子读取
    //     x = sinf(x) * cosf(x) + sqrtf(x + 1.0f);

    //     // 完成一个工作单元后，原子递增counter
    //     int oldCount = atomicAdd(&counters[counterIdx], 1);

    //     // 如果已经达到目标，退出（避免超量工作）
    //     if (oldCount >= totalWork) {
    //         break;
    //     }
    // }
    for (int i = 0; i < threadWork; i++) {
        x = sinf(x) * cosf(x) + sqrtf(x + 1.0f);
        threadWorkDone++;
    }
    if (idx < parallelism * 1536) {
        output[idx] = (int)x;
    }
}
