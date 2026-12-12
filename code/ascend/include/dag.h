// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

constexpr uint32_t kDagParents = 8;

struct DagInputs {
    uint32_t sizes[8];
    uint32_t first;
    uint32_t count;
    uint32_t iterations;
    uint32_t node;
};

void DagLaunch(uint32_t blocks, void* stream, void* const* inputs,
               void* output, DagInputs shape);

void DagFormulaLaunch(uint32_t blocks, void* stream, void* seed, void* output,
                      uint32_t first, uint32_t count, uint32_t updates, bool balanced);

void DagFormulaLaunch(uint32_t blocks, void* stream, void* seed, void* output,
                      uint32_t first, uint32_t count, uint32_t updates, bool balanced, bool batchTiles);
