// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

constexpr uint32_t kTileElements = 256;
constexpr uint32_t kMaxElements = 1u << 24;
constexpr uint32_t kMaxIterations = 1u << 20;

constexpr uint32_t PaddedElements(uint32_t elements) {
    return (elements + kTileElements - 1) / kTileElements * kTileElements;
}

void VectorLaunch(uint32_t blockDim, void* stream, uint8_t* input,
                  uint8_t* output, uint32_t tiles, uint32_t iterations);

void MinimalLaunch(void* stream, uint8_t* input, uint8_t* output);
