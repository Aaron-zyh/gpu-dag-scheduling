// Copyright (c) 2026 Yuanhai Zhang and contributors
// SPDX-License-Identifier: MIT

#include <cuda_runtime.h>
#include <iostream>

int main() {
    cudaDeviceProp p;
    cudaError_t status = cudaGetDeviceProperties(&p, 0);
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status);
        return 1;
    }
    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    std::cout << "{\"name\":\"" << p.name << "\",\"sm\":"
              << p.multiProcessorCount << ",\"cc\":" << p.major * 10 + p.minor
              << ",\"integrated\":" << p.integrated
              << ",\"runtime\":" << runtime << ",\"driver\":" << driver << "}";
    return 0;
}
