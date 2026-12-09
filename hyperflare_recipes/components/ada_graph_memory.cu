// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>

extern "C" __global__ void copy_local_bytes(uint8_t *dst, const uint8_t *src, uint64_t size) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

extern "C" __global__ void clear_local_bytes(uint8_t *dst, uint64_t size) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
        dst[i] = 0;
}
