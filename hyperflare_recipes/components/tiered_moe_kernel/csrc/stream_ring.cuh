// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tiered_moe::stream_ring {

#ifdef __CUDACC__
#define RING_INLINE __host__ __device__ __forceinline__
#else
#define RING_INLINE inline
#endif

RING_INLINE bool streaming_width(int width) {
    return width == 12 || width == 16;
}

template <typename T>
RING_INLINE void copy(T* dst, const T* src, int64_t count, int start, int stride) {
    for (int64_t i = start; i < count; i += stride) dst[i] = src[i];
}

RING_INLINE bool fits(
    int64_t slots, int requested, int first_idle, int layers, int64_t end, uint64_t pool, bool full_resident = false
) {
    return requested >= 64 && (full_resident || slots >= requested) && first_idle > 0 && first_idle < layers
        && end > 0 && static_cast<uint64_t>(end) <= pool;
}

RING_INLINE int partition(
    const uint8_t* active, const uint8_t* hit, int experts, int32_t* cold, int& resident
) {
    int count = 0;
    resident = 0;
    for (int e = 0; e < experts; ++e) {
        if (!active[e]) continue;
        if (hit[e]) ++resident;
        else cold[count++] = e;
    }
    return count;
}

RING_INLINE bool accept(int id, int selected, int seen) {
    return id == selected && seen == 0;
}

RING_INLINE bool complete(int group_id, int seen) {
    return seen == (group_id >= 0 ? 1 : 0);
}

RING_INLINE int offset(int wave, int width) {
    return (wave & 1) * width;
}

RING_INLINE bool owns(int slot, int64_t base, int wave, int width, int lane, uint64_t expected, uint64_t actual) {
    return slot == base + offset(wave, width) + lane && expected != 0 && expected == actual;
}

RING_INLINE int group(int id, int hit, int rank, int logical_width, bool direct) {
    if (id < 0) return -1;
    return direct || hit >= 0 ? 0 : 1 + rank / logical_width;
}

RING_INLINE float had4(float a, float b, float c, float d, int warp) {
    if (warp & 1) b = -b;
    if (warp & 2) c = -c;
    if (warp == 1 || warp == 2) d = -d;
    return (((a + b) + c) + d) * .5f;
}

RING_INLINE int64_t lane_offset(int edge, int hidden, int bytes) {
    return static_cast<int64_t>(edge) * hidden * bytes;
}

#undef RING_INLINE

}  // namespace tiered_moe::stream_ring
