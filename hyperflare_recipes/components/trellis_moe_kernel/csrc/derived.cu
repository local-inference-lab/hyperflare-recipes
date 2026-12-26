// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
// Magnitude prediction and threshold search by Claude. Native integration,
// page encoding and tests by OpenAI Codex GPT-6.
#include "derived.cuh"
#include "derived_launch.cuh"

namespace trellis {
namespace {
using Up = Layout<FLARE_TRELLIS_INTERMEDIATE, 160, 768>;
using Down = Layout<5120, FLARE_TRELLIS_INTERMEDIATE / 32, 384>;

template <class T, int R> FI float block_sum(const u32 *weights, int c, int col, int lane) {
    const Lc lc = lane_const<R>(lane);
    u32 b[2][2][2];
    cfor<2>([&]<int h>() {
        const auto *p = weights + ((2 * col + ((lane & 3) >> 1)) * (T::rows / 16) + 2 * c + h) * TWR<R>;
        Raw<R> raw;
        raw.w[0] = p[lc.oa];
        raw.w[1] = p[lc.ob];
        if constexpr (R > 0)
            raw.w[2] = p[lc.ob + 1];
        decode16s<R>(raw, lc, b[h]);
    });
    return magnitude<R>(b, lane);
}

template <class T> FI int cell(int section, int row, int col) {
    return (section * T::rows + row) * T::cols + col;
}

// Read each rate bank in bounded batches. Slots are not expert IDs and
// the gate and up matrices appear in the opposite order in CSF.
template <class T, int R>
__global__ void observe(const u32 *bank, const int *sections, const u8 *source, i64 bytes, u16 *samples) {
    const int g = blockIdx.x, lane = threadIdx.x & 31, c = 4 * (g / T::cg) + threadIdx.x / 32;
    const int section = sections[blockIdx.y], col = 4 * (g % T::cg);
    if (unsigned(section) >= T::sections)
        __trap();
    const auto *weights = bank + blockIdx.y * (T::rows * T::cols / 8) * TWR<R>;
    const auto table = csf<T::rows, T::cols, T::sections>(source, bytes);
    __shared__ u32 sh[4][32][4];
    u32 word;
    scale_words<T::rows, T::cols, 1>(table, section, c, col / 4, sh[threadIdx.x / 32], lane, &word);
    const int r = 32 * c + 8 * (lane & 3) + (lane >> 2);
    cfor<4>([&]<int j>() {
        const int twice = min(255, int(2 * block_sum<T, R>(weights, c, col + j, lane)));
        samples[cell<T>(section, r, col + j)] = ((word >> (8 * j)) & 255) | (twice << 8);
    });
}

// Moving the threshold past a sample adds one error for an exact base
// and removes one for base+1. Other values already require an exception.
template <class T> __global__ void fit(const u16 *samples, u16 *pairs, u16 *exceptions, int *used) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= T::size)
        return;
    const auto *x = samples + row * T::cols;
    int histogram[256] = {};
    for (int i = 0; i < T::cols; ++i)
        ++histogram[x[i] & 255];
    int median = 0, n = 0;
    while (n + histogram[median] <= T::cols / 2)
        n += histogram[median++];
    int errors = T::cols + 1, base = 0, threshold = 0;
    for (int b = max(0, median - 1); b <= min(254, median + 1); ++b) {
        int change[256] = {};
        for (int i = 0; i < T::cols; ++i) {
            const int v = x[i] & 255;
            change[x[i] >> 8] += (v == b) - (v == b + 1);
        }
        int e = T::cols - histogram[b];
        for (int t = 0; t < 256; ++t) {
            if (e < errors) {
                errors = e;
                base = b;
                threshold = t;
            }
            e += change[t];
        }
    }
    pairs[row] = base | (threshold << 8);
    for (int i = 0; i < T::cols; ++i) {
        const int value = ((x[i] & 255) - ((x[i] >> 8) < threshold)) & 255;
        exceptions[row * T::cols + i] = value == base ? 256 : value;
        if (value != base)
            atomicExch(used + value, 1);
    }
}

// One warp per group. Count first, then use the inclusive scan of counts
// to emit positions in increasing order without atomics or fixed page caps.
template <class T, bool Write>
__global__ void encode(const u16 *exceptions, int *ends, const int *codes, u8 *dst, i64 bytes) {
    const int lane = threadIdx.x & 31, i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= T::sections * T::groups)
        return;
    const int section = i / T::groups, g = i % T::groups, page = g / 32;
    int start = 0;
    if constexpr (Write) {
        start = i ? ends[i - 1] : 0;
        const int p = i - g % 32, base = p ? ends[p - 1] : 0;
        auto *off = reinterpret_cast<u16 *>(dst + T::doff) + section * T::pre + g + page;
        if (base < 0 || start < base || ends[i] < start || ends[i] - base > 16384 ||
            ends[i] > T::size * T::cols || T::entries + 2ll * ends[i] > bytes)
            __trap();
        if (lane == 0) {
            if (g % 32 == 0) {
                reinterpret_cast<u32 *>(dst + T::dpage)[section * T::pages + page] = base;
                off[0] = 0;
            }
            off[1] = ends[i] - base;
        }
    }
    int count = 0;
    for (int pos = lane; pos < 512; pos += 32) {
        const int v = exceptions[cell<T>(section, 128 * (g / T::cg) + pos / 4, 4 * (g % T::cg) + pos % 4)];
        const u32 mask = __ballot_sync(0xffffffff, v != 256);
        if constexpr (Write) {
            if (v != 256) {
                const int k = start + count + __popc(mask & ((1u << lane) - 1));
                if (k >= ends[i] || unsigned(v) >= 256 || unsigned(codes[v]) >= 128)
                    __trap();
                reinterpret_cast<u16 *>(dst + T::entries)[k] = pos | (codes[v] << 9);
            }
        }
        count += __popc(mask);
    }
    if constexpr (!Write) {
        if (lane == 0)
            ends[i] = count;
    }
}

template <class T> __global__ void verify(const u16 *samples, const u8 *data, i64 bytes, int *errors) {
    const int section = blockIdx.y, g = blockIdx.x;
    const int c = 4 * (g / T::cg) + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int row = 32 * c + 8 * (lane & 3) + (lane >> 2);
    __shared__ u32 sh[4][32][4];
    const Derived<T> table(data, bytes);
    u32 word;
    const float threshold =
        residual_words<1>(table, section, c, g % T::cg, sh[threadIdx.x / 32], lane, &word);
    cfor<4>([&]<int j>() {
        const auto x = samples[cell<T>(section, row, 4 * (g % T::cg) + j)];
        const u8 got = (word >> (8 * j)) + ((x >> 8) < 2 * threshold);
        if (got != (x & 255))
            atomicAdd(errors, 1);
    });
}

__global__ void mark(const int *ids, int n, int *active) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(n) && unsigned(ids[i]) < 384)
        atomicExch(active + ids[i], 1);
}

template <class T, int R>
FI void expand_group(const u32 *weights, int section, int g, Derived<T> table, u8 *dest, i64 bytes,
                     u32 *bits) {
    const int lane = threadIdx.x & 31, i = threadIdx.x / 32, c = 4 * (g / T::cg) + i;
    const int r = 8 * (lane & 3) + (lane >> 2), row = 32 * c + r;
    const u32 pair = table.row(section, row);
    u32 code = 0;
    cfor<4>([&]<int j>() {
        const float mag = block_sum<T, R>(weights, c, 4 * (g % T::cg) + j, lane);
        code |= u32(2 * mag < (pair >> 8)) << j;
    });
    bits[32 * i + r] = code;
    if (g % T::cg == 0)
        dest[1024 + section * T::rows + row] = u8(pair);
    __syncthreads();
    // Keep all exceptions, including bit flips. Native absolute values
    // override the predicted bit plane; page boundaries stay identical.
    if (threadIdx.x < 64) {
        const int k = threadIdx.x;
        dest[T::code + 64 * (section * T::groups + g) + k] = bits[2 * k] | (bits[2 * k + 1] << 4);
    }
    const int page = g / 32;
    const u32 lo = table.boundary(section, g), hi = table.boundary(section, g + 1);
    const i64 values = T::pos + 2ll * table.count;
    if (hi < lo || values + (values - T::pos) / 2 > bytes)
        __trap();
    if (threadIdx.x == 0) {
        auto *offset = reinterpret_cast<u16 *>(dest + T::off) + section * T::pre + g + page;
        const u32 base = table.boundary(section, g - g % 32);
        if (base > lo || hi - base > 16384)
            __trap();
        if (g % 32 == 0) {
            reinterpret_cast<u32 *>(dest + T::page)[section * T::pages + page] = base;
            offset[0] = 0;
        }
        offset[1] = hi - base;
    }
    for (u32 j = lo + threadIdx.x; j < hi; j += blockDim.x) {
        const u32 e = table.entry(j), pos = e & 511, bit = (bits[pos / 4] >> (pos & 3)) & 1;
        reinterpret_cast<u16 *>(dest + T::pos)[j] = pos;
        dest[values + j] = u8(table.residual(e) + bit);
    }
    __syncthreads();
}

template <class T>
__global__ void expand(const int *active, const int *rates, const i64 *bases, const u32 *pool, i64 words,
                       const i64 *mapped, const u8 *src, i64 size, u8 *out, i64 bytes) {
    constexpr bool up = T::sections == 768;
    const int section = blockIdx.y, e = up ? section / 2 : section;
    const Derived<T> table(src, size);
    if (blockIdx.x == 0 && section == 0 && threadIdx.x == 0)
        *reinterpret_cast<i64 *>(out) = T::pos + 2ll * table.count;
    if (!active[e])
        return;
    const int rate = rates[e];
    const int tw = rate == 0 ? 16 : rate == 1 ? 20 : rate == 2 ? 24 : 32;
    const i64 offset = bases[up ? (section ^ 1) : section];
    const i64 limit = mapped ? *mapped / 4 : words;
    if (unsigned(rate) > 3 || limit <= 0 || offset < 0 || offset % 4 ||
        offset > limit - (T::rows * T::cols / 8) * tw)
        __trap();
    __shared__ u32 bits[128];
    for (int g = blockIdx.x; g < T::groups; g += gridDim.x) {
        cfor<4>([&]<int r>() {
            if (rate == r)
                expand_group<T, r>(pool + offset, section, g, table, out, bytes, bits);
        });
    }
}
} // namespace

cudaError_t read_bank(bool down, int rate, const u32 *bank, const int *sections, int n, const u8 *src,
                      i64 bytes, u16 *samples, cudaStream_t stream) {
    auto launch = [&]<class T>() {
        const dim3 grid(T::groups, n);
        auto call = [&]<int r>() {
            observe<T, r><<<grid, 128, 0, stream>>>(bank, sections, src, bytes, samples);
        };
        switch (rate) {
        case 0:
            call.template operator()<0>();
            break;
        case 1:
            call.template operator()<1>();
            break;
        case 2:
            call.template operator()<2>();
            break;
        case 3:
            call.template operator()<3>();
            break;
        }
    };
    if (down)
        launch.template operator()<Down>();
    else
        launch.template operator()<Up>();
    return cudaGetLastError();
}

cudaError_t count_residuals(bool down, const u16 *samples, u16 *pairs, u16 *exceptions, int *ends, int *used,
                            cudaStream_t stream) {
    auto launch = [&]<class T>() {
        fit<T><<<T::size / 128, 128, 0, stream>>>(samples, pairs, exceptions, used);
        encode<T, false>
            <<<(T::groups * T::sections + 3) / 4, 128, 0, stream>>>(exceptions, ends, nullptr, nullptr, 0);
    };
    if (down)
        launch.template operator()<Down>();
    else
        launch.template operator()<Up>();
    return cudaGetLastError();
}

cudaError_t store_residuals(bool down, const u16 *samples, const u16 *exceptions, int *ends, const int *codes,
                            u8 *out, i64 bytes, int *errors, cudaStream_t stream) {
    auto launch = [&]<class T>() {
        encode<T, true>
            <<<(T::groups * T::sections + 3) / 4, 128, 0, stream>>>(exceptions, ends, codes, out, bytes);
        verify<T><<<dim3(T::groups, T::sections), 128, 0, stream>>>(samples, out, bytes, errors);
    };
    if (down)
        launch.template operator()<Down>();
    else
        launch.template operator()<Up>();
    return cudaGetLastError();
}

cudaError_t expand_scales(const int *ids, int n, int *active, const int *rates, const i64 *base13,
                          const i64 *base2, const u32 *pool, i64 words, const i64 *mapped, ScaleView up,
                          ScaleView down, cudaStream_t stream) {
    const cudaError_t status = cudaMemsetAsync(active, 0, 384 * sizeof(int), stream);
    if (status != cudaSuccess)
        return status;
    mark<<<(unsigned(n) + 127) / 128, 128, 0, stream>>>(ids, n, active);
    expand<Up><<<dim3(32, Up::sections), 128, 0, stream>>>(active, rates, base13, pool, words, mapped,
                                                           up.data, up.size, up.out, up.bytes);
    expand<Down><<<dim3(32, Down::sections), 128, 0, stream>>>(active, rates, base2, pool, words, mapped,
                                                               down.data, down.size, down.out, down.bytes);
    return cudaGetLastError();
}
} // namespace trellis
