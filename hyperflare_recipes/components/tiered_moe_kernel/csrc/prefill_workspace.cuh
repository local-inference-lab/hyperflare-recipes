// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

namespace tiered_moe {

// A capture pool retains every segment until all its graphs are destroyed.
// PyTorch handles suballocation and reuse within these disjoint segments.
struct CaptureWindow {
    uintptr_t base = 0;
    size_t size = 0;
    size_t used = 0;
    int device = -1;
    bool failed = false;

    void* take(size_t bytes, int rank_device) {
        if (!base || device != rank_device || !bytes || bytes % 512 || used > size || bytes > size - used) {
            failed = true;
            return nullptr;
        }
        auto* segment = reinterpret_cast<void*>(base + used);
        used += bytes;
        return segment;
    }
};

#ifdef __CUDACC__
#define PREFILL_INLINE __host__ __device__ __forceinline__
#else
#define PREFILL_INLINE inline
#endif

// The target slots form a contiguous prefix. The first bypass offset is
// checked before invalidation, including when the device pool was resized.
struct PrefillRange {
    int64_t end;
    int64_t experts;

    PREFILL_INLINE bool valid(const int64_t* meta, const int64_t* offsets) const {
        const int64_t bypass = meta[5];
        return end > 0 && experts > 0 && meta[0] == experts / 384 && meta[1] == 384
            && meta[3] <= experts && meta[4] == experts && bypass > 0 && bypass < meta[3]
            && meta[6] == meta[3] - bypass && !meta[12] && offsets[bypass] >= end;
    }

    PREFILL_INLINE bool overlaps(int slot, int64_t bypass, const int64_t* offsets) const {
        return slot >= 0 && slot < bypass && offsets[slot] < end;
    }

    // Retire both directions of each binding independently. A predictor or
    // idle refill may own a ticket before it becomes a resident. Keeping its
    // completion cookie lets normal demand retire the matching host ticket.
    PREFILL_INLINE void forget(
        int index, int64_t bypass, const int64_t* offsets,
        int32_t* resident, int32_t* transfer, int32_t* passing, uint8_t* commands,
        int32_t* owner, int32_t* global_owner, uint64_t* generation,
        uint64_t* used, uint64_t* pin, int32_t* ticket, uint64_t* cookie,
        uint8_t* count, uint8_t* unpack
    ) const {
        if (overlaps(resident[index], bypass, offsets)) resident[index] = -1;
        if (overlaps(transfer[index], bypass, offsets)) {
            transfer[index] = -1;
            passing[index] = 0;
            commands[index] = 0;
        }
        if (overlaps(index, bypass, offsets)) {
            owner[index] = global_owner[index] = ticket[index] = -1;
            generation[index] = used[index] = pin[index] = cookie[index] = 0;
            count[index] = unpack[index] = 0;
        }
    }
};

#undef PREFILL_INLINE
}  // namespace tiered_moe
