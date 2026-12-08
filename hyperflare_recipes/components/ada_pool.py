"""NVFP4 routed experts that read the tiered device pool on Ada."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .ada_blockscaled import _e4m3_round, _round_e2m1


@triton.jit
def _quant(X, Ids, Weights, Experts, G, Q, S, K: tl.constexpr, TOP: tl.constexpr,
           DOWN: tl.constexpr, PER_EXPERT: tl.constexpr):
    route = tl.program_id(0)
    if tl.load(Weights + route) != 0:
        local = tl.load(Ids + route)
        expert = tl.load(Experts + local) if PER_EXPERT else 0
        enc = tl.load(G + expert)
        k = tl.arange(0, K)
        if DOWN:
            up = tl.load(X + route * (2*K) + k).to(tl.float32)
            gate = tl.load(X + route * (2*K) + K + k).to(tl.float32)
            x = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
        else:
            x = tl.load(X + (route // TOP) * K + k).to(tl.float32)
        groups = tl.reshape(x, (K//16, 16))
        mx = tl.max(tl.abs(groups), 1)
        raw = (mx.to(tl.float64) * enc.to(tl.float64) / 6.).to(tl.float32)
        scale = _e4m3_round(tl.minimum(raw, 448.))
        inv = tl.where(scale == 0, 0., libdevice.rcp_rn(tl.div_rn(scale, enc)))
        codes = (_round_e2m1(groups * inv[:, None]) * 2.).to(tl.int8)
        tl.store(Q + route*K + k, tl.reshape(codes, (K,)))
        tl.store(S + route*(K//16) + tl.arange(0, K//16), scale)


@triton.jit
def _int8x4(packed):
    return tl.inline_asm_elementwise(
        """{ .reg .b32 idx, sel, pos, neg;
        and.b32 idx, $1, 0x7777;
        prmt.b32 pos, 0x03020100, 0x0c080604, idx;
        prmt.b32 neg, 0xfdfeff00, 0xf4f8fafc, idx;
        shr.u32 sel, $1, 1;
        and.b32 sel, sel, 0x4444;
        or.b32 sel, sel, 0x3210;
        prmt.b32 $0, pos, neg, sel;
        }""", "=r,r", [packed.to(tl.uint32)], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _swizzle(n, g, K: tl.constexpr):
    return ((n[:, None]//128*(K//64) + g[None, :]//4)*512 +
            (n[:, None]%32)*16 + (n[:, None]//32%4)*4 + g[None, :]%4)


@triton.jit
def _gemv(Q, S, Pool, Slots, Experts, Ids, Weights, Alpha, Y, N: tl.constexpr,
          K: tl.constexpr, SLAB: tl.constexpr, OW: tl.constexpr, OS: tl.constexpr,
          PER_EXPERT: tl.constexpr, BN: tl.constexpr):
    route = tl.program_id(1)
    if tl.load(Weights + route) != 0:
        local = tl.load(Ids + route)
        slot = tl.load(Slots + local).to(tl.int64)
        expert = tl.load(Experts + local) if PER_EXPERT else 0
        base = Pool + slot * SLAB
        n = tl.program_id(0)*BN + tl.arange(0, BN)
        k = tl.arange(0, K//4)
        w = tl.load((base + OW).to(tl.pointer_type(tl.uint16)) + n[:, None]*(K//4) + k[None, :])
        a = tl.load(Q.to(tl.pointer_type(tl.int32)) + route*(K//4) + k)
        dp = tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, 0;", "=r,r,r",
                                       [_int8x4(w), a[None, :]], dtype=tl.int32, is_pure=True, pack=1)
        block = tl.sum(tl.reshape(dp, (BN, K//16, 4)), 2).to(tl.float32)
        g = tl.arange(0, K//16)
        sa = tl.load(S + route*(K//16) + g)
        sw = tl.load(base + OS + _swizzle(n, g, K)).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        acc = tl.sum(block * (sa[None, :] * sw), 1) * .25 * tl.load(Alpha + expert)
        tl.store(Y + route*N + n, acc)


@triton.jit
def _pack(Ids, Weights, Counts, Rows, R: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)*B + tl.arange(0, B)
    live = tl.load(Weights + r, r < R, 0) != 0
    e = tl.load(Ids + r, live, 0)
    at = tl.atomic_add(Counts + e, 1, mask=live, sem="relaxed")
    tl.store(Rows + e*R + at, r, live)


@triton.jit
def _tasks(Counts, Experts, Begins, Total, E: tl.constexpr, BM: tl.constexpr, B: tl.constexpr):
    e = tl.program_id(0)
    es = tl.arange(0, triton.next_power_of_2(E))
    counts = tl.load(Counts + es, es < E, 0)
    nt = tl.cdiv(counts, BM)
    start = tl.sum(tl.where(es < e, nt, 0), 0)
    i = tl.arange(0, B)
    count = tl.cdiv(tl.load(Counts + e), BM)
    tl.store(Experts + start + i, e, i < count)
    tl.store(Begins + start + i, i*BM, i < count)
    if e == E-1:
        tl.store(Total, start + count)


@triton.jit
def _grouped(Q, S, Pool, Slots, Experts, Alpha, Rows, Counts, TaskExpert, Begins, Total, Y,
             N: tl.constexpr, K: tl.constexpr, R: tl.constexpr, SLAB: tl.constexpr,
             OW: tl.constexpr, OS: tl.constexpr, PER_EXPERT: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    work = tl.program_id(0)
    end = tl.load(Total) * (N//BN)
    while work < end:
        task = work // (N//BN)
        n = (work % (N//BN))*BN + tl.arange(0, BN)
        e = tl.load(TaskExpert + task)
        ri = tl.load(Begins + task) + tl.arange(0, BM)
        mask = ri < tl.load(Counts + e)
        rows = tl.load(Rows + e*R + ri, mask, 0)
        slot = tl.load(Slots + e).to(tl.int64)
        expert = tl.load(Experts + e) if PER_EXPERT else 0
        base = Pool + slot*SLAB
        acc = tl.full((BM, BN), 0, tl.float32)
        for chunk in range(K//BK):
            k = chunk*BK + tl.arange(0, BK)
            q = tl.load(Q + rows[:, None]*K + k[None, :], mask[:, None], 0)
            g = chunk*(BK//16) + tl.arange(0, BK//16)
            sa = tl.load(S + rows[:, None]*(K//16) + g[None, :], mask[:, None], 0.)
            a = tl.reshape(tl.reshape(q.to(tl.float32), (BM,BK//16,16))*sa[:,:,None], (BM,BK))
            pk = chunk*(BK//4) + tl.arange(0,BK//4)
            w = tl.load((base + OW).to(tl.pointer_type(tl.uint16)) + n[:,None]*(K//4) + pk[None,:])
            word = _int8x4(w)
            w01 = tl.interleave(word.to(tl.int8), (word >> 8).to(tl.int8))
            w23 = tl.interleave((word >> 16).to(tl.int8), (word >> 24).to(tl.int8))
            wlo, whi = tl.split(tl.reshape(w01,(BN,BK//4,2)))
            whlo, whhi = tl.split(tl.reshape(w23,(BN,BK//4,2)))
            wvec = tl.interleave(tl.interleave(wlo,whlo), tl.interleave(whi,whhi))
            sw = tl.load(base + OS + _swizzle(n,g,K)).to(tl.float8e4nv,bitcast=True).to(tl.float32)
            b = tl.reshape(tl.reshape(wvec.to(tl.float32),(BN,BK//16,16))*sw[:,:,None],(BN,BK))
            acc = tl.dot(a.to(tl.bfloat16), tl.trans(b.to(tl.bfloat16)), acc)
        tl.store(Y + rows[:,None]*N + n[None,:], acc * (.25 * tl.load(Alpha + expert)), mask[:,None])
        work += tl.num_programs(0)


@triton.jit
def _reduce(Parts, Weights, Out, TOP: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    m = tl.program_id(1)
    r = m*TOP + tl.arange(0, TOP)
    n = tl.program_id(0)*B + tl.arange(0, B)
    w = tl.load(Weights + r)
    x = tl.load(Parts + r[:,None]*H + n[None,:], w[:,None] != 0, 0)
    tl.store(Out + m*H + n, tl.sum(x*w[:,None],0))


def pool_experts(source, ids, weights, pool, experts, slots, scales, intermediate, capacity, slab, offsets):
    m, hidden = source.shape
    top = ids.shape[1]
    routes = m*top
    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=source.device)
    grouped = m > 8
    bm, bn, bk = 16, 64, 64
    if grouped:
        counts = torch.zeros(capacity, dtype=torch.int32, device=source.device)
        rows = empty((capacity,routes), torch.int32)
        tasks = triton.cdiv(routes,bm)+capacity
        task_experts = empty((tasks,), torch.int32)
        begins = empty((tasks,), torch.int32)
        total = empty((1,), torch.int32)
        _pack[(triton.cdiv(routes,128),)](ids,weights,counts,rows,routes,128)
        _tasks[(capacity,)](counts,task_experts,begins,total,capacity,bm,triton.next_power_of_2(triton.cdiv(routes,bm)))
    x = source
    for down,k,n,g,alpha,ow,os in (
        (False,hidden,2*intermediate,scales[0],scales[1],offsets[0],offsets[2]),
        (True,intermediate,hidden,scales[2],scales[3],offsets[1],offsets[3])):
        q = empty((routes,k), torch.int8)
        s = empty((routes,k//16), torch.float32)
        _quant[(routes,)](x,ids,weights,experts,g,q,s,k,top,down,g.numel()>1,enable_fp_fusion=False)
        x = empty((routes,n), torch.float32)
        if grouped:
            _grouped[(min(384,tasks*(n//bn)),)](q,s,pool,slots,experts,alpha,rows,counts,task_experts,
                  begins,total,x,n,k,routes,slab,ow,os,alpha.numel()>1,bm,bn,bk,num_warps=4)
        else:
            _gemv[(n//4,routes)](q,s,pool,slots,experts,ids,weights,alpha,x,n,k,slab,ow,os,alpha.numel()>1,4)
    out = empty((m,hidden),torch.float32)
    _reduce[(hidden//256,m)](x,weights,out,top,hidden,256)
    return out


@triton.jit
def _ready_weights(Ids, Weights, Active, Slots, Output, R: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)*B + tl.arange(0,B)
    local = tl.load(Ids+r,r<R,-1)
    valid = (local >= 0) & (local < tl.load(Active))
    slot = tl.load(Slots+local,valid,-1)
    weight = tl.load(Weights+r,r<R,0.)
    tl.store(Output+r,tl.where(slot >= 0,weight,0.),r<R)


@torch.library.custom_op("hyperflare_ada::nvfp4_pool", mutates_args=())
def nvfp4_pool(source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
               pool: torch.Tensor, active: torch.Tensor, experts: torch.Tensor,
               slots: torch.Tensor, scales: list[torch.Tensor], intermediate: int,
               capacity: int, slab: int, offsets: list[int]) -> torch.Tensor:
    # The active count also orders reads of the slot map against the next demand operation.
    ready = torch.empty_like(weights)
    _ready_weights[(triton.cdiv(weights.numel(),256),)](ids,weights,active,slots,ready,weights.numel(),256)
    return pool_experts(source,ids,ready,pool,experts,slots,scales,intermediate,capacity,slab,offsets)


@nvfp4_pool.register_fake
def _fake_nvfp4_pool(source,ids,weights,pool,active,experts,slots,scales,intermediate,capacity,slab,offsets):
    return torch.empty_like(source,dtype=torch.float32)
