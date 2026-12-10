"""SM89 MXFP8 activation encoding and single-row projection."""
import torch
import triton
import triton.language as tl

from .ada_blockscaled import _e4m3_round


@triton.jit
def _encode(X, A, S, M:tl.constexpr, K:tl.constexpr, SX:tl.constexpr, FLOOR:tl.constexpr, B:tl.constexpr):
    row = tl.program_id(0)
    k = tl.program_id(1)*B + tl.arange(0,B)
    x = tl.load(X + row*SX + k, k<K, 0.).to(tl.float32)
    groups = tl.reshape(x,(B//32,32))
    mx = tl.maximum(tl.max(tl.abs(groups),1),FLOOR)
    raw = tl.div_rn(mx,448.)
    exponent = ((raw.to(tl.uint32,bitcast=True)+0x7fffff)>>23).to(tl.int32)
    e = tl.where(mx == 0,127,tl.minimum(exponent,254))
    rounded = _e4m3_round(tl.div_rn(groups,tl.exp2(e.to(tl.float32)-127.)[:,None]))
    tl.store(A + row*K + k,tl.reshape(rounded,(B,)).to(tl.float8e4nv),k<K)
    g = tl.program_id(1)*(B//32) + tl.arange(0,B//32)
    tl.store(S + row*(K//32) + g,e,g<K//32)


@triton.jit
def _matvec(A, AS, W, WS, Y, M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,SA:tl.constexpr,
            SAS:tl.constexpr,SW:tl.constexpr,SWS:tl.constexpr,SY:tl.constexpr,
            BN:tl.constexpr,BK:tl.constexpr):
    m = tl.program_id(1)
    n = tl.program_id(0)*BN + tl.arange(0,BN)
    total = tl.full((BN,BK//32),0,tl.float32)
    for start in range(triton.cdiv(K,BK)):
        k = start*BK+tl.arange(0,BK)
        g = start*(BK//32)+tl.arange(0,BK//32)
        a = tl.load(A.to(tl.pointer_type(tl.float8e4nv))+m*SA+k,k<K,0.).to(tl.float32)
        w = tl.load(W.to(tl.pointer_type(tl.float8e4nv))+n[:,None]*SW+k[None,:],(n[:,None]<N)&(k[None,:]<K),0.).to(tl.float32)
        ea = tl.load(AS+m*SAS+g,g<K//32,127).to(tl.int32)
        ew = tl.load(WS+n[:,None]*SWS+g[None,:],(n[:,None]<N)&(g[None,:]<K//32),127).to(tl.int32)
        part = tl.sum(tl.reshape(a[None,:]*w,(BN,BK//32,32)),2)
        total += part * tl.exp2((ea[None,:]+ew-254).to(tl.float32))
    tl.store(Y+m*SY+n,tl.sum(total,1),n<N)
