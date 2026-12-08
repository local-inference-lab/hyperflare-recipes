"""SM89 matrix products for Qwen's checkpoint-native MXFP8 and NVFP4 operands."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.tensor_metadata import record_numeric_tensor


@triton.jit
def _e4m3_round(x):
    # One FP32-to-E4M3 rounding step, including exact halfway values.
    return tl.inline_asm_elementwise(
        "{ .reg .b16 q,lo,hi; .reg .b32 halves; "
        "cvt.rn.satfinite.e4m3x2.f32 q,$1,$1; cvt.rn.f16x2.e4m3x2 halves,q; "
        "mov.b32 {lo,hi},halves; cvt.f32.f16 $0,lo; }",
        "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mx_mm(X, W, WS, Y, M:tl.constexpr, N:tl.constexpr, K:tl.constexpr,
           SX:tl.constexpr, SW:tl.constexpr, SS:tl.constexpr, SY:tl.constexpr,
           ENCODED:tl.constexpr, A16:tl.constexpr, XS, SXSC:tl.constexpr, MIN_AMAX:tl.constexpr,
           BM:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr):
    m = tl.program_id(0)*BM + tl.arange(0,BM)
    n = tl.program_id(1)*BN + tl.arange(0,BN)
    acc = tl.full((BM,BN),0,tl.float32)
    for start in range(triton.cdiv(K,BK)):
        k = start*BK+tl.arange(0,BK)
        off = m[:,None]*SX+k[None,:]
        mask = (m[:,None]<M)&(k[None,:]<K)
        if ENCODED:
            a = tl.load(X.to(tl.pointer_type(tl.uint8))+off, mask, 0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            bits = tl.load(XS+m[:,None]*SXSC+k[None,:]//32,(m[:,None]<M)&(k[None,:]<K),127).to(tl.int32)
            a *= tl.exp2(bits.to(tl.float32)-127.)
        elif A16:
            a = tl.load(X+off, mask, 0).to(tl.float32)
        else:
            a = tl.load(X+off, mask, 0).to(tl.float32)
            groups = tl.reshape(a,(BM*(BK//32),32))
            mx = tl.maximum(tl.max(tl.abs(groups),1),MIN_AMAX)
            raw = tl.div_rn(mx,448.)
            exponent = ((raw.to(tl.uint32,bitcast=True)+0x7fffff)>>23).to(tl.int32)
            scale = tl.exp2(tl.minimum(exponent,254).to(tl.float32)-127.)
            scale = tl.where(mx == 0, 1., scale)
            rounded = _e4m3_round(tl.div_rn(groups,scale[:,None]))
            a = tl.reshape(rounded*scale[:,None],(BM,BK))
        w = tl.load(W.to(tl.pointer_type(tl.uint8))+n[:,None]*SW+k[None,:],(n[:,None]<N)&(k[None,:]<K),0).to(tl.float8e4nv,bitcast=True).to(tl.float32)
        e = tl.load(WS+n[:,None]*SS+k[None,:]//32,(n[:,None]<N)&(k[None,:]<K),127)
        w *= tl.exp2(e.to(tl.float32)-127.)
        acc = tl.dot(a.to(tl.bfloat16),tl.trans(w.to(tl.bfloat16)),acc)
    tl.store(Y+m[:,None]*SY+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


class AdaMXProjection:
    plan = quantizer_plan = encoded = encoded_layout = None
    sm103 = False

    def __init__(self, source, weight, output, *, bias=None, source_activation="identity",
                 encoded=None, mxfp8_min_amax=None, activation_mode="auto", **kwargs):
        if source_activation != "identity" or output.stride(-1) != 1 or source.stride(-1) != 1:
            raise ValueError("Ada MXFP8 requires row-major operands and identity input activation")
        self.output, self.weight, self.bias = output, weight, bias
        self.layout = tuple(output.shape), output.stride(), output.dtype
        self.a16 = activation_mode == "a16"
        self.encoded = encoded
        self.floor = float(mxfp8_min_amax or 0)
        for tensor in (weight.weight.values, weight.weight.scale_rows, bias):
            if tensor is not None:
                record_numeric_tensor(tensor)

    def functional(self, *, session, release_weight=False):
        self.output = self.encoded = None
        if release_weight:
            from ignition.preparation.tuning import register_finalizer
            register_finalizer(session, lambda: setattr(self, "weight", None))
        return self

    def __call__(self, source, output=None, *, encoded_bases=None, weight=None):
        packed = (self.weight if weight is None else weight).weight
        scales = packed.scale_rows.view(torch.uint8)
        shape, stride, dtype = self.layout
        if output is None:
            output = self.output if self.output is not None else torch.empty_strided(shape,stride,device=source.device,dtype=dtype)
        m,n = shape
        k = source.shape[-1]
        if self.encoded is not None and encoded_bases is None:
            encoded_bases = self.encoded.values, self.encoded.scale_rows
        from .ada_mx import _encode, _matvec
        if encoded_bases is None and not self.a16:
            a = torch.empty((m,k), device=source.device, dtype=torch.float8_e4m3fn)
            ax = torch.empty((m,k//32), device=source.device, dtype=torch.uint8)
            _encode[(m,triton.cdiv(k,512))](source,a,ax,m,k,source.stride(0),self.floor,512)
        elif encoded_bases is not None:
            a, ax = encoded_bases[0], encoded_bases[1].view(torch.uint8)
        else:
            a, ax = source, scales
        encoded = encoded_bases is not None or not self.a16
        if m == 1 and encoded:
            _matvec[(triton.cdiv(n,8),m)](
                a,ax,packed.values,scales,output,m,n,k,a.stride(-2),ax.stride(-2),
                packed.values.stride(-2),scales.stride(-2),output.stride(-2),8,512)
        else:
            bm,bn,bk = (16,32,128) if m <= 16 else ((32,64,128) if m <= 32 else (64,64,64))
            _mx_mm[(triton.cdiv(m,bm),triton.cdiv(n,bn))](
                a,packed.values,scales,output,m,n,k,a.stride(-2),packed.values.stride(-2),scales.stride(-2),
                output.stride(-2),encoded,self.a16,ax,ax.stride(-2),self.floor,bm,bn,bk)
        if self.bias is not None:
            output.add_(self.bias)
        return output


@triton.jit
def _decode_e2m1(code):
    m = (code & 7).to(tl.int32)
    v = tl.where(m<4,m*0.5,tl.where(m<6,m-2.,2.*(m-4.)))
    return tl.where((code&8)!=0,-v,v)


@triton.jit
def _round_e2m1(x):
    a = tl.abs(x)
    c = ((a>.25).to(tl.int32)+(a>=.75).to(tl.int32)+(a>1.25).to(tl.int32)+
         (a>=1.75).to(tl.int32)+(a>2.5).to(tl.int32)+(a>=3.5).to(tl.int32)+(a>5.).to(tl.int32))
    return _decode_e2m1(c | tl.where(x<0,8,0))


@triton.jit
def _expert_mm(X,W,S,Global,Alpha,Ids,Y, E:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
               TOP:tl.constexpr,DOWN:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    route = tl.program_id(1)
    expert = tl.load(Ids+route).to(tl.int32)
    n = tl.program_id(0)*BN+tl.arange(0,BN)
    if expert < 0 or expert >= E:
        tl.store(Y+route*N+n,0.)
        return
    enc = tl.load(Global+expert)
    gain = tl.load(Alpha+expert)
    acc = tl.full((BN,BK),0,tl.float32)
    for start in range(K//BK):
        k = start*BK+tl.arange(0,BK)
        if DOWN:
            up = tl.load(X+route*(2*K)+k).to(tl.float32)
            gate = tl.load(X+route*(2*K)+K+k).to(tl.float32)
            x = (gate*tl.sigmoid(gate)*up).to(tl.bfloat16).to(tl.float32)
        else:
            x = tl.load(X+(route//TOP)*K+k).to(tl.float32)
        group = tl.reshape(x,(BK//16,16))
        mx = tl.max(tl.abs(group),1)
        raw = (mx.to(tl.float64)*enc.to(tl.float64)/6.).to(tl.float32)
        bs = _e4m3_round(tl.minimum(raw,448.))
        inv = tl.where(bs==0,0.,libdevice.rcp_rn(tl.div_rn(bs,enc)))
        a = tl.reshape(_round_e2m1(group*inv[:,None])*bs[:,None],(BK,))
        packed = tl.load(W+(expert.to(tl.int64)*N+n[:,None])*(K//2)+k[None,:]//2)
        w = _decode_e2m1(packed >> ((k[None,:]&1)*4))
        g = k//16
        off = ((n[:,None]//128*(K//64)+g[None,:]//4)*512+
               (n[:,None]%32)*16+(n[:,None]//32%4)*4+g[None,:]%4)
        scale = tl.load(S+expert.to(tl.int64)*N*(K//16)+off).to(tl.float32)
        acc += w*scale*a[None,:]
    tl.store(Y+route*N+n,tl.sum(acc,1)*gain)


class AdaRoutedExperts:
    plan = binding = None
    supports_a4_prequant = accepts_prequant_mxfp8 = False

    def __init__(self, source, experts, ids, weights, output, **kwargs):
        impl = experts._impl
        self.w1, self.w2 = impl.w1_fp4, impl.w2_fp4
        self.s1, self.s2 = impl.w1_blockscale, impl.w2_blockscale
        self.g1, self.g2, self.a1, self.a2 = impl.a1_gscale, impl.a2_gscale, impl.w1_alphas, impl.w2_alphas
        if impl.plan.activation != "silu" or impl.plan.w13_layout != "w13":
            raise ValueError("Ada routed experts require Qwen up/gate ordering and SwiGLU")
        self.output = output

    def functional(self, *, session):
        self.output = None
        return self

    def __call__(self, source, ids, weights, **kwargs):
        m,h = source.shape
        e,i = self.w2.shape[0],self.w1.shape[1]//2
        top = ids.shape[-1]
        temp = torch.empty((m*top,2*i),device=source.device,dtype=torch.float32)
        parts = torch.empty((m,top,h),device=source.device,dtype=torch.float32)
        _expert_mm[(2*i//8,m*top)](source,self.w1,self.s1,self.g1,self.a1,ids,temp,e,2*i,h,top,False,8,128)
        _expert_mm[(h//8,m*top)](temp,self.w2,self.s2,self.g2,self.a2,ids,parts,e,h,i,top,True,8,128)
        result = (parts*weights.unsqueeze(-1)).sum(1).to(source.dtype)
        if self.output is None:
            return result
        self.output.copy_(result)
        return self.output

@triton.jit
def _w4a16(X, W, S, G, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
           SX: tl.constexpr, SY: tl.constexpr, RECIPROCAL: tl.constexpr,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + tl.arange(0, BK)
        a = tl.load(X + m[:, None]*SX + k[None, :], (m[:, None]<M)&(k[None,:]<K), 0)
        mask = (n[:, None]<N)&(k[None, :]<K)
        p = tl.load(W + n[:,None]*(K//2) + k[None,:]//2, mask, 0)
        v = _decode_e2m1(p >> ((k[None,:]&1)*4))
        g = k//16
        off = ((n[:,None]//128*triton.cdiv(K,64)+g[None,:]//4)*512+
               (n[:,None]%32)*16+(n[:,None]//32%4)*4+g[None,:]%4)
        scale = tl.load(S.to(tl.pointer_type(tl.uint8))+off,mask,0).to(tl.float8e4nv,bitcast=True)
        acc = tl.dot(a, tl.trans((v*scale.to(tl.float32)).to(tl.bfloat16)), acc)
    gain = tl.load(G)
    result = acc / gain if RECIPROCAL else acc * gain
    tl.store(Y + m[:,None]*SY + n[None,:],result,(m[:,None]<M)&(n[None,:]<N))


class AdaW4A16Projection:
    plan = None

    def __init__(self, source, weight, output, *, bias=None, **kwargs):
        from .linear import _resolve_projection_output
        self.resolve_output = _resolve_projection_output
        self.weight, self.bias, self.output = weight, bias, output
        self.layout = tuple(output.shape), output.stride(), output.dtype
        for tensor in (weight.values, weight.scale_mma, weight.global_scale, bias):
            if tensor is not None:
                record_numeric_tensor(tensor)

    def functional(self, *, session, release_weight=False):
        if release_weight:
            from ignition.preparation.tuning import register_finalizer
            register_finalizer(session, lambda: setattr(self, "weight", None))
        self.output = None
        return self

    def __call__(self, source, output=None, *, weight=None):
        w = self.weight if weight is None else weight
        output = self.resolve_output(self.output, self.layout, output, source.device)
        m, k = source.shape
        n = w.out_features
        _w4a16[(triton.cdiv(m,16),triton.cdiv(n,32))](
            source, w.values, w.scale_mma, w.global_scale, output, m, n, k,
            source.stride(0), output.stride(0), w.global_scale_kind == "reciprocal",16,32,64)
        if self.bias is not None:
            output.add_(self.bias)
        return output
