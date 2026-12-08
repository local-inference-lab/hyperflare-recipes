"""Noncausal BF16 attention over the active rows of one padded image on SM89."""
import torch
import triton
import triton.language as tl

from ignition.preparation.triton import prepare_triton


@triton.jit(do_not_specialize=["qs","qh","ks","kh","vs","vh"])
def _attend(Q,K,V,Cu,Out,qs,qh,ks,kh,vs,vh,ROWS:tl.constexpr,HEADS:tl.constexpr,
            D:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    head=tl.program_id(1)
    start=tl.load(Cu)
    end=tl.load(Cu+1)
    row=tl.program_id(0)*BM+tl.arange(0,BM)
    d=tl.arange(0,triton.next_power_of_2(D))
    live=(row>=start)&(row<end)
    acc=tl.full((BM,triton.next_power_of_2(D)),0,tl.float32)
    if (tl.program_id(0)*BM<end)&((tl.program_id(0)+1)*BM>start):
        q=tl.load(Q+row[:,None]*qs+head*qh+d[None,:],live[:,None] & (d[None,:] < D),0.)
        m=tl.full((BM,),-float("inf"),tl.float32)
        l=tl.full((BM,),0.,tl.float32)
        for block in range(start,end,BN):
            pos=block+tl.arange(0,BN)
            key=tl.load(K+pos[:,None]*ks+head*kh+d[None,:],(pos[:,None]<end) & (d[None,:]<D),0.)
            value=tl.load(V+pos[:,None]*vs+head*vh+d[None,:],(pos[:,None]<end) & (d[None,:]<D),0.)
            score=tl.dot(q,tl.trans(key))*(D**-0.5)
            score=tl.where(pos[None,:]<end,score,-float("inf"))
            new=tl.maximum(m,tl.max(score,1))
            w=tl.exp(score-new[:,None])
            prev=tl.exp(m-new)
            l=l*prev+tl.sum(w,1)
            acc=tl.dot(w.to(tl.bfloat16),value,acc*prev[:,None])
            m=new
        acc=tl.where(live[:,None],acc/l[:,None],0.)
    tl.store(Out+(row[:,None]*HEADS+head)*D+d[None,:],acc,(row[:,None]<ROWS) & (d[None,:]<D))


class PreparedImageAttention:
    scratch = None

    def __init__(self,q,k,v,cu,out,*,session,workspace,name):
        if (q.ndim!=3 or q.shape!=k.shape or q.shape!=v.shape or q.shape!=out.shape
                or any(x.dtype!=torch.bfloat16 or x.stride(-1)!=1 for x in (q,k,v,out))
                or q.shape[-1] not in (64,72) or cu.shape!=(2,) or cu.dtype!=torch.int32 or not out.is_contiguous()):
            raise ValueError("SM89 image attention requires one BF16 sequence of 64- or 72-element heads")
        self.shape=tuple(q.shape)
        self.grid=(triton.cdiv(q.shape[0],32),q.shape[1],1)
        self.const=(*self.shape,32,32)
        self.bound=(q,k,v,cu,out)
        self.compiled=prepare_triton(_attend,self.args(q,k,v,cu,out),self.grid,num_warps=4).compiled

    def args(self,q,k,v,cu,out):
        return (q,k,v,cu,out,*q.stride()[:2],*k.stride()[:2],*v.stride()[:2],*self.const)

    def functional(self,*,session):
        self.bound=None
        return self

    def __call__(self,q,k,v,cu):
        if self.bound is None:
            out=torch.empty(self.shape,device=q.device,dtype=q.dtype)
        else:
            q,k,v,cu,out=self.bound
        from ignition.preparation.triton import launch_triton
        launch_triton(_attend,self.compiled,self.args(q,k,v,cu,out),self.grid,num_warps=4)
        return out
