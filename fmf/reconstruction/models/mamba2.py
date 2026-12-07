"""Mamba-2 (SSD) mixer with a portable reference and official Triton scan backend.

Equations/layout follow state-spaces/mamba Mamba2Simple (Gu & Dao, 2024).
This is a selective SSM: input-dependent B, C, dt; scalar A per head;
causal depthwise convolution; gated RMS normalization. Not a generic RNN.
"""
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from fmf.reconstruction.common import ROOT


def torch_ssd(x, dt, A, B, C, D, chunk_size=32):
    """Exact chunked SSD; FP32 recurrence, bounded intra-chunk quadratic work.

    B/C have one group shared across heads. No division by tiny prefix products.
    """
    x, dt, B, C = x.float(), dt.float(), B.float(), C.float()
    batch, length, heads, width = x.shape
    state = x.new_zeros(batch, heads, width, B.shape[-1])
    out = []
    for start in range(0, length, chunk_size):
        xx, tt = x[:, start:start+chunk_size], dt[:, start:start+chunk_size]
        bb, cc = B[:, start:start+chunk_size], C[:, start:start+chunk_size]
        log_a = (tt * A.float()).transpose(1, 2)  # B,H,L
        size = xx.shape[1]
        lower = torch.ones(size, size, device=x.device, dtype=torch.bool).tril(-1)
        # sum_{k=j+1..i} log_a[k], evaluated without subtracting prefix sums.
        segments = log_a[..., :, None].expand(-1, -1, -1, size).masked_fill(~lower, 0).cumsum(-2)
        segments = segments.masked_fill(~torch.ones_like(lower).tril(), -torch.inf)
        decay = segments.exp()
        drive = xx * tt[..., None]
        y = torch.einsum('bln,bsn,bhls,bshp->blhp', cc, bb, decay, drive)
        prefix = log_a.cumsum(-1).exp()
        y = y + torch.einsum('bln,bhpn,bhl->blhp', cc, state, prefix)
        # State at the end of this chunk.
        tail = (log_a.flip(-1).cumsum(-1).flip(-1) - log_a).exp()
        state = state * prefix[..., -1, None, None] + torch.einsum('bln,bhl,blhp->bhpn', bb, tail, drive)
        out.append(y + xx * D.float()[None, None, :, None])
    return torch.cat(out, 1) if out else x


def official_scan():
    os.environ.setdefault('TRITON_CACHE_DIR', str(ROOT / '.triton_cache'))
    vendor = Path(__file__).with_name('_vendor')
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    except ImportError as exc:
        raise RuntimeError('Mamba-2 Triton backend unavailable. Run: python -m fmf.reconstruction.models.setup_mamba') from exc
    return mamba_chunk_scan_combined


class GatedRMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x, z):
        # Match Mamba2Simple norm_before_gate=False: gate first, then RMS norm.
        value = x.float() * F.silu(z.float())
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-5) * self.weight).to(x.dtype)


class Mamba2Mixer(nn.Module):
    def __init__(self, d_model, d_state=64, headdim=64, expand=2, d_conv=4,
                 chunk_size=32, backend='triton'):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.d_inner, self.headdim = d_model * expand, headdim
        if self.d_inner % headdim:
            raise ValueError('Mamba inner width must be divisible by headdim')
        self.nheads, self.chunk_size, self.backend = self.d_inner // headdim, chunk_size, backend
        if backend not in ('triton', 'torch'):
            raise ValueError('backend must be triton or torch')
        self.in_proj = nn.Linear(d_model, 2*self.d_inner + 2*d_state + self.nheads, bias=False)
        conv_dim = self.d_inner + 2*d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv-1)
        dt = torch.exp(torch.rand(self.nheads) * math.log(.1/.001) + math.log(.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        for p in (self.dt_bias, self.A_log, self.D):
            p._no_weight_decay = True
        self.norm = GatedRMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        projected = self.in_proj(u)
        z, xbc, dt = projected.split([self.d_inner, self.d_inner+2*self.d_state, self.nheads], -1)
        dt = F.softplus(dt.float() + self.dt_bias.float())
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2)).transpose(1, 2)[:, :u.shape[1]])
        x, B, C = xbc.split([self.d_inner, self.d_state, self.d_state], -1)
        x = x.reshape(*x.shape[:2], self.nheads, self.headdim)
        A = -self.A_log.float().exp()
        if self.backend == 'triton':
            if not u.is_cuda:
                raise RuntimeError('Triton Mamba-2 requires CUDA; use backend: torch for CPU tests')
            y = official_scan()(x, dt, A, B[:, :, None], C[:, :, None], self.chunk_size, D=self.D)
        else:
            y = torch_ssd(x, dt, A, B, C, self.D, self.chunk_size).to(x.dtype)
        y = self.norm(y.flatten(2), z)
        return self.out_proj(y)


_UNPLANNED=object()


def valid_span_groups(pad):
    """One host transfer per encoder call, reused by every temporal block."""
    if pad is None:
        return None
    host=(~pad).detach().cpu().numpy()
    if host.all():
        return None
    groups={}
    for bi,valid in enumerate(host.tolist()):
        start=None
        for t,ok in enumerate(valid+[False]):
            if ok and start is None:
                start=t
            if not ok and start is not None:
                groups.setdefault((start,t),[]).append(bi)
                start=None
    return [(lo,hi,torch.tensor(ids,device=pad.device)) for (lo,hi),ids in groups.items()]


class BidirectionalMamba2Block(nn.Module):
    def __init__(self, d, ff, dropout, **settings):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.forward_ssm = Mamba2Mixer(d, **settings)
        self.backward_ssm = Mamba2Mixer(d, **settings)
        self.fuse = nn.Linear(2*d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def scan(self, x):
        return self.fuse(torch.cat([self.forward_ssm(x), self.backward_ssm(x.flip(1)).flip(1)], -1))

    def forward(self,x,pad=None,spans=_UNPLANNED):
        value=self.n1(x)
        if spans is _UNPLANNED:
            spans=valid_span_groups(pad)
        if spans is None:
            update=self.scan(value)
        else:
            update=torch.zeros_like(x)
            for lo,hi,ids in spans:
                update[ids,lo:hi]=self.scan(value[ids,lo:hi]).to(update.dtype)
        x = x + self.drop(update)
        x = x + self.drop(self.ff(self.n2(x)))
        return x if pad is None else x.masked_fill(pad[..., None], 0)
