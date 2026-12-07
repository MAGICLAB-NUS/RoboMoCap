"""Side-specific visual foot memory, dense sole motion and independent contact anchors."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from fmf.reconstruction.models.contact import TOK_DIM, mlp
from fmf.reconstruction.models.mamba2 import BidirectionalMamba2Block, valid_span_groups
from fmf.reconstruction.models.anchors import AnchorModel, optimizer_groups


def segment_ids(pad):
    """IDs of connected tracked spans; invalid tokens have ID -1."""
    good = ~pad
    previous = F.pad(good[:, :-1], (1, 0), value=False)
    ids = (good & ~previous).long().cumsum(1)
    return ids.masked_fill(pad, -1)


class FMFModel(AnchorModel):
    def __init__(self, *, memory, **settings):
        if settings.get('event_decoder_layers', 0):
            raise ValueError('Foot memory replaces event attention; event_decoder_layers must be zero')
        super().__init__(**settings)
        self.memory_settings = dict(memory)
        d = settings.get('d', 256)
        self.foot_query = nn.Linear(d + 32, TOK_DIM)
        self.visual_geometry = mlp(6, 64, TOK_DIM)
        self.visual_view = nn.Embedding(2, TOK_DIM)
        self.visual_attention = nn.MultiheadAttention(TOK_DIM, memory['heads'], batch_first=True)
        self.memory_input = mlp(d + TOK_DIM + 32, TOK_DIM, last_act=True)
        self.memory_blocks = nn.ModuleList([
            BidirectionalMamba2Block(TOK_DIM, 2 * TOK_DIM, settings.get('dropout', .1),
                d_state=settings.get('mamba_state', 64), headdim=settings.get('mamba_headdim', 64),
                expand=settings.get('mamba_expand', 2), d_conv=settings.get('mamba_conv', 4),
                chunk_size=settings.get('mamba_chunk', 32), backend=settings.get('mamba_backend', 'triton'))
            for _ in range(memory['layers'])])
        self.marker_head = mlp(TOK_DIM, TOK_DIM, 12)
        self.read_query = nn.Linear(TOK_DIM, TOK_DIM)
        self.read_key = nn.Linear(TOK_DIM, TOK_DIM)
        self.read_geometry = mlp(4, 32, 1)
        self.readout = mlp(2 * TOK_DIM, TOK_DIM, TOK_DIM)
        self._foot_memory = None
        self._memory_batch = None

    def encode(self, imu, geom, flags, app=None, pad50=None):
        """Also isolate IMU convolutions/GroupNorm across disconnected tracking spans."""
        spans = valid_span_groups(pad50)
        if spans is None:
            return super().encode(imu, geom, flags, app, pad50)
        batch, length = geom.shape[:2]
        h = geom.new_zeros(batch, length, self.norm.normalized_shape[0])
        e = geom.new_zeros(batch, 2 * length, 128)
        # Retain a differentiable path even for windows with no tracked samples.
        zero = self.norm.weight.sum() * 0
        h, e = h + zero, e + zero
        for lo, hi, ids in spans:
            hh, ee = super().encode(imu[ids, 4 * lo:4 * hi], geom[ids, lo:hi], flags[ids, lo:hi],
                                     None if app is None else app[ids, lo:hi], None)
            h[ids, lo:hi], e[ids, 2 * lo:2 * hi] = hh.to(h.dtype), ee.to(e.dtype)
        return h, e

    def visual_evidence(self, h, batch, tok):
        """Two foot queries per image time attend to calibrated patches in both eyes."""
        B, T, _ = h.shape
        if tok is None:
            return h.new_zeros(B, T, 2, TOK_DIM)
        frames = tok.shape[1]
        fi50 = torch.round(torch.arange(frames, device=h.device) * (50 / 15)).long().clamp(max=T - 1)
        side = self.side.weight[None, None].expand(B, frames, -1, -1)
        q = self.foot_query(torch.cat([h[:, fi50, None].expand(-1, -1, 2, -1), side], -1))
        values = []
        for start in range(0, frames, self.memory_settings['visual_chunk']):
            stop = min(start + self.memory_settings['visual_chunk'], frames)
            count = stop - start
            R = batch['R_wc'][:, start:stop].float()
            rays = torch.einsum('bfvij,bvpj->bfvpi', R, batch['rays_c'].float())
            indices = fi50[start:stop]
            yaw = batch['head_yaw50'][:, indices].float()
            c, s = yaw.cos()[:, :, None, None], yaw.sin()[:, :, None, None]
            rays = torch.stack([c * rays[..., 0] + s * rays[..., 1],
                                -s * rays[..., 0] + c * rays[..., 1], rays[..., 2]], -1)
            offset = batch['c_w'][:, start:stop].float() - batch['head_pos50'][:, indices, None].float()
            c, s = c[..., 0], s[..., 0]
            centres = torch.stack([c * offset[..., 0] + s * offset[..., 1],
                                   -s * offset[..., 0] + c * offset[..., 1], offset[..., 2]], -1)
            geometry = torch.cat([rays, centres[..., None, :].expand_as(rays)], -1)
            keys = tok[:, start:stop] + self.visual_geometry(geometry) + self.visual_view.weight[None, None, :, None]
            mask = (batch['patch_mask'][:, None] & batch['img_valid'][:, start:stop, :, None]
                    & batch['cam_valid'][:, start:stop, None, None]
                    & ~batch['pad50'][:, indices, None, None])
            mask = mask.reshape(B * count, -1)
            has = mask.any(-1)
            safe = mask.clone()
            safe[:, 0] |= ~has
            keys = keys.reshape(B * count, -1, TOK_DIM)
            attended = self.visual_attention(q[:, start:stop].reshape(B * count, 2, TOK_DIM),
                                             keys, keys, key_padding_mask=~safe, need_weights=False)[0]
            values.append((attended * has[:, None, None]).reshape(B, count, 2, TOK_DIM))
        at_frames = torch.cat(values, 1)
        idx = batch['app_idx50']
        evidence = at_frames.gather(1, idx[..., None, None].expand(-1, -1, 2, TOK_DIM))
        # Nearest-frame sampling must not carry visual evidence across tracking gaps.
        seg = segment_ids(batch['pad50'])
        source_segment = seg[:, fi50].gather(1, idx)
        return evidence.masked_fill((batch['pad50'] | (source_segment != seg))[..., None, None], 0)

    def make_memory(self, h, batch, tok=None):
        B, T, _ = h.shape
        evidence = self.visual_evidence(h, batch, tok)
        side = self.side.weight[None, None].expand(B, T, -1, -1)
        x = self.memory_input(torch.cat([h[:, :, None].expand(-1, -1, 2, -1), evidence, side], -1))
        x = x.permute(0, 2, 1, 3).reshape(B * 2, T, TOK_DIM)
        pad = batch['pad50'][:, None].expand(-1, 2, -1).reshape(B * 2, T)
        spans = valid_span_groups(pad)
        x = x.masked_fill(pad[..., None], 0)
        for block in self.memory_blocks:
            x = block(x, pad, spans=spans)
        return x.reshape(B, 2, T, TOK_DIM).permute(0, 2, 1, 3)

    def read_memory(self, initial, memory, batch):
        B, T = memory.shape[:2]
        E = initial.shape[1]
        bi = torch.arange(B, device=memory.device)[:, None, None]
        ti = torch.arange(T, device=memory.device)[None, None]
        side = batch['iv_side'].clamp(0, 1)[..., None]
        values = memory[bi, ti, side]
        mid = ((batch['iv_a'] + batch['iv_b']) // 4).clamp(0, T - 1)
        seg = segment_ids(batch['pad50'])
        allowed = (~batch['pad50'][:, None] & batch['iv_mask'][..., None]
                   & (seg[:, None] == seg.gather(1, mid)[..., None]))
        dt = (torch.arange(T, device=memory.device)[None, None] - mid[..., None]) / 50
        dyaw = batch['head_yaw50'][:, None] - batch['iv_ayaw'][..., None]
        inside = ((ti * 2 >= batch['iv_a'][..., None]) & (ti * 2 < batch['iv_b'][..., None])).float()
        metadata = torch.stack([dt.expand(B, E, T) / max(T / 50, 1), dyaw.sin(), dyaw.cos(), inside], -1)
        score = (self.read_query(initial)[:, :, None] * self.read_key(values)).sum(-1) / math.sqrt(TOK_DIM)
        score = score + self.read_geometry(metadata).squeeze(-1)
        weight = score.float().masked_fill(~allowed, -1e4).softmax(-1) * allowed
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-9)
        context = (weight[..., None] * values.float()).sum(-2)
        update = self.readout(torch.cat([initial.float(), context], -1))
        return initial + update * batch['iv_mask'][..., None]

    def interval_embed(self, *args, **kwargs):
        z, weak = super().interval_embed(*args, **kwargs)
        if self._foot_memory is not None:
            z = self.read_memory(z, self._foot_memory, self._memory_batch)
            self._interval_z = z
        return z, weak

    def footprints(self, h50, stable_p, batch, tok=None, return_gate_pair=False, memory=None):
        self._foot_memory = self.make_memory(h50, batch, tok) if memory is None else memory
        self._memory_batch = batch
        try:
            return super().footprints(h50, stable_p, batch, tok, return_gate_pair)
        finally:
            self._foot_memory = self._memory_batch = None

    def forward(self, batch, feats=None):
        # Explicitly enumerate inference inputs; marker targets cannot condition memory.
        tok = app = None
        if feats is not None:
            B, frames, views, patches, _ = feats.shape
            projected, appearance = self.visual_tokens(feats.flatten(0, 1),
                batch['patch_mask'].repeat_interleave(frames, 0))
            tok = projected.reshape(B, frames, views, patches, TOK_DIM)
            app, _ = self.app_to_50hz(appearance.reshape(B, frames, -1), batch['img_valid'], batch['app_idx50'])
        h, e = self.encode(batch['imu'], batch['geom'], batch['flags'], app, batch['pad50'])
        dense = self.dense_logits(h, e)
        memory = self.make_memory(h, batch, tok)
        out = dict(dense=dense, markers=self.marker_head(memory).reshape(*memory.shape[:3], 4, 3))
        if 'iv_side' not in batch:
            return out
        motion, fp, gate, yaw_gate = self.footprints(h, torch.sigmoid(dense[..., 1].float()).detach(),
            batch, tok, return_gate_pair=True, memory=memory)
        out.update(fp_motion=motion, fp=fp, gate=gate, gate_yaw=yaw_gate, residual=True)
        z = self._interval_z
        previous = batch['iv_prev'].clamp(0, z.shape[1] - 1)
        bi = torch.arange(len(z), device=z.device)[:, None]
        times = (batch['iv_a'].float() + batch['iv_b'].float()) / 200
        out['edge'] = self.relative_head(z[bi, previous], z, batch['iv_axy'][bi, previous], batch['iv_axy'],
            batch['iv_ayaw'][bi, previous], batch['iv_ayaw'], times[bi, previous], times)
        return out


def build_model(mode, settings, memory):
    if mode != 'app_res':
        raise ValueError('Foot memory requires app_res inputs')
    return FMFModel(appearance=True, residual=True, memory=memory,
                            **{k: v for k, v in settings.items() if k != 'mode'})
