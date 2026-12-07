"""v0 contact model.

IMU conv encoder + geometry MLP + pooled appearance -> temporal transformer -> 100 Hz support/boundary heads;
interval footprint regressor; optional gated visual residual (cross-attention over patch tokens with calibrated rays).
The DINOv3 backbone is frozen, runs every forward pass and is not part of the checkpoint.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fmf.reconstruction.common import CHECKPOINTS

GEOM_DIM, FLAG_DIM, APP_DIM, TOK_DIM = 20, 8, 256, 128
DENSE_OUT = ("support", "stable", "touchdown", "liftoff")
BACKBONE = CHECKPOINTS / "dinov3_vitb16"
MAX_DXY, MAX_DYAW = 0.25, math.pi


class Backbone(nn.Module):
    """Frozen DINOv3 ViT-B/16; returns patch tokens (N, P, 768) without CLS/register tokens."""

    def __init__(self, path=BACKBONE):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(str(path), dtype=torch.bfloat16).eval()
        self.skip = 1 + self.m.config.num_register_tokens
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x, chunk=512):
        return torch.cat([self.m(pixel_values=x[i:i + chunk]).last_hidden_state[:, self.skip:]
                          for i in range(0, len(x), chunk)])


class ResBlock(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        p = d * (k - 1) // 2
        self.net = nn.Sequential(nn.Conv1d(c, c, k, padding=p, dilation=d), nn.GroupNorm(8, c), nn.GELU(),
                                 nn.Conv1d(c, c, k, padding=p, dilation=d), nn.GroupNorm(8, c))

    def forward(self, x):
        return F.gelu(x + self.net(x))


class IMUEncoder(nn.Module):
    """200 Hz -> 100 Hz, 128 channels; centered (offline) convolutions."""

    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, 64, 7, padding=3), nn.GroupNorm(8, 64), nn.GELU(),
            ResBlock(64, 5, 1), ResBlock(64, 5, 2),
            nn.Conv1d(64, 128, 5, stride=2, padding=2), nn.GroupNorm(8, 128), nn.GELU())

    def forward(self, x):  # B, T200, C
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def rope(x, pos):
    d = x.shape[-1] // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(d, device=x.device, dtype=torch.float32) / d)
    ang = pos[:, None].float() * freq[None]
    c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class Block(nn.Module):
    def __init__(self, d, h, ff, p):
        super().__init__()
        self.h, self.p = h, p
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, pad):  # pad: B, T True = ignore
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        pos = torch.arange(T, device=x.device)
        q, k = rope(q, pos), rope(k, pos)
        mask = None if pad is None else (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.n2(x)))


def mlp(*dims, p=0.0, last_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers += [nn.LayerNorm(dims[i + 1]), nn.GELU(), nn.Dropout(p)]
    return nn.Sequential(*layers)


class VisualResidual(nn.Module):
    """Interval query attends to patch tokens of both views at up to K timestamps; outputs bounded corrections
    and a fusion gate (a learned weight, not a visibility probability)."""

    def __init__(self, d=TOK_DIM, heads=4, ff=256, condition_on_prediction=False, gate_mode="learned", xy_scale=0.05, separate_gates=False):
        super().__init__()
        if gate_mode not in ("learned", "fixed"):
            raise ValueError("gate_mode must be learned or fixed")
        if not math.isfinite(xy_scale) or xy_scale <= 0:
            raise ValueError("xy_scale must be finite and positive")
        self.condition_on_prediction, self.gate_mode, self.xy_scale = condition_on_prediction, gate_mode, xy_scale
        self.separate_gates = separate_gates
        self.h = heads
        self.geo = mlp(3 + 3 + 1, 64, d)          # ray in A_i, camera centre in A_i, relative time
        self.view = nn.Embedding(2, d)
        self.q_in = nn.Linear(d + 32 + (4 if condition_on_prediction else 0), d)
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.out = mlp(d, 64, (5 if separate_gates else 4) if gate_mode == "learned" else 3)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, side_emb, tok, key_mask, ray_a, cam_a, dt, initial_fp=None):
        """z (M, d); tok (M, K, V, P, d); key_mask (M, K, V, P); ray_a (M, K, V, P, 3); cam_a (M, K, V, 3); dt (M, K)."""
        M, K, V, P, d = tok.shape
        g = torch.cat([ray_a, cam_a[:, :, :, None].expand(-1, -1, -1, P, -1),
                       dt[:, :, None, None, None].expand(-1, -1, V, P, 1)], -1)
        kv = tok + self.geo(g.to(tok.dtype)) + self.view.weight[None, None, :, None]
        kv = self.nk(kv.reshape(M, K * V * P, d))
        query = [z, side_emb]
        if self.condition_on_prediction:
            if initial_fp is None:
                raise ValueError("prediction-conditioned correction requires initial_fp")
            fp = initial_fp.float()
            query += [fp[:, :2] / self.xy_scale, F.normalize(fp[:, 2:4], dim=-1)]
        q = self.q_in(torch.cat(query, -1))
        qq = self.q(self.nq(q)).view(M, 1, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(kv).view(M, -1, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        m = key_mask.reshape(M, -1)
        has = m.any(1, keepdim=True)
        m = m.clone()
        m[:, 0] |= ~has[:, 0]  # rows without valid keys attend to one dummy key; their gate is zeroed below
        a = F.scaled_dot_product_attention(qq, k, v, attn_mask=m[:, None, None])
        x = q + self.o(a.transpose(1, 2).reshape(M, d))
        x = x + self.ff(x)
        r = self.out(x)
        has = has.float()
        dxy = MAX_DXY * torch.tanh(r[:, :2])
        dyaw = MAX_DYAW * torch.tanh(r[:, 2:3])
        gate = torch.sigmoid(r[:, 3:5] if self.separate_gates else r[:, 3:4]) * has if self.gate_mode == "learned" else has
        return dxy, dyaw, gate


class EventYawDecoder(nn.Module):
    """Offline attention between support events; no reference footprint/adjacency inputs.

    Timing and relative event frames make attention independent of array ordering
    and the global world heading. Only a yaw residual is applied to the base output.
    """

    def __init__(self, layers, dropout):
        super().__init__()
        self.context = mlp(TOK_DIM + 4 + 6, TOK_DIM, TOK_DIM)
        block = nn.TransformerEncoderLayer(TOK_DIM, 4, 2 * TOK_DIM, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Linear(TOK_DIM, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, initial, batch):
        mask = batch["iv_mask"]
        if z.shape[1] == 0:
            return initial
        a, b = batch["iv_a"].float(), batch["iv_b"].float()
        centre = (a + b) / 200.
        # Use the earliest valid event as a common local frame; never assume index order.
        first = centre.masked_fill(~mask, float("inf")).argmin(1)
        bi = torch.arange(len(z), device=z.device)
        yaw0 = batch["iv_ayaw"][bi, first].float()
        offset = batch["iv_axy"].float()[..., :2] - batch["iv_axy"][bi, first, :2].float()[:, None]
        c, s = yaw0.cos()[:, None], yaw0.sin()[:, None]
        relxy = torch.stack([c * offset[..., 0] + s * offset[..., 1],
                             -s * offset[..., 0] + c * offset[..., 1]], -1)
        dyaw = batch["iv_ayaw"].float() - yaw0[:, None]
        meta = torch.cat([centre[..., None] - centre[bi, first, None, None],
                          ((b - a) / 100.)[..., None], relxy,
                          dyaw.sin()[..., None], dyaw.cos()[..., None]], -1)
        fp = torch.cat([initial[..., :2] / .05, F.normalize(initial[..., 2:4], dim=-1)], -1)
        x = self.context(torch.cat([z.float(), fp.float(), meta], -1))
        x = x.masked_fill(~mask[..., None], 0)
        safe_mask = mask.clone()
        safe_mask[:, 0] |= ~mask.any(1)  # Empty rows still attend to one finite dummy token.
        h = self.encoder(x, src_key_padding_mask=~safe_mask)
        delta = math.pi * torch.tanh(self.out(h).squeeze(-1)) * mask
        angle = torch.atan2(initial[..., 3].float(), initial[..., 2].float()) + delta
        prediction = torch.cat([initial[..., :2], torch.stack([angle.cos(), angle.sin()], -1)], -1)
        return torch.where(mask[..., None], prediction.to(initial.dtype), initial)


class ContactModel(nn.Module):
    def __init__(self, imu_ch=14, d=256, layers=4, heads=8, ff=1024, dropout=0.1, appearance=False, residual=False,
                 residual_condition_on_prediction=False, residual_gate="learned", residual_xy_scale=0.05,
                 separate_correction_gates=False, event_decoder_layers=0):
        super().__init__()
        self.appearance, self.residual = appearance, residual
        self.base_frozen = False
        self.imu = IMUEncoder(imu_ch)
        self.geom = nn.Sequential(nn.Linear(GEOM_DIM, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 64),
                                  nn.LayerNorm(64), nn.GELU())
        self.fuse = nn.Sequential(nn.Linear(APP_DIM + 128 + 64 + FLAG_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.blocks = nn.ModuleList([Block(d, heads, ff, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.side = nn.Embedding(2, 32)
        self.dense = mlp(d + 128 + 32, 256, 128, len(DENSE_OUT))
        self.fp_body = mlp(d + 32, 256, TOK_DIM, last_act=True)
        self.fp_out = nn.Linear(TOK_DIM, 4)
        self.event_decoder = EventYawDecoder(event_decoder_layers, dropout) if event_decoder_layers else None
        if appearance or residual:
            self.vproj = nn.Sequential(nn.Linear(768, TOK_DIM), nn.LayerNorm(TOK_DIM))
        if residual:
            self.vres = VisualResidual(condition_on_prediction=residual_condition_on_prediction,
                                       gate_mode=residual_gate, xy_scale=residual_xy_scale, separate_gates=separate_correction_gates)

    def set_base_frozen(self, frozen=True):
        """Stage A trains only vres, including keeping shared vproj and base dropout frozen."""
        if frozen and not self.residual:
            raise ValueError("freezing the base requires a visual residual model")
        self.base_frozen = frozen
        for p in self.parameters():
            p.requires_grad_(not frozen)
        if frozen:
            for p in self.vres.parameters():
                p.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.base_frozen:
            for name, child in self.named_children():
                if name != "vres":
                    child.eval()
        return self

    # visual tokens ---------------------------------------------------------------------------------------------
    def visual_tokens(self, feats, patch_mask):
        """feats (N, V, P, 768) backbone tokens; patch_mask (N, V, P) -> tokens (N, V, P, d), appearance (N, V*d)."""
        tok = self.vproj(feats.float())
        if self.base_frozen:
            tok = tok.detach()
        m = patch_mask.float()[..., None]
        app = (tok * m).sum(2) / m.sum(2).clamp(min=1)
        return tok, app.flatten(1)

    @staticmethod
    def app_to_50hz(app, img_valid, idx50):
        """app (B, F, 256), img_valid (B, F, V), idx50 (B, 200) -> (B, 200, 256) and per-view validity (B, 200, V)."""
        g = torch.gather(app, 1, idx50[..., None].expand(-1, -1, app.shape[-1]))
        v = torch.gather(img_valid.float(), 1, idx50[..., None].expand(-1, -1, img_valid.shape[-1]))
        half = g.shape[-1] // v.shape[-1]
        g = g * v.repeat_interleave(half, -1)
        return g, v

    # motion path -----------------------------------------------------------------------------------------------
    def encode(self, imu, geom, flags, app=None, pad50=None):
        e100 = self.imu(imu)
        e50 = F.avg_pool1d(e100.transpose(1, 2), 2).transpose(1, 2)
        if pad50 is not None:  # windows entirely outside a session: attend freely (their labels are masked)
            pad50 = pad50 & ~pad50.all(1, keepdim=True)
        if app is None:
            app = e50.new_zeros(*e50.shape[:2], APP_DIM)
        x = self.fuse(torch.cat([app.to(e50.dtype), e50, self.geom(geom), flags], -1))
        for b in self.blocks:
            x = b(x, pad50)
        return self.norm(x), e100

    def dense_logits(self, h50, e100):
        h100 = h50.repeat_interleave(2, 1)[:, :e100.shape[1]]
        z = torch.cat([h100, e100], -1)
        B, T, _ = z.shape
        s = self.side.weight[None, None].expand(B, T, 2, 32)
        return self.dense(torch.cat([z[:, :, None].expand(B, T, 2, z.shape[-1]), s], -1))

    def interval_embed(self, h50, stable_p, side, a, b, mask):
        """Pool 50 Hz states over [a, b) (100 Hz frames) weighted by stable-plant probability -> (B, E, d), weak flag."""
        T50 = h50.shape[1]
        t = torch.arange(T50, device=h50.device)[None, None]
        a50, b50 = (a // 2)[..., None], ((b + 1) // 2).clamp(max=T50)[..., None]
        m = ((t >= a50) & (t < b50) & mask[..., None]).float()
        sp = F.avg_pool1d(stable_p.permute(0, 2, 1), 2).permute(0, 2, 1)
        w = torch.gather(sp.permute(0, 2, 1), 1, side.clamp(min=0)[..., None].expand(-1, -1, T50)) * m
        weak = w.sum(-1) < 1.0
        w = torch.where(weak[..., None], m, w)
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
        pooled = torch.einsum("bet,btd->bed", w, h50.float())
        return self.fp_body(torch.cat([pooled, self.side(side.clamp(min=0))], -1)), weak

    def footprints(self, h50, stable_p, batch, tok=None, return_gate_pair=False):
        """Return motion/final footprints and XY gate; optionally append the yaw gate."""
        side, mask = batch["iv_side"], batch["iv_mask"]
        z, _ = self.interval_embed(h50, stable_p, side, batch["iv_a"], batch["iv_b"], mask)
        fp_m = self.fp_out(z)
        if self.event_decoder is not None:
            fp_m = self.event_decoder(z, fp_m, batch)
        gate = fp_m.new_zeros(fp_m.shape[:2])
        gate_yaw = gate.clone()
        def result(motion, final, xy, yaw):
            return (motion, final, xy, yaw) if return_gate_pair else (motion, final, xy)
        if not self.residual or tok is None:
            return result(fp_m, fp_m, gate, gate_yaw)
        bi, ei = mask.nonzero(as_tuple=True)
        if len(bi) == 0:
            return result(fp_m, fp_m, gate, gate_yaw)
        fr, fm = batch["iv_frames"][bi, ei], batch["iv_frames_valid"][bi, ei]          # (M, K)
        Kf = fr.shape[1]
        t_sel = tok[bi[:, None], fr]                                                  # (M, K, V, P, d)
        img_ok = batch["img_valid"][bi[:, None], fr] & batch["cam_valid"][bi[:, None], fr][..., None]  # (M, K, V)
        pm = batch["patch_mask"][bi][:, None].expand(-1, Kf, -1, -1)                  # (M, K, V, P)
        key_mask = pm & (img_ok & fm[..., None])[..., None]
        # rays and camera centres in the event frame A_i
        R = batch["R_wc"][bi[:, None], fr]                                            # (M, K, V, 3, 3)
        c = batch["c_w"][bi[:, None], fr]                                             # (M, K, V, 3)
        rays_w = torch.einsum("mkvij,mvpj->mkvpi", R, batch["rays_c"][bi])
        yaw, axy = batch["iv_ayaw"][bi, ei], batch["iv_axy"][bi, ei]
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        Rz = torch.stack([torch.stack([cy, sy, torch.zeros_like(cy)], -1),
                          torch.stack([-sy, cy, torch.zeros_like(cy)], -1),
                          torch.tensor([0.0, 0.0, 1.0], device=cy.device).expand(len(cy), 3)], -2)  # world -> A_i
        ray_a = torch.einsum("mij,mkvpj->mkvpi", Rz, rays_w)
        cam_a = torch.einsum("mij,mkvj->mkvi", Rz, c - axy[:, None, None])  # relative to the head at the event
        dt = (fr.float() / 15.0 - (batch["iv_a"][bi, ei] + batch["iv_b"][bi, ei]).float()[:, None] / 200.0)
        m = fp_m[bi, ei]
        dxy, dyaw, g = self.vres(z[bi, ei], self.side(side[bi, ei]), t_sel, key_mask, ray_a, cam_a, dt, initial_fp=m)
        yaw_m = torch.atan2(m[:, 3], m[:, 2])
        gxy, gyaw = g[:, :1], g[:, -1:]
        yaw_f = yaw_m + gyaw[:, 0] * dyaw[:, 0]
        fin = torch.cat([m[:, :2] + gxy * dxy, torch.stack([torch.cos(yaw_f), torch.sin(yaw_f)], -1)], -1)
        fp_f = fp_m.clone()
        fp_f[bi, ei] = fin.to(fp_f.dtype)
        gate = gate.clone()
        gate[bi, ei] = g[:, 0].to(gate.dtype)
        gate_yaw[bi, ei] = gyaw[:, 0].to(gate.dtype)
        return result(fp_m, fp_f, gate, gate_yaw)

    def forward(self, batch, feats=None):
        """feats: backbone tokens (B, F, V, P, 768) for appearance / residual variants."""
        tok, app50 = None, None
        if feats is not None:
            B, Fr, V, P, _ = feats.shape
            tok, app = self.visual_tokens(feats.flatten(0, 1), batch["patch_mask"].repeat_interleave(Fr, 0))
            tok, app = tok.view(B, Fr, V, P, -1), app.view(B, Fr, -1)
            if self.appearance:
                app50, _ = self.app_to_50hz(app, batch["img_valid"], batch["app_idx50"])
        h50, e100 = self.encode(batch["imu"], batch["geom"], batch["flags"], app50, batch.get("pad50"))
        dense = self.dense_logits(h50, e100)
        out = dict(dense=dense)
        if "iv_side" in batch:
            sp = torch.sigmoid(dense[..., 1].float()).detach()
            out["fp_motion"], out["fp"], out["gate"], out["gate_yaw"] = self.footprints(
                h50, sp, batch, tok, return_gate_pair=True)
            if self.base_frozen:
                # A batch may contain no eligible intervals/visual observations. Keep a
                # zero-gradient path so residual-only training can still call backward.
                out["fp"] = out["fp"] + self.vres.out[-1].weight.sum() * 0.0
            out["residual"] = self.residual and tok is not None
        return out
