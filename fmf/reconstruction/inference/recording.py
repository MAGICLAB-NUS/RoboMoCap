"""Full-recording inference: per session, decode video once, run the frozen backbone once per frame, slide
4 s windows (2 s stride) for dense probabilities, decode intervals, then predict one footprint per interval."""
import itertools
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from fmf.reconstruction.common import to_world, wrap
from fmf.reconstruction.data.sessions import (MAX_IV, N100, add_visual_flags, anchor_frame, empty_intervals,
                                              uses_video, visual_meta, window_inputs)
from fmf.reconstruction.metrics import Accumulator, decode
from fmf.reconstruction.video.nvdec import decode_session
from fmf.reconstruction.video.frames import ALIGN, APP_HZ, WIN_FRAMES, residual_frames, to_input

STRIDE = 200


def window_starts(T):
    last = int(np.ceil(max(T - N100, 0) / ALIGN)) * ALIGN
    return sorted(set(list(range(0, last + 1, STRIDE)) + [last]))


def _to(items, device):
    return {k: torch.from_numpy(np.ascontiguousarray(np.stack([d[k] for d in items]))).to(device) for k in items[0]}


def session_frames(s, pair="eye"):
    starts = window_starts(s.T)
    n = starts[-1] * 3 // 20 + WIN_FRAMES
    fr, va = decode_session(s.rec["session"], n, pair)
    va &= ((np.arange(n) / APP_HZ * 100) < s.T)[:, None]
    return fr, va


class Runner:
    def __init__(self, model, backbone, cfg, device="cuda", bs=64):
        self.m, self.bb, self.cfg, self.dev, self.bs = model, backbone, cfg, device, bs
        self.video = uses_video(cfg["mode"])
        self.pair = cfg.get("pair", "eye")

    @torch.no_grad()
    def session_tokens(self, s, frames, img_valid):
        """(Fs, V, P, d) projected tokens and (Fs, 256) appearance for the whole session."""
        from fmf.reconstruction.video.frames import camera_geometry
        _, pmask, _, _ = camera_geometry(s.device, self.pair)
        toks, apps = [], []
        pm = torch.from_numpy(pmask).to(self.dev)
        for i in range(0, len(frames), 256):
            x = to_input(frames[i:i + 256][None])
            f = self.bb(x).view(-1, 2, *self.bb_tokens_shape(x))
            t, a = self.m.visual_tokens(f, pm[None].expand(len(f), -1, -1))
            toks.append(t.to(torch.bfloat16))
            apps.append(a)
        return torch.cat(toks), torch.cat(apps)

    @staticmethod
    def bb_tokens_shape(x):
        return (x.shape[-2] // 16) * (x.shape[-1] // 16), 768

    @torch.no_grad()
    def run(self, s, frames=None, img_valid=None, dec=None, sets=None):
        """Returns merged dense probabilities (T, 2, 4) and {name: interval rows} with world footprints in cols 5:8
        and the fusion gate in col 9. dec: decode predicted intervals as "pred"; sets: extra interval sets (e.g. O1)."""
        cfg = self.cfg
        starts = window_starts(s.T)
        tok_s = app_s = None
        if self.video:
            tok_s, app_s = self.session_tokens(s, frames, img_valid)
        win, hs, sps = [], [], []
        acc = np.zeros((s.T, 2, 4))
        wsum = np.zeros(s.T)
        hann = np.hanning(N100 + 2)[1:-1]
        for k in range(0, len(starts), self.bs):
            items = []
            for a in starts[k:k + self.bs]:
                d, pv = window_inputs(s, a, cfg["stats"], cfg["mode"], cfg["imu_set"])
                if self.video:
                    k0 = a * 3 // 20
                    iv = img_valid[k0:k0 + WIN_FRAMES]
                    meta = visual_meta(s, a, pv, self.pair)
                    d.update(meta, img_valid=iv)
                    add_visual_flags(d, iv)
                    d.pop("app_age")
                    d["frame_ok"] = iv.any(1) & meta["cam_valid"]
                d["pv"] = pv
                items.append(d)
            b = _to([{k: v for k, v in d.items() if k not in ("frame_ok", "pv")} for d in items], self.dev)
            app50 = None
            if self.video and self.m.appearance:
                idx = torch.tensor([a * 3 // 20 for a in starts[k:k + self.bs]], device=self.dev)
                fr = idx[:, None] + torch.arange(WIN_FRAMES, device=self.dev)[None]
                app50, _ = self.m.app_to_50hz(app_s[fr], b["img_valid"], b["app_idx50"])
            with torch.autocast("cuda", torch.bfloat16):
                h, e = self.m.encode(b["imu"], b["geom"], b["flags"], app50, b["pad50"])
                p = torch.sigmoid(self.m.dense_logits(h, e).float())
            pn = p.cpu().numpy()
            for j, a in enumerate(starts[k:k + self.bs]):
                n = min(N100, s.T - a)
                acc[a:a + n] += pn[j, :n] * hann[:n, None, None]
                wsum[a:a + n] += hann[:n]
                win.append((a, items[j], {kk: v[j:j + 1] for kk, v in b.items()}))
            hs.append(h)
            sps.append(p[..., 1])
        probs = acc / np.maximum(wsum, 1e-9)[:, None, None]
        h_all, sp_all = torch.cat(hs), torch.cat(sps)
        sets = dict(sets or {})
        if dec is not None:
            sets["pred"] = decode(probs[:, :, 0], **dec)
        outs = {}
        for name, rows in sets.items():
            iv = np.concatenate([rows[:, :9], np.zeros((len(rows), 1))], 1)
            iv[:, 5:8] = np.nan
            self.footprints(s, iv, starts, win, h_all, sp_all, tok_s)
            outs[name] = iv
        return probs, outs

    def footprints(self, s, iv, starts, win, h_all, sp_all, tok_s):
        """Assign each interval to the window that covers most of it (ties: most centred), batch per window."""
        groups = defaultdict(list)
        centres = np.array(starts) + N100 // 2
        for r, row in enumerate(iv):
            st, en = int(row[1]), int(row[2])
            cover = np.minimum(en, np.array(starts) + N100) - np.maximum(st, starts)
            best = np.flatnonzero(cover == cover.max())
            w = best[np.argmin(np.abs(centres[best] - (st + en) / 2))]
            groups[w].append(r)
        for w, rows in groups.items():
            for c in range(0, len(rows), MAX_IV):
                self._window_fp(s, iv, rows[c:c + MAX_IV], w, starts[w], win[w], h_all[w:w + 1], sp_all[w:w + 1], tok_s)

    @torch.no_grad()
    def _window_fp(self, s, iv, rows, w, a, win, h, sp, tok_s):
        d = empty_intervals()
        keep = []
        requested = set(rows)
        if self.m.event_decoder is not None:
            # Include neighboring predicted events even if another window owns their output.
            # This matches event attention at training without reference foot poses.
            context = [r for r, row in enumerate(iv)
                       if min(int(row[2]), a + N100, s.T) - max(int(row[1]), a)
                       >= min(20, int(row[2]) - int(row[1]))]
            extras = [r for r in context if r not in requested]
            rows = sorted(list(rows) + extras[:max(0, MAX_IV - len(rows))], key=lambda r: iv[r, 1])
        for k, r in enumerate(rows):
            st, en = int(iv[r, 1]), int(iv[r, 2])
            lo, hi = max(st, a), min(en, a + N100, s.T)
            f = anchor_frame(s, lo, hi) if hi - lo >= 2 else None
            if f is None:
                continue
            d["iv_side"][k], d["iv_a"][k], d["iv_b"][k] = int(iv[r, 0]), lo - a, hi - a
            d["iv_axy"][k], d["iv_ayaw"][k], d["iv_mask"][k] = f[0], f[1], True
            if self.video:
                d["iv_frames"][k], d["iv_frames_valid"][k] = residual_frames(lo - a, hi - a, win[1]["frame_ok"])
            if r in requested:
                keep.append((k, r, f))
        if not keep:
            return
        b = dict(win[2])
        b.update({k: torch.from_numpy(v[None]).to(self.dev) for k, v in d.items()})
        tok = None
        if self.video and self.m.residual:
            k0 = a * 3 // 20
            tok = tok_s[k0:k0 + WIN_FRAMES][None]
        with torch.autocast("cuda", torch.bfloat16):
            _, fp, gate = self.m.footprints(h, sp, b, tok)
        fp, gate = fp[0].float().cpu().numpy(), gate[0].float().cpu().numpy()
        for k, r, (axy, ayaw) in keep:
            iv[r, 5:7] = to_world(fp[k, :2], ayaw, axy[:2])
            iv[r, 7] = wrap(np.arctan2(fp[k, 3], fp[k, 2]) + ayaw)
            iv[r, 9] = gate[k]


DECODE_GRID = dict(on_off=[(0.5, 0.3), (0.6, 0.4), (0.7, 0.5)], min_len=[6, 8, 12], gap=[3, 6])


def tune_decode(probs, sessions):
    """Pick hysteresis / persistence on validation sessions by touchdown + liftoff F1@100 ms."""
    best = None
    for (on, off), ml, gp in itertools.product(DECODE_GRID["on_off"], DECODE_GRID["min_len"], DECODE_GRID["gap"]):
        acc = Accumulator()
        for s, p in zip(sessions, probs):
            acc.add_session(s.iv, decode(p[:, :, 0], on, off, ml, gp), p[:, :, 0], s.support, s.lvalid, footprints=False)
        sm = acc.summary()
        score = sm["td_F1@100ms"] + sm["lo_F1@100ms"]
        if best is None or score > best[0]:
            best = (score, dict(on=on, off=off, min_len=ml, gap=gp))
    return best[1]


def iterate_sessions(runner, sessions, threads=3):
    """Yields (session, frames, img_valid) with video decoding prefetched on threads."""
    if not runner.video:
        for s in sessions:
            yield s, None, None
        return
    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(session_frames, s, runner.pair) for s in sessions[:threads]]
        for i, s in enumerate(sessions):
            fr, va = futs[i].result()
            futs[i] = None
            if i + threads < len(sessions):
                futs.append(ex.submit(session_frames, sessions[i + threads], runner.pair))
            yield s, fr, va


def evaluate(runner, sessions, dec=None, tune=False):
    """Predicted-interval and oracle-interval (O1) metrics, overall and per family. With tune, decoding thresholds
    are first chosen on these sessions (validation only), which costs one extra dense pass."""
    if tune:
        probs = [runner.run(s, fr, va)[0] for s, fr, va in iterate_sessions(runner, sessions)]
        dec = tune_decode(probs, sessions)
    accs = {t: (Accumulator(), defaultdict(Accumulator)) for t in ("pred", "O1")}
    gates = []
    for s, fr, va in iterate_sessions(runner, sessions):
        p, outs = runner.run(s, fr, va, dec=dec, sets={"O1": s.iv})
        fp_ok = bool(s.pose_valid.any())
        gates += list(outs["pred"][:, 9])
        for tag in ("pred", "O1"):
            for a in (accs[tag][0], accs[tag][1][s.rec["primitive"]]):
                a.add_session(s.iv, outs[tag][:, :9], p[:, :, 0], s.support, s.lvalid, footprints=fp_ok)
    res = {"decode": dec}
    for tag, (acc, fam) in accs.items():
        res[tag] = acc.summary()
        res[f"{tag}/family"] = {k: v.summary() for k, v in sorted(fam.items())}
    if runner.video and gates:
        res["pred"]["gate_mean"] = float(np.mean(gates))
    return res
