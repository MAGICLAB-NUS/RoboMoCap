"""Long-window recording inference; never loads dense marker targets."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fmf.reconstruction.common import to_world, wrap
from fmf.reconstruction.data.sessions import add_visual_flags, anchor_frame
from fmf.reconstruction.inference.recording import _to, tune_decode
from fmf.reconstruction.metrics import Accumulator, decode
from fmf.reconstruction.video.frames import ALIGN, APP_HZ, to_input
from fmf.reconstruction.data.windows import empty_intervals, select_contact_frames, visual_meta, window_inputs


def window_starts(length, n100, stride):
    last = int(np.ceil(max(length - n100, 0) / ALIGN)) * ALIGN
    return sorted(set([*range(0, last + 1, stride), last]))


class Runner:
    def __init__(self, model, backbone, cfg, device='cuda'):
        self.m, self.bb, self.cfg, self.dev = model, backbone, cfg, device
        self.pair = cfg.get('pair', 'eye')
        self.video = backbone is not None
        self.n100 = cfg['data']['window_seconds'] * 100
        self.stride = cfg['data']['stride_seconds'] * 100
        self.bs = cfg.get('inference_batch_size', 1)

    def autocast(self):
        kind = torch.device(self.dev).type
        return torch.autocast(kind, torch.bfloat16, enabled=kind == 'cuda')

    @torch.no_grad()
    def session_tokens(self, frames):
        """Keep recording-length patch tokens on CPU; bound backbone activation size."""
        from fmf.reconstruction.video.frames import camera_geometry
        _, patch_mask, _, _ = camera_geometry(self._device_name, self.pair)
        pm = torch.as_tensor(patch_mask, device=self.dev)
        tokens, appearances = [], []
        chunk = max(1, self.cfg.get('backbone_chunk', 16) // 2)
        for i in range(0, len(frames), chunk):
            raw = frames[i:i + chunk].to(self.dev)
            features = self.bb(to_input(raw[None]), chunk=self.cfg.get('backbone_chunk', 16))
            features = features.reshape(len(raw), 2, -1, 768)
            with self.autocast():
                tok, app = self.m.visual_tokens(features, pm[None].expand(len(raw), -1, -1))
            tokens.append(tok.to(dtype=torch.bfloat16, device='cpu'))
            appearances.append(app.float().cpu())
        return torch.cat(tokens), torch.cat(appearances)

    @torch.no_grad()
    def run(self, s, frames=None, img_valid=None, dec=None, sets=None):
        starts = window_starts(s.T, self.n100, self.stride)
        tok_s = app_s = None
        self._device_name = s.device
        if self.video:
            tok_s, app_s = self.session_tokens(frames)
        probability = np.zeros((s.T, 2, 4), float)
        denominator = np.zeros(s.T)
        hann = np.hanning(self.n100 + 2)[1:-1]
        windows, states, stable = [], [], []
        nframes = self.n100 * 3 // 20
        for start in range(0, len(starts), self.bs):
            items = []
            for a in starts[start:start + self.bs]:
                d, pv = window_inputs(s, a, self.cfg['stats'], self.cfg['mode'], self.cfg['imu_set'], self.n100)
                if self.video:
                    k0 = a * 3 // 20
                    valid = img_valid[k0:k0 + nframes]
                    d.update(visual_meta(s, a, pv, self.pair), img_valid=valid)
                    add_visual_flags(d, valid)
                    d.pop('app_age')
                items.append(d)
            batch = _to(items, self.dev)
            app = None
            if self.video:
                slices = torch.stack([app_s[a * 3 // 20:a * 3 // 20 + nframes]
                                      for a in starts[start:start + self.bs]]).to(self.dev)
                app, _ = self.m.app_to_50hz(slices, batch['img_valid'], batch['app_idx50'])
            with self.autocast():
                h, e = self.m.encode(batch['imu'], batch['geom'], batch['flags'], app, batch['pad50'])
                pred = self.m.dense_logits(h, e).float().sigmoid()
            for j, a in enumerate(starts[start:start + self.bs]):
                n = min(self.n100, s.T - a)
                probability[a:a + n] += pred[j, :n].cpu().numpy() * hann[:n, None, None]
                denominator[a:a + n] += hann[:n]
                windows.append(items[j])
                states.append(h[j:j + 1].float().cpu())
                stable.append(pred[j:j + 1, :, :, 1].cpu())
        probability /= denominator.clip(min=1e-9)[:, None, None]
        outputs = {}
        requested = dict(sets or {})
        if dec is not None:
            requested['pred'] = decode(probability[:, :, 0], **dec)
        for name, rows in requested.items():
            intervals = np.concatenate([rows[:, :9], np.zeros((len(rows), 1))], 1)
            intervals[:, 5:8] = np.nan
            self.footprints(s, intervals, starts, windows, states, stable, tok_s)
            outputs[name] = intervals
        return probability, outputs

    def footprints(self, s, rows, starts, windows, states, stable, tokens):
        owners = defaultdict(list)
        starts_np = np.asarray(starts)
        centres = starts_np + self.n100 / 2
        for i, row in enumerate(rows):
            coverage = np.minimum(row[2], starts_np + self.n100) - np.maximum(row[1], starts_np)
            candidates = np.flatnonzero(coverage == coverage.max())
            owner = candidates[np.argmin(abs(centres[candidates] - (row[1] + row[2]) / 2))]
            owners[int(owner)].append(i)
        capacity = 24 * (self.n100 // 400)
        for owner, ids in owners.items():
            for j in range(0, len(ids), capacity):
                self._window_fp(s, rows, ids[j:j + capacity], starts[owner], windows[owner],
                                states[owner].to(self.dev), stable[owner].to(self.dev), tokens)

    @torch.no_grad()
    def _window_fp(self, s, rows, ids, a, window, h, stable, tokens):
        intervals = empty_intervals(24 * (self.n100 // 400))
        keep = []
        frame_ok = None if not self.video else window['img_valid'].any(-1) & window['cam_valid']
        for k, i in enumerate(ids):
            lo, hi = max(int(rows[i, 1]), a), min(int(rows[i, 2]), a + self.n100, s.T)
            frame = anchor_frame(s, lo, hi) if hi - lo >= 2 else None
            if frame is None or window['pad50'][min(((lo + hi) // 2 - a) // 2, len(window['pad50']) - 1)]:
                continue
            intervals['iv_side'][k], intervals['iv_a'][k], intervals['iv_b'][k] = int(rows[i, 0]), lo - a, hi - a
            intervals['iv_mask'][k], intervals['iv_axy'][k], intervals['iv_ayaw'][k] = True, frame[0], frame[1]
            if frame_ok is not None:
                intervals['iv_frames'][k], intervals['iv_frames_valid'][k] = select_contact_frames(lo - a, hi - a, frame_ok)
            keep.append((k, i, frame))
        if not keep:
            return
        batch = _to([dict(window, **intervals)], self.dev)
        tok = None
        if self.video:
            k0 = a * 3 // 20
            tok = tokens[k0:k0 + self.n100 * 3 // 20][None].to(self.dev)
        with self.autocast():
            _, fp, gate = self.m.footprints(h, stable, batch, tok)
        fp, gate = fp[0].float().cpu().numpy(), gate[0].float().cpu().numpy()
        for k, i, (position, yaw) in keep:
            rows[i, 5:7] = to_world(fp[k, :2], yaw, position[:2])
            rows[i, 7] = wrap(np.arctan2(fp[k, 3], fp[k, 2]) + yaw)
            rows[i, 9] = gate[k]


def session_frames(runner, s):
    from fmf.reconstruction.data.cameras import PAIRS
    from fmf.reconstruction.video.frames import grid_times, plan
    from fmf.reconstruction.video.inputs import decode as decode_video
    starts = window_starts(s.T, runner.n100, runner.stride)
    n = starts[-1] * 3 // 20 + runner.n100 * 3 // 20
    images, availability = [], []
    for cam in PAIRS[runner.pair]:
        ids, valid = plan(s.rec['session'], cam, grid_times(0, n))
        valid &= np.arange(n) / APP_HZ * 100 < s.T
        frames, actual = decode_video(s.rec['session'], cam, ids, valid, device=runner.dev)
        images.append(frames.cpu())
        availability.append(actual)
        del frames
    return torch.stack(images, 1), np.stack(availability, 1)


def _atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


class EvaluationBudgetReached(RuntimeError):
    pass


def evaluate(runner, sessions, *, out_dir, identity, dec=None, tune=False, should_stop=None):
    """Atomic, provenance-checked per-recording evaluation; selection is validation-only."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(checkpoint=identity, config=hashlib.sha256(json.dumps(runner.cfg, sort_keys=True,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)).encode()).hexdigest(),
        keys=[s.rec['key'] for s in sessions], tune=tune, decode=dec)
    manifest = output / 'identity.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('Evaluation identity changed; use a fresh output directory')
    if not manifest.exists() and any(output.iterdir()):
        raise ValueError('Existing evaluation files have no identity')
    manifest.write_text(json.dumps(identity, indent=2) + '\n')

    def check_budget():
        if should_stop is not None and should_stop():
            raise EvaluationBudgetReached('Evaluation stopped between recordings; rerun to resume')

    if tune:
        directory = output / 'decode_probabilities'
        directory.mkdir(exist_ok=True)
        for s in sessions:
            path = directory / f"{s.rec['key']}.npz"
            if not path.exists():
                check_budget()
                frames, valid = session_frames(runner, s) if runner.video else (None, None)
                probability = runner.run(s, frames, valid)[0]
                _atomic_npz(path, probability=probability)
        chosen = output / 'selected_decode.json'
        if chosen.exists():
            dec = json.loads(chosen.read_text())
        else:
            check_budget()
            probs = []
            for s in sessions:
                with np.load(directory / f"{s.rec['key']}.npz") as z:
                    probs.append(z['probability'])
            dec = tune_decode(probs, sessions)
            tmp = chosen.with_suffix('.tmp')
            tmp.write_text(json.dumps(dec) + '\n')
            tmp.replace(chosen)
    if dec is None:
        raise ValueError('A frozen decoder or validation decode tuning is required')
    accumulators = {tag: (Accumulator(), defaultdict(Accumulator)) for tag in ('pred', 'O1')}
    for s in sessions:
        path = output / f"{s.rec['key']}.npz"
        if not path.exists():
            check_budget()
            frames, valid = session_frames(runner, s) if runner.video else (None, None)
            probability, outputs = runner.run(s, frames, valid, dec=dec, sets={'O1': s.iv})
            _atomic_npz(path, probability=probability, **outputs)
            print(f"evaluated {s.rec['key']}", flush=True)
        with np.load(path) as z:
            for tag, (acc, families) in accumulators.items():
                for value in (acc, families[s.rec['primitive']]):
                    value.add_session(s.iv, z[tag][:, :9], z['probability'][:, :, 0], s.support,
                                      s.lvalid, footprints=bool(s.pose_valid.any()))
    results = dict(decode=dec)
    for tag, (acc, families) in accumulators.items():
        results[tag] = acc.summary()
        results[tag + '/family'] = {k: v.summary() for k, v in sorted(families.items())}
    return results
