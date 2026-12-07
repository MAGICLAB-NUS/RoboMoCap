"""Long-window input-only construction plus separately attached training targets."""
import json
import difflib

import numpy as np

from fmf.reconstruction.common import cache_dir
from fmf.reconstruction.data.sessions import (BAD_FP, F, Session, TrainWindows as BaseWindows, add_visual_flags,
                                              anchor_frame, anchor_target, window_inputs as short_inputs,
                                              visual_meta as short_visual_meta, window_labels)
from fmf.reconstruction.metrics import predecessor
from fmf.reconstruction.video.frames import ALIGN, APP_HZ, K_RES, frame_request
from fmf.reconstruction.data.targets import TARGET_VERSION, load_targets


def select_recordings(records, split_keys, keys=None, source='manifest'):
    """Recordings of one split part; `keys` (recording keys or session paths) must lie inside it."""
    allowed = set(split_keys)
    eligible = [r for r in records if 'error' not in r and r['key'] in allowed]
    if keys is None:
        missing = allowed - {r['key'] for r in eligible}
        if missing:
            raise ValueError(f'{len(missing)} split recordings missing from {source}, e.g. {sorted(missing)[:5]}')
        return eligible
    requested = [keys] if isinstance(keys, str) else list(keys)
    aliases = {}
    for r in eligible:
        aliases[r['key']] = r['key']
        aliases[r['session']] = r['key']
        aliases[r['session'].removeprefix('actions/')] = r['key']
    resolved, missing = set(), []
    for key in requested:
        clean = str(key).strip().rstrip('/')
        if clean in aliases:
            resolved.add(aliases[clean])
        else:
            missing.append(clean)
    if missing:
        suggestions = {key: difflib.get_close_matches(key, [r['key'] for r in eligible], n=2) for key in missing}
        raise ValueError(f'Requested recordings not found in the permitted cohort: {missing!r}. '
                         f'Manifest: {source}. Similar eligible keys: {suggestions!r}. '
                         'For automatic selection, omit --smoke-recording.')
    return [r for r in eligible if r['key'] in resolved]


def load_sessions(split_keys, *, observations='observations', dense_targets=None, keys=None):
    """Require complete cohorts instead of silently dropping missing observation files."""
    root = cache_dir()
    records = json.loads((root / 'manifest.json').read_text())['sessions']
    selected = select_recordings(records, split_keys, keys, root / 'manifest.json')
    if not selected:
        raise ValueError('Empty recording cohort')
    ready = root / observations / 'readiness.json'
    if ready.exists() and not json.loads(ready.read_text()).get('complete'):
        raise ValueError('Observation cache is incomplete')
    for r in selected:
        if not (root / observations / f"{r['key']}.npz").exists():
            raise FileNotFoundError(f"Missing observations for {r['key']}")
    if dense_targets is not None:
        ready = root / dense_targets / 'readiness.json'
        metadata = json.loads(ready.read_text())
        if not metadata.get('complete') or metadata.get('version') != TARGET_VERSION:
            raise ValueError('Dense targets must be completely prepared before training')
        if metadata.get('observations') != observations:
            raise ValueError('Dense targets use a different observation variant')
        for r in selected:
            if r['key'] not in metadata['keys'] or not (root / dense_targets / f"{r['key']}.npz").exists():
                raise ValueError(f"Missing dense targets for {r['key']}")
    return [Session(r, root, obs=observations) for r in selected]


def window_inputs(s, start, stats, mode='app_res', imu_set='both', n100=1200, pose_drop=None, plane_drop=False):
    """Reuse 4-s numeric feature conventions without mutating historical constants."""
    if n100 % 400:
        raise ValueError('Long windows must contain whole four-second blocks')
    pieces, poses = [], []
    for offset in range(0, n100, 400):
        drop = None
        if pose_drop is not None:
            lo, hi = max(0, pose_drop[0] - offset), min(400, pose_drop[1] - offset)
            if hi > lo:
                drop = (lo, hi)
        d, pv = short_inputs(s, start + offset, stats, mode, imu_set, drop, plane_drop)
        pieces.append(d)
        poses.append(pv)
    out = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    pv = np.concatenate(poses)
    # One common window-centre reference, rather than three inconsistent yaw origins.
    idx = start + np.arange(0, n100, 2)
    inside = (idx >= 0) & (idx < s.T)
    clipped = np.clip(idx, 0, s.T - 1)
    centre = int(np.clip(start + n100 // 2, 0, s.T - 1))
    dyaw = s.head_yaw[clipped] - s.head_yaw[centre]
    out['geom'][:, 12] = np.where(pv[::2], np.sin(dyaw), 0)
    out['geom'][:, 13] = np.where(pv[::2], np.cos(dyaw), 0)
    out['head_pos50'] = np.where((inside & pv[::2])[:, None], s.head_pos[clipped], 0).astype(np.float32)
    out['head_yaw50'] = np.where(inside & pv[::2], s.head_yaw[clipped], 0).astype(np.float32)
    # Both temporal encoders and foot-memory retrieval reset at tracking gaps.
    out['pad50'] |= ~pv.reshape(-1, 2).all(-1)
    return out, pv


def visual_meta(s, start, pv, pair='eye'):
    pieces = [short_visual_meta(s, start + off, pv[off:off + 400], pair)
              for off in range(0, len(pv), 400)]
    out = {k: np.concatenate([p[k] for p in pieces]) for k in ('app_age', 'R_wc', 'c_w', 'cam_valid')}
    out['app_idx50'] = np.concatenate([p['app_idx50'] + i * 60 for i, p in enumerate(pieces)])
    out.update(rays_c=pieces[0]['rays_c'], patch_mask=pieces[0]['patch_mask'])
    out['cam_valid'] &= start + np.arange(len(out['cam_valid'])) / APP_HZ * 100 >= 0
    return out


def select_contact_frames(a, b, frame_ok, k=K_RES):
    candidates = np.flatnonzero(frame_ok & (np.arange(len(frame_ok)) >= max(a - 30, 0) * APP_HZ / 100)
                               & (np.arange(len(frame_ok)) < b * APP_HZ / 100))
    frames, mask = np.zeros(k, np.int64), np.zeros(k, bool)
    if len(candidates):
        pick = candidates[np.unique(np.linspace(0, len(candidates) - 1, min(k, len(candidates))).round().astype(int))]
        frames[:len(pick)], mask[:len(pick)] = pick, True
    return frames, mask


def empty_intervals(capacity):
    return dict(iv_side=np.zeros(capacity, np.int64), iv_a=np.zeros(capacity, np.int64),
                iv_b=np.ones(capacity, np.int64), iv_prev=np.full(capacity, -1, np.int64),
                iv_tgt=np.zeros((capacity, 3), np.float32), iv_mask=np.zeros(capacity, bool),
                iv_tmask=np.zeros(capacity, bool), iv_axy=np.zeros((capacity, 3), np.float32),
                iv_ayaw=np.zeros(capacity, np.float32), iv_frames=np.zeros((capacity, K_RES), np.int64),
                iv_frames_valid=np.zeros((capacity, K_RES), bool))


def window_intervals(s, start, n100, *, rng=None, jitter=0, frame_ok=None, pv=None):
    out = empty_intervals(24 * (n100 // 400))
    selected = {}
    for ri, row in enumerate(s.iv):
        st, en = int(row[F['start']]), int(row[F['end']])
        lo, hi = max(st, start, 0), min(en, start + n100, s.T)
        if hi - lo < min(20, en - st) or not np.isfinite(row[[F['x'], F['y'], F['yaw']]]).all():
            continue
        if rng is not None and jitter:
            lo = int(np.clip(lo + round(rng.normal(0, jitter)), max(start, 0), hi - 2))
            hi = int(np.clip(hi + round(rng.normal(0, jitter)), lo + 2, min(start + n100, s.T)))
        if pv is not None and not pv[(lo + hi) // 2 - start]:
            continue
        frame = anchor_frame(s, lo, hi)
        if frame is None:
            continue
        k = len(selected)
        if k >= len(out['iv_mask']):
            raise ValueError('Too many contacts for long-window capacity; refusing silent truncation')
        out['iv_side'][k], out['iv_a'][k], out['iv_b'][k] = int(row[F['side']]), lo - start, hi - start
        out['iv_tgt'][k] = anchor_target(s, 0, lo, hi, row)
        out['iv_axy'][k], out['iv_ayaw'][k] = frame
        out['iv_mask'][k], out['iv_tmask'][k] = True, not (int(row[F['flags']]) & BAD_FP)
        if frame_ok is not None:
            out['iv_frames'][k], out['iv_frames_valid'][k] = select_contact_frames(lo - start, hi - start, frame_ok)
        selected[ri] = k
    for ri, ki in selected.items():
        pj = predecessor(s.iv, ri)
        if not s.iv[ri, F['cens_start']] and pj in selected:
            kj = selected[pj]
            t0 = (out['iv_a'][kj] + out['iv_b'][kj]) // 2
            t1 = (out['iv_a'][ki] + out['iv_b'][ki]) // 2
            tracking = pv is None or pv[min(t0, t1):max(t0, t1) + 1].all()
            if tracking and out['iv_tmask'][ki] and out['iv_tmask'][kj]:
                out['iv_prev'][ki] = kj
    return out


def dense_window(target, start, n100, pad50):
    idx = (start + np.arange(0, n100, 2)) // 2
    inside = (idx >= 0) & (idx < len(target['t'])) & ~pad50
    clipped = np.clip(idx, 0, len(target['t']) - 1)
    valid = target['marker_valid'][clipped] & inside[:, None, None]
    return dict(marker_target=np.where(valid[..., None], target['markers'][clipped], 0).astype(np.float32),
                marker_valid=valid, plant_id=np.where(inside[:, None], target['plant_id'][clipped], -1))


class TrainWindows(BaseWindows):
    """Deterministic long windows, with whole-epoch coverage and optional yaw balancing."""
    def __init__(self, sessions, stats, mode, n_items=0, *, config, epochs=0, multiple=1,
                 augment=True, seed=0):
        settings = config['data']
        super().__init__(sessions, stats, mode, n_items, settings['imu_set'], seed,
                         settings['jitter'], augment=augment, pair=settings['pair'], group=1,
                         yaw_sampling_fraction=settings['yaw_sampling_fraction'] if augment else 0,
                         yaw_sampling_strategy=settings['yaw_sampling_strategy'])
        self.settings = settings
        self.span = settings['window_seconds'] * 100
        self.p = np.asarray([max(s.T - self.span, 1) for s in sessions], float)
        self.p /= self.p.sum()
        self.epochs, self._cache = epochs, (None, None)
        if epochs:
            n = sum(int(np.ceil((s.T + self.span / 2) / self.span)) for s in sessions)
            self.base_per_epoch = max(multiple, n // multiple * multiple)
            self.per_epoch = int(np.ceil(self.base_per_epoch / (1 - self.yaw_sampling_fraction) / multiple)) * multiple
            self.n = epochs * self.per_epoch

    def yaw_chunk(self, rng):
        if self.yaw_sampling_strategy == 'uniform':
            si = int(rng.choice(len(self.s), p=self.p))
            return si, ALIGN * (int(rng.integers(0, max(self.s[si].T - self.span, 1))) // ALIGN)
        si, centre = self.yaw_events[int(np.searchsorted(self.yaw_cdf, rng.random(), side='right'))]
        start = int(np.clip(centre - self.span // 2, 0, max(self.s[si].T - self.span, 0)))
        return si, ALIGN * (start // ALIGN)

    def window(self, s, a, rng):
        pose_drop = None
        if self.augment and rng.random() < self.p_pose:
            length = int(rng.integers(50, min(200, self.span)))
            lo = int(rng.integers(0, self.span - length))
            pose_drop = (lo, lo + length)
        d, pv = window_inputs(s, a, self.stats, self.mode, self.imu_set, self.span, pose_drop,
                              self.augment and rng.random() < self.p_plane)
        d.update(window_labels(s, a, n=self.span))
        meta = visual_meta(s, a, pv, self.pair)
        frames = self.span * 3 // 20
        ids, valid = frame_request(s.rec['session'], a * 3 // 20, frames, self.pair)
        times = a + np.arange(frames) / APP_HZ * 100
        valid &= ((times >= 0) & (times < s.T))[:, None]
        if self.augment:
            if rng.random() < self.p_video:
                valid[:] = False
            else:
                for v in range(valid.shape[1]):
                    if rng.random() < self.p_view:
                        valid[:, v] = False
                if rng.random() < self.settings['blackout_probability']:
                    length = int(self.settings['blackout_seconds'] * APP_HZ)
                    lo = int(rng.integers(0, frames - length + 1))
                    valid[lo:lo + length] = False
        d.update(meta, frame_ids=ids, img_valid=valid)
        add_visual_flags(d, valid)
        d.pop('app_age')
        d.update(window_intervals(s, a, self.span, rng=rng, jitter=self.jitter,
                                  frame_ok=valid.any(-1) & meta['cam_valid'], pv=pv))
        path = cache_dir() / self.settings['dense_targets'] / f"{s.rec['key']}.npz"
        d.update(dense_window(load_targets(str(path)), a, self.span, d['pad50']))
        return d

    def epoch_items(self, epoch):
        rng = np.random.default_rng((self.seed, 7919, epoch))
        items = []
        for si, s in enumerate(self.s):
            offset = ALIGN * int(rng.integers(0, self.span // ALIGN))
            items.extend((si, a) for a in range(-offset, s.T, self.span))
        order = rng.permutation(len(items))
        if len(order) < self.base_per_epoch:
            order = np.concatenate([order, rng.choice(len(items), self.base_per_epoch - len(order))])
        base = [items[k] for k in order[:self.base_per_epoch]]
        base.extend(self.yaw_chunk(rng) for _ in range(self.per_epoch - self.base_per_epoch))
        return [base[k] for k in rng.permutation(len(base))]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        if self.epochs:
            epoch, j = divmod(i, self.per_epoch)
            if self._cache[0] != epoch:
                self._cache = (epoch, self.epoch_items(epoch))
            si, start = self._cache[1][j]
        elif self.yaw_sampling_fraction and rng.random() < self.yaw_sampling_fraction:
            si, start = self.yaw_chunk(rng)
        else:
            si = int(rng.choice(len(self.s), p=self.p))
            start = ALIGN * (int(rng.integers(0, max(self.s[si].T - self.span, 1))) // ALIGN)
        # Base chunk stacks exactly one window and appends the session index.
        return self.chunk(si, start, rng)
