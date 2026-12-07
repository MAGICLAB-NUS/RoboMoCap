"""In-memory session store, input features and training windows.

Modes: imu (B1/P1-IMU), imu_geo (B2/P1), app (P2: + pooled appearance), app_res (P4: + visual residual).
"""
import json

import numpy as np
import torch

from fmf.reconstruction.common import cache_dir, to_local, wrap
from fmf.reconstruction.data.labels import FLAG_NO_STABLE, FLAG_PIVOT, FLAG_SLIDE, INTERVAL_FIELDS
from fmf.reconstruction.video.frames import (ALIGN, APP_HZ, K_RES, WIN_FRAMES, camera_geometry, camera_poses,
                                             frame_request, prefetch_times, residual_frames)

F = {k: i for i, k in enumerate(INTERVAL_FIELDS)}
WIN_S = 4.0
N100 = 400
MAX_IV = 24
IMU_SETS = {"both": slice(0, 12), "right": slice(0, 6), "left": slice(6, 12)}
MODES = ("imu", "imu_geo", "app", "app_res")
BAD_FP = FLAG_NO_STABLE | FLAG_SLIDE | FLAG_PIVOT


def uses_geo(mode):
    return mode != "imu"


def uses_video(mode):
    return mode in ("app", "app_res")


class Session:
    __slots__ = ("rec", "imu", "imu_valid", "geom", "pose_valid", "plane_valid", "head_pos", "head_yaw", "head_quat", "device",
                 "support", "stable", "lvalid", "iv", "T")

    def __init__(self, rec, root, labels=True, obs="observations"):
        o = np.load(root / obs / f"{rec['key']}.npz")
        self.rec = rec
        self.imu, self.imu_valid = o["imu"], o["imu_valid"]
        self.geom, self.pose_valid = o["geom"], o["pose_valid"]
        self.plane_valid = o["plane_valid"] if "plane_valid" in o.files else self.pose_valid
        self.head_pos, self.head_yaw, self.head_quat = o["head_pos"], o["head_yaw"], o["head_quat"]
        self.device = str(o["calib_device"])
        self.T = len(o["t"])
        if labels:
            lab = np.load(root / "labels" / f"{rec['key']}.npz")
            self.support, self.stable, self.lvalid = lab["support"], lab["stable"], lab["valid"]
            self.iv = lab["intervals"]


def compute_stats(sessions):
    imu = np.concatenate([s.imu[s.imu_valid.all(1)] for s in sessions])
    geo = np.concatenate([s.geom[s.pose_valid] for s in sessions])
    gm, gs = (geo.mean(0), geo.std(0) + 1e-6) if len(geo) else (np.zeros(13), np.ones(13))
    return dict(imu_mean=imu.mean(0), imu_std=imu.std(0) + 1e-6, geom_mean=gm, geom_std=gs)


def window_inputs(s, a, stats, mode, imu_set="both", pose_drop=None, plane_drop=False):
    """Inputs for label frames [a, a+400). Out-of-session samples are zero and flagged invalid.
    pose_drop: optional (lo, hi) window frames where the head pose is treated as lost (augmentation)."""
    i0 = 2 * a
    imu = np.zeros((2 * N100, 12), np.float32)
    iv = np.zeros((2 * N100, 2), bool)
    lo = max(i0, 0)
    hi = max(lo, min(i0 + 2 * N100, len(s.imu)))  # empty when the window lies outside the session
    imu[lo - i0:hi - i0] = (s.imu[lo:hi] - stats["imu_mean"]) / stats["imu_std"]
    iv[lo - i0:hi - i0] = s.imu_valid[lo:hi]
    keep = np.zeros(12, bool)
    keep[IMU_SETS[imu_set]] = True
    imu[:, ~keep] = 0
    imu[~np.repeat(iv, 6, 1)] = 0
    ivk = iv & np.array([keep[0], keep[6]])
    imu_in = np.concatenate([imu, ivk.astype(np.float32)], 1)

    g = np.zeros((N100, 20), np.float32)
    pv = np.zeros(N100, bool)
    lo = max(a, 0)
    hi = max(lo, min(a + N100, s.T))
    pv[lo - a:hi - a] = s.pose_valid[lo:hi]
    if pose_drop is not None:
        pv[pose_drop[0]:pose_drop[1]] = False
    plv = np.zeros(N100, bool)
    plv[lo - a:hi - a] = s.plane_valid[lo:hi]
    plv &= pv & (not plane_drop)
    if uses_geo(mode) and pv.any():
        g[lo - a:hi - a, :12] = (s.geom[lo:hi, :12] - stats["geom_mean"][:12]) / stats["geom_std"][:12]
        c = int(np.clip(a + N100 // 2, 0, s.T - 1))
        ry = s.head_yaw[lo:hi] - s.head_yaw[c]
        g[lo - a:hi - a, 12], g[lo - a:hi - a, 13] = np.sin(ry), np.cos(ry)
        g[lo - a:hi - a, 14] = (s.geom[lo:hi, 12] - stats["geom_mean"][12]) / stats["geom_std"][12]
        g[~plv, 14] = 0  # head height needs a floor estimate
        g[:, 15] = g[:, 16] = pv  # tracking support, pose valid
        g[:, 17] = plv          # plane valid; age/residual stay 0
        g[~pv] = 0
    else:
        pv[:] = False
    flags = np.zeros((N100, 8), np.float32)
    flags[:, 2] = ivk.reshape(N100, 2, 2).any((1, 2))
    flags[:, 3], flags[:, 4] = pv, plv
    pad = np.ones(N100, bool)
    pad[max(0, -a):max(0, min(N100, s.T - a))] = False
    return dict(imu=imu_in, geom=g[::2], flags=flags[::2], pad50=pad[::2]), pv


def visual_meta(s, a, pv100, pair="eye"):
    """Window-level camera geometry for grid frames k0..k0+59 (a multiple of ALIGN)."""
    k0 = a * 3 // 20
    rays, pmask, _, _ = camera_geometry(s.device, pair)
    R_wc, c_w, cam_ok = camera_poses(s, k0, WIN_FRAMES, pair)
    fr100 = np.clip(np.round(np.arange(WIN_FRAMES) / APP_HZ * 100).astype(int), 0, N100 - 1)
    cam_ok = cam_ok & pv100[fr100]
    t50 = np.arange(N100 // 2) / 50
    idx50 = np.clip(np.round(t50 * APP_HZ).astype(int), 0, WIN_FRAMES - 1)
    age = np.abs(t50 - idx50 / APP_HZ) * APP_HZ * 2  # in units of half a frame period, 0..1
    return dict(app_idx50=idx50, app_age=age.astype(np.float32), R_wc=R_wc, c_w=c_w, cam_valid=cam_ok,
                rays_c=rays, patch_mask=pmask)


def add_visual_flags(d, img_valid):
    v50 = img_valid[d["app_idx50"]]
    d["flags"][:, 0], d["flags"][:, 1] = v50[:, 0], v50[:, 1]
    d["flags"][:, 5] = d["flags"][:, 6] = d["app_age"]


def apply_decoded_validity(batch, decoded_valid):
    """Propagate real decoder availability to pooled appearance, fusion flags and residual keys."""
    valid = torch.as_tensor(decoded_valid, device=batch["img_valid"].device, dtype=torch.bool)
    valid = valid.reshape_as(batch["img_valid"]) & batch["img_valid"]
    batch["img_valid"] = valid
    idx = batch["app_idx50"]
    batch["flags"][..., :2] = valid.gather(1, idx[..., None].expand(-1, -1, valid.shape[-1]))
    if "iv_frames_valid" in batch:
        frames = batch["iv_frames"]
        any_view = valid.any(-1).gather(1, frames.flatten(1)).reshape_as(frames)
        batch["iv_frames_valid"] &= any_view


def boundary_targets(iv, a, n, sigma):
    t = np.zeros((n, 2, 2), np.float32)
    x = np.arange(n)
    for r in iv:
        side = int(r[F["side"]])
        for k, (col, cens) in enumerate((("start", "cens_start"), ("end", "cens_end"))):
            if r[F[cens]]:
                continue
            c = r[F[col]] - a
            if -4 * sigma < c < n + 4 * sigma:
                t[:, side, k] = np.maximum(t[:, side, k], np.exp(-0.5 * ((x - c) / sigma) ** 2))
    return t


def window_labels(s, a, n=N100, sigma=2.0):
    sup = np.zeros((n, 2), np.float32)
    st = np.zeros((n, 2), np.float32)
    m = np.zeros((n, 2), bool)
    lo = max(a, 0)
    hi = max(lo, min(a + n, s.T))
    sup[lo - a:hi - a], st[lo - a:hi - a], m[lo - a:hi - a] = s.support[lo:hi], s.stable[lo:hi], s.lvalid[lo:hi]
    sel = s.iv[(s.iv[:, F["end"]] > a - 10) & (s.iv[:, F["start"]] < a + n + 10)]
    return dict(support=sup, stable=st, lmask=m, boundary=boundary_targets(sel, a, n, sigma))


def anchor_frame(s, a_abs, b_abs):
    """Event frame A_i: head ground projection and head yaw at the clipped-interval midpoint (None if no pose)."""
    c = (a_abs + b_abs) // 2
    if c >= s.T or not s.pose_valid[c]:
        return None
    return s.head_pos[c].copy(), float(s.head_yaw[c])


def anchor_target(s, side, a_abs, b_abs, row):
    f = anchor_frame(s, a_abs, b_abs)
    if f is None:
        return None
    xy = to_local(np.array([row[F["x"]], row[F["y"]]]), f[1], f[0][:2])
    return np.array([xy[0], xy[1], wrap(row[F["yaw"]] - f[1])], np.float32)


def empty_intervals():
    return dict(iv_side=np.zeros(MAX_IV, np.int64), iv_a=np.zeros(MAX_IV, np.int64), iv_b=np.ones(MAX_IV, np.int64),
                iv_prev=np.full(MAX_IV, -1, np.int64),
                iv_tgt=np.zeros((MAX_IV, 3), np.float32), iv_mask=np.zeros(MAX_IV, bool),
                iv_tmask=np.zeros(MAX_IV, bool), iv_axy=np.zeros((MAX_IV, 3), np.float32),
                iv_ayaw=np.zeros(MAX_IV, np.float32), iv_frames=np.zeros((MAX_IV, K_RES), np.int64),
                iv_frames_valid=np.zeros((MAX_IV, K_RES), bool))


def window_intervals(s, a, n=N100, rng=None, jitter=2.0, min_overlap=20, frame_ok=None):
    from fmf.reconstruction.metrics import predecessor

    d = empty_intervals()
    selected = {}
    k = 0
    for ri, r in enumerate(s.iv):
        st, en = int(r[F["start"]]), int(r[F["end"]])
        lo, hi = max(st, a, 0), min(en, a + n, s.T)
        if hi - lo < min(min_overlap, en - st) or not np.isfinite(r[F["x"]]) or k >= MAX_IV:
            continue
        if rng is not None and jitter > 0:
            lo = int(np.clip(lo + round(rng.normal(0, jitter)), a, hi - 2))
            hi = int(np.clip(hi + round(rng.normal(0, jitter)), lo + 2, a + n))
        f = anchor_frame(s, lo, hi)
        if f is None:
            continue
        d["iv_side"][k], d["iv_a"][k], d["iv_b"][k] = int(r[F["side"]]), lo - a, hi - a
        d["iv_tgt"][k] = anchor_target(s, 0, lo, hi, r)
        d["iv_axy"][k], d["iv_ayaw"][k] = f
        d["iv_mask"][k] = True
        d["iv_tmask"][k] = not (int(r[F["flags"]]) & BAD_FP)
        if frame_ok is not None:
            d["iv_frames"][k], d["iv_frames_valid"][k] = residual_frames(lo - a, hi - a, frame_ok)
        selected[ri] = k
        k += 1
    # Choose predecessors on the full reference sequence before window/quality filtering.
    # Missing or unreliable intermediate intervals must never be bridged.
    for ri, ki in selected.items():
        if s.iv[ri, F["cens_start"]]:
            continue
        prev = predecessor(s.iv, ri)
        if prev in selected:
            kj = selected[prev]
            if d["iv_tmask"][ki] and d["iv_tmask"][kj]:
                d["iv_prev"][ki] = kj
    return d


class TrainWindows(torch.utils.data.Dataset):
    """Random chunks of `group` consecutive 4 s windows from one session, sampled uniformly over recorded time,
    with sensor dropout augmentation. Video modes return frame requests (mp4 indices); frames are decoded on the
    GPU by the training loop."""

    def __init__(self, sessions, stats, mode, n_items, imu_set="both", seed=0, jitter=2.0, augment=True,
                 p_view_drop=0.1, p_video_drop=0.05, p_pose_drop=0.1, p_plane_drop=0.3, pair="eye", group=1, yaw_sampling_fraction=0.0, yaw_sampling_strategy="balanced"):
        self.s, self.stats, self.mode, self.n, self.imu_set = sessions, stats, mode, n_items, imu_set
        self.seed, self.jitter, self.augment = seed, jitter, augment
        self.p_view, self.p_video, self.p_pose = p_view_drop, p_video_drop, p_pose_drop
        self.pair, self.group, self.p_plane = pair, group, p_plane_drop
        w = np.array([max(x.T - N100, 1) for x in sessions], np.float64)
        self.p = w / w.sum()
        self.yaw_sampling_fraction = yaw_sampling_fraction
        self.yaw_sampling_strategy = yaw_sampling_strategy
        self.yaw_events = []
        self.yaw_bins = []
        if yaw_sampling_fraction and yaw_sampling_strategy == "balanced":
            for si, session in enumerate(sessions):
                for row in session.iv:
                    if int(row[F["flags"]]) & BAD_FP or not np.isfinite(row[[F["x"], F["y"], F["yaw"]]]).all():
                        continue
                    lo, hi = max(0, int(row[F["start"]])), min(session.T, int(row[F["end"]]))
                    if hi <= lo:
                        continue
                    frame = anchor_frame(session, lo, hi)
                    if frame is None:
                        continue
                    angle = abs(np.rad2deg(wrap(row[F["yaw"]] - frame[1])))
                    self.yaw_events.append((si, (lo + hi) // 2))
                    self.yaw_bins.append(np.searchsorted([15., 30., 60.], angle, side="right"))
            if not self.yaw_events:
                raise ValueError("Yaw sampling requested but no reliable training yaw events exist")
            counts = np.bincount(self.yaw_bins, minlength=4)
            # Inverse-frequency weights, capped at 4x the most common event weight.
            weights = np.minimum(counts.max() / counts[np.asarray(self.yaw_bins)], 4.)
            self.yaw_probabilities = weights / weights.sum()
            self.yaw_cdf = np.cumsum(self.yaw_probabilities)
            self.yaw_cdf[-1] = 1.
        if uses_video(mode):
            prefetch_times([x.rec["session"] for x in sessions], pair)

    def __len__(self):
        return self.n

    def window(self, s, a, rng):
        pose_drop = None
        if self.augment and uses_geo(self.mode) and rng.random() < self.p_pose:
            ln = int(rng.integers(50, 200))
            st = int(rng.integers(0, N100 - ln))
            pose_drop = (st, st + ln)
        plane_drop = self.augment and rng.random() < self.p_plane  # VIO has no floor estimate yet
        d, pv = window_inputs(s, a, self.stats, self.mode, self.imu_set, pose_drop, plane_drop)
        d.update(window_labels(s, a))
        frame_ok = None
        if uses_video(self.mode):
            k0 = a * 3 // 20
            ids, img_valid = frame_request(s.rec["session"], k0, WIN_FRAMES, self.pair)
            img_valid &= ((k0 + np.arange(WIN_FRAMES)) / APP_HZ * 100 < s.T)[:, None]
            if self.augment:
                if rng.random() < self.p_video:
                    img_valid[:] = False
                else:
                    for v in range(img_valid.shape[1]):
                        if rng.random() < self.p_view:
                            img_valid[:, v] = False
            meta = visual_meta(s, a, pv, self.pair)
            d.update(meta, frame_ids=ids, img_valid=img_valid)
            add_visual_flags(d, img_valid)
            frame_ok = img_valid.any(1) & meta["cam_valid"]
        d.update(window_intervals(s, a, rng=rng, jitter=self.jitter, frame_ok=frame_ok))
        d.pop("app_age", None)
        return d

    def chunk(self, si, a0, rng):
        ws = [self.window(self.s[si], a0 + g * N100, rng) for g in range(self.group)]
        out = {k: np.stack([w[k] for w in ws]) for k in ws[0]}
        out["sess_idx"] = np.full(self.group, si, np.int64)
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}

    def yaw_chunk(self, rng):
        if self.yaw_sampling_strategy == "uniform":
            si = int(rng.choice(len(self.s), p=self.p))
            a0 = int(rng.integers(0, max(self.s[si].T - N100 * self.group, 1)))
            return si, ALIGN * (a0 // ALIGN)
        si, centre = self.yaw_events[int(np.searchsorted(self.yaw_cdf, rng.random(), side="right"))]
        # Keep the selected event away from chunk boundaries where possible.
        span = N100 * self.group
        a0 = int(np.clip(centre - span // 2, 0, max(self.s[si].T - span, 0)))
        return si, ALIGN * (a0 // ALIGN)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i))
        if self.yaw_sampling_fraction and rng.random() < self.yaw_sampling_fraction:
            si, a0 = self.yaw_chunk(rng)
            return self.chunk(si, a0, rng)
        si = int(rng.choice(len(self.s), p=self.p))
        a0 = ALIGN * (int(rng.integers(0, max(self.s[si].T - N100 * self.group, 1))) // ALIGN)
        return self.chunk(si, a0, rng)


class EpochChunks(TrainWindows):
    """Epoch mode: each epoch cuts every session into consecutive chunks of `group` windows on a grid shifted by a
    random offset, then shuffles all chunks, so the training set is covered once per epoch. Item i maps to
    (epoch, position) and depends only on (seed, i), so training can resume at any position.
    Optional yaw balancing appends extra chunks, retaining the original epoch population."""

    def __init__(self, sessions, stats, mode, epochs, multiple=1, **kw):
        super().__init__(sessions, stats, mode, 0, **kw)
        self.span = N100 * self.group
        n = sum(int(np.ceil((s.T + self.span / 2) / self.span)) for s in sessions)  # expected chunks per epoch
        self.base_per_epoch = max(multiple, n // multiple * multiple)
        self.per_epoch = self.base_per_epoch
        if self.yaw_sampling_fraction:
            self.per_epoch = int(np.ceil(self.base_per_epoch / (1 - self.yaw_sampling_fraction) / multiple)) * multiple
        self.n = epochs * self.per_epoch
        self._cache = (None, None)

    def epoch_items(self, e):
        rng = np.random.default_rng((self.seed, 7919, e))
        items = []
        for si, s in enumerate(self.s):
            off = ALIGN * int(rng.integers(0, self.span // ALIGN))
            items += [(si, a0) for a0 in range(-off, s.T, self.span)]
        order = rng.permutation(len(items))
        if len(order) < self.base_per_epoch:  # pad with random repeats (rare; chunk counts vary with the offsets)
            order = np.concatenate([order, rng.choice(len(items), self.base_per_epoch - len(order))])
        base = [items[k] for k in order[:self.base_per_epoch]]
        extras = [self.yaw_chunk(rng) for _ in range(self.per_epoch - self.base_per_epoch)]
        combined = base + extras
        if extras:
            combined = [combined[k] for k in rng.permutation(len(combined))]
        return combined

    def __getitem__(self, i):
        e, p = divmod(i, self.per_epoch)
        if self._cache[0] != e:
            self._cache = (e, self.epoch_items(e))
        si, a0 = self._cache[1][p]
        return self.chunk(si, a0, np.random.default_rng((self.seed, i)))


class ResumeSampler(torch.utils.data.Sampler):
    """Sequential indices from `start`; datasets are deterministic per index, so resuming replays the same data."""

    def __init__(self, n, start=0, rank=0, world_size=1):
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        self.n, self.start = n, start
        self.rank, self.world_size = rank, world_size

    def __iter__(self):
        return iter(range(self.start + self.rank, self.n, self.world_size))

    def __len__(self):
        return max(0, (self.n - self.start - self.rank + self.world_size - 1) // self.world_size)


def flatten_group(b):
    """(B, G, ...) -> (B*G, ...)."""
    return {k: v.flatten(0, 1) for k, v in b.items()}
