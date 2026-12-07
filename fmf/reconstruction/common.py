"""Shared paths, constants and small numeric helpers."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repository root
DATA = Path(os.environ.get("FMF_DATA", ROOT / "data" / "dataset"))  # dataset release root
CACHE = Path(os.environ.get("FMF_CACHE", ROOT / "data" / "cache"))  # prepared observations, labels, targets
CHECKPOINTS = Path(os.environ.get("FMF_CHECKPOINTS", ROOT / "checkpoints"))
RUNS = Path(os.environ.get("FMF_RUNS", ROOT / "runs"))
LABEL_VERSION = os.environ.get("FMF_VERSION", "v2")

LABEL_HZ = 100
IMU_HZ = 200
FEET = ("L", "R")
SOLE_MARKERS = ("Heel", "MT1", "MT5", "Toe")


def cache_dir(version=LABEL_VERSION):
    return CACHE / version


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def runs(mask):
    """[start, end) index pairs of True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(np.diff(m.astype(np.int8)))
    return d.reshape(-1, 2)


def fill_short_gaps(mask, max_len):
    out = mask.copy()
    for s, e in runs(~mask):
        if s > 0 and e < len(mask) and e - s <= max_len:
            out[s:e] = True
    return out


def drop_short_runs(mask, min_len):
    out = mask.copy()
    for s, e in runs(mask):
        if e - s < min_len:
            out[s:e] = False
    return out


def interp_valid(t_src, x_src, valid_src, t_dst, max_gap):
    """Linear interpolation that never bridges invalid samples or gaps > max_gap seconds."""
    x_src = np.asarray(x_src, np.float64).reshape(len(t_src), -1)
    ok = np.asarray(valid_src, bool) & np.isfinite(x_src).all(1)
    ts, xs = t_src[ok], x_src[ok]
    out = np.full((len(t_dst), x_src.shape[1]), np.nan)
    if len(ts) < 2:
        return out, np.zeros(len(t_dst), bool)
    j = np.clip(np.searchsorted(ts, t_dst), 1, len(ts) - 1)
    t0, t1 = ts[j - 1], ts[j]
    w = ((t_dst - t0) / np.maximum(t1 - t0, 1e-9))[:, None]
    good = (t_dst >= ts[0]) & (t_dst <= ts[-1]) & (t1 - t0 <= max_gap)
    out[good] = ((1 - w) * xs[j - 1] + w * xs[j])[good]
    return out, good


def yaw_rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def to_local(xy, yaw_ref, xy_ref):
    """World XY into a frame at xy_ref with heading yaw_ref."""
    d = np.asarray(xy) - np.asarray(xy_ref)
    c, s = np.cos(yaw_ref), np.sin(yaw_ref)
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def to_world(xy_local, yaw_ref, xy_ref):
    c, s = np.cos(yaw_ref), np.sin(yaw_ref)
    x, y = xy_local[..., 0], xy_local[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], -1) + np.asarray(xy_ref)
