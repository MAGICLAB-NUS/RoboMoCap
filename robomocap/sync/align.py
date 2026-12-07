"""Rig-to-mocap clock alignment from head-gyro vs Tracker0 angular speed, and camera timing."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from ..fit.attach import quat_to_matrix
from ..io.sensors import CLIP_RAD_S
from ..io.video import ffprobe_json, video_motion, video_pts

CORR_FAIL = 0.30
WIN_S, WIN_STEP_S, WIN_SEARCH_S, WIN_MIN_CORR = 20.0, 10.0, 0.15, 0.50
DRIFT_WARN_MS = 3.0                       # accumulated over the take
VIDEO_SYNC_MIN_CORR = 0.5
VIDEO_SYNC_AFTER_GAP_S = 40.0


def z(t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    o = np.interp(grid, t, v)
    return (o - o.mean()) / (o.std() + 1e-9)


def tracker_angular_speed(seg) -> tuple[np.ndarray, np.ndarray]:
    """(t, speed), t from mocap frame 0 (frame index, not the Timestamp column)."""
    rot = quat_to_matrix(seg.quaternions[:, 0])
    ok = seg.valid & np.isfinite(rot[:, 0, 0])
    dt = 1.0 / seg.rate
    d_rot = (rot[2:] - rot[:-2]) / (2 * dt)
    skew = np.einsum("fki,fkj->fij", rot[1:-1], d_rot)
    omega = np.stack([skew[:, 2, 1] - skew[:, 1, 2],
                      skew[:, 0, 2] - skew[:, 2, 0],
                      skew[:, 1, 0] - skew[:, 0, 1]], axis=1) / 2
    speed = np.linalg.norm(omega, axis=1)
    good = ok[:-2] & ok[1:-1] & ok[2:] & (speed < 14.0)
    idx = np.arange(1, len(rot) - 1)[good]
    return idx / seg.rate, np.clip(speed[good], 0, CLIP_RAD_S)


def best_lag(ta: np.ndarray, va: np.ndarray, tb: np.ndarray, vb: np.ndarray,
             search_s: float, fs: float = 200.0) -> tuple[float, float]:
    """d maximising corr(a(t), b(t + d)) over |d| <= search_s, parabolic sub-sample peak."""
    lo, hi = max(ta[0], tb[0] + search_s), min(ta[-1], tb[-1] - search_s)
    if hi - lo < 5:
        return float("nan"), float("nan")
    g = np.arange(lo, hi, 1 / fs)
    a = z(ta, va, g)
    offs = np.arange(-search_s, search_s + 1e-9, 1 / fs)
    c = np.array([np.dot(a, z(tb, vb, g + o)) / len(g) for o in offs])
    k = int(np.argmax(c))
    frac = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        frac = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
    return float(offs[k] + frac / fs), float(c[k])


def windowed_drift(t_i, w_i, t_m, w_m, lag0: float, span: float) -> dict:
    """Local lag per window around lag0; linear fit gives the relative clock rate."""
    fs = 200.0
    offs = np.arange(-WIN_SEARCH_S, WIN_SEARCH_S + 1e-9, 1 / fs)
    centres, lags, peaks = [], [], []
    start = 0.0
    while start + WIN_S <= span:
        g = np.arange(start, start + WIN_S, 1 / fs)
        cover = np.mean(np.diff(np.searchsorted(t_m, g + lag0 + np.array([[-0.05], [0.05]])), axis=0) > 0)
        if cover > 0.8:
            a = z(t_i, w_i, g)
            c = np.array([np.dot(a, z(t_m, w_m, g + lag0 + o)) / len(g) for o in offs])
            k = int(np.argmax(c))
            if 0 < k < len(c) - 1 and c[k] >= WIN_MIN_CORR:
                den = c[k - 1] - 2 * c[k] + c[k + 1]
                frac = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
                centres.append(start + WIN_S / 2)
                lags.append(lag0 + (k + frac) / fs - WIN_SEARCH_S)
                peaks.append(float(c[k]))
        start += WIN_STEP_S
    out = {"n_windows": len(centres), "window_corr_median": float(np.median(peaks)) if peaks else None}
    if len(centres) >= 3:
        x, y = np.array(centres), np.array(lags)
        A = np.vstack([x, np.ones_like(x)]).T
        (slope, icpt), *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - (slope * x + icpt)
        dof = max(len(x) - 2, 1)
        se = float(np.sqrt((resid @ resid) / dof / np.sum((x - x.mean()) ** 2))) if len(x) > 2 else float("nan")
        out.update(drift_ppm=float(slope * 1e6), drift_se_ppm=se * 1e6,
                   drift_ms_over_take=float(slope * span * 1000),
                   lag_scatter_ms=float(np.std(resid) * 1000),
                   lag_range_ms=float((y.max() - y.min()) * 1000))
    return out


def estimate_alignment(t_i: np.ndarray, w_i: np.ndarray, tk) -> dict:
    """Map rig-relative time to mocap-relative time: mocap = rig + offset + rate * rig."""
    t_m, w_m = tracker_angular_speed(tk)
    span = min(t_i[-1], t_m[-1])
    grid = np.arange(0, span, 1 / 200.0)
    corr = np.correlate(z(t_m, w_m, grid), z(t_i, w_i, grid), mode="full") / len(grid)
    lags = (np.arange(len(corr)) - (len(grid) - 1)) / 200.0
    keep = np.abs(lags) <= 6.0
    k = int(np.argmax(corr[keep]))
    lag0, peak = float(lags[keep][k]), float(corr[keep][k])
    out = {"global_lag_s": lag0, "peak_corr": peak, "offset_s": lag0, "rate": 0.0, "model": "offset (global)"}
    if peak < CORR_FAIL:
        return out
    wd = windowed_drift(t_i, w_i, t_m, w_m, lag0, span)
    out["windows"] = wd
    if wd["n_windows"] >= 3:
        # Refit the windows here to get the intercept (windowed_drift keeps slope only).
        fs = 200.0
        offs = np.arange(-WIN_SEARCH_S, WIN_SEARCH_S + 1e-9, 1 / fs)
        centres, lags_w = [], []
        start = 0.0
        while start + WIN_S <= span:
            g = np.arange(start, start + WIN_S, 1 / fs)
            a = z(t_i, w_i, g)
            c = np.array([np.dot(a, z(t_m, w_m, g + lag0 + o)) / len(g) for o in offs])
            j = int(np.argmax(c))
            if 0 < j < len(c) - 1 and c[j] >= WIN_MIN_CORR:
                den = c[j - 1] - 2 * c[j] + c[j + 1]
                frac = 0.5 * (c[j - 1] - c[j + 1]) / den if den != 0 else 0.0
                centres.append(start + WIN_S / 2)
                lags_w.append(lag0 + (j + frac) / fs - WIN_SEARCH_S)
            start += WIN_STEP_S
        x, y = np.array(centres), np.array(lags_w)
        drift_ms = wd["drift_ms_over_take"]
        se_ms = wd["drift_se_ppm"] * span / 1000
        if abs(drift_ms) > DRIFT_WARN_MS and abs(drift_ms) > 3 * se_ms:
            slope, icpt = np.polyfit(x, y, 1)
            out.update(offset_s=float(icpt), rate=float(slope), model="offset + rate (windowed fit)")
        else:
            out.update(offset_s=float(np.median(y)), model="offset (median of windows)")
    return out


def smoothed_rotations(body, sigma: float):
    """Copy of ``body`` with sign-continuous, Gaussian-smoothed quaternions (unsolved frames stay zero)."""
    from scipy.ndimage import gaussian_filter1d

    q = body.quaternions.astype(float).copy()
    for k in range(q.shape[1]):
        qk = q[:, k]
        good = np.isfinite(qk).all(1) & (np.linalg.norm(qk, axis=1) > 0.5)
        if good.sum() < 2:
            continue
        idx = np.flatnonzero(good)
        flip = np.einsum("ij,ij->i", qk[idx[1:]], qk[idx[:-1]]) < 0
        sign = np.ones(len(idx))
        sign[1:] = np.where(np.cumsum(flip) % 2, -1.0, 1.0)
        qk[idx] *= sign[:, None]
        filled = np.stack([np.interp(np.arange(len(qk)), idx, qk[idx, c]) for c in range(4)], axis=1)
        sm = gaussian_filter1d(filled, sigma, axis=0)
        sm /= np.linalg.norm(sm, axis=1, keepdims=True)
        sm[~good] = 0.0
        q[:, k] = sm
    return dataclasses.replace(body, quaternions=q.astype(body.quaternions.dtype))


def video_frame_times(path: Path, gyro: tuple | None, timeshift: float | None) -> dict | None:
    """Device-clock time of every frame: start tag + PTS (or nominal fps where a PTS gap is a timestamp artefact)."""
    info = ffprobe_json(path, "-select_streams", "v:0", "-show_entries",
                        "stream=r_frame_rate,nb_frames:format_tags=comment")
    if not info or "_error" in info or not info.get("streams"):
        return None
    tag = (info.get("format", {}).get("tags") or {}).get("comment")
    if not tag or not str(tag).isdigit():
        return None
    num, den = (info["streams"][0].get("r_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den)
    start = int(tag) / 1e6
    pts = video_pts(path)
    if pts is None or pts.size < 2:
        return None
    nominal = pts[0] + np.arange(pts.size) / fps
    gaps = np.flatnonzero(np.diff(pts) > 1.5 / fps)
    rec = {"fps": fps, "start_device_s": start, "frames": int(pts.size), "pts_gaps": int(gaps.size),
           "timing": "pts", "timeshift_cam_imu_s": timeshift}
    shift = timeshift or 0.0
    if gaps.size and gyro is not None:
        # Test both hypotheses after the first gap: a real drop keeps PTS right, an artefact makes nominal right.
        tg, wn = gyro
        ss = float(pts[gaps[0] + 1]) + 1.0
        dur = min(VIDEO_SYNC_AFTER_GAP_S, float(pts[-1] - ss))
        res = {}
        for name, times in (("pts", pts), ("nominal", nominal)):
            vm = video_motion(path, pts, start, ss, dur, times=times) if dur > 10 else None
            if vm is not None:
                d, c = best_lag(vm[0], vm[1], tg, wn, 0.15)
                res[name] = {"offset_ms": round(d * 1000, 1), "corr": round(c, 3), "err_ms": round(abs(d - shift) * 1000, 1)}
        rec["gap_test"] = res
        if len(res) == 2 and res["nominal"]["corr"] >= VIDEO_SYNC_MIN_CORR:
            rec["timing"] = "nominal" if res["nominal"]["err_ms"] < res["pts"]["err_ms"] else "pts"
        else:
            rec["timing"] = "pts (gap undecided)"
    times = nominal if rec["timing"] == "nominal" else pts
    rec["t_device"] = start + times + shift
    return rec
