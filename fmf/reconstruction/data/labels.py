"""A1: automatic support / stable-plant / footprint labels from sole markers (mocap only, never an input)."""
import numpy as np

from fmf.reconstruction.common import (FEET, LABEL_HZ, SOLE_MARKERS, drop_short_runs, fill_short_gaps,
                                       interp_valid, runs, wrap)

# Thresholds are heuristics to audit in A2 (tune on train actors only).
DEFAULTS = dict(
    h_on=0.020,        # m above per-marker baseline to enter contact
    h_off=0.040,       # m to leave contact
    v_on=0.15,         # m/s
    v_off=0.30,
    v_stable=0.08,     # max horizontal sole speed in stable plant
    marker_min=4,      # frames (40 ms) persistence for marker contact
    marker_gap=3,
    support_min=8,     # 80 ms
    support_gap=3,     # 30 ms
    baseline_v=0.05,   # slow samples used for the baseline height
    baseline_pct=2.0,
    slide_m=0.03,
    pivot_rad=np.deg2rad(15.0),
    heel_mode="speed",  # "vertical": heel gated by |vz| and a loose horizontal cap (heel strikes while rolling)
    v_vert_on=0.10,
    v_vert_off=0.25,
    v_horiz_max=0.35,  # 0.8 merged 4-10% of steps; 0.35 merges <1% and shifts P touchdowns by -50 ms (matches A4)
)
# v2: heel touchdown no longer waits for 3D speed < v_on (A2/A4 showed late touchdowns)
VERSIONS = dict(v1={}, v2=dict(heel_mode="vertical"))

FLAG_NO_STABLE, FLAG_SLIDE, FLAG_PIVOT = 1, 2, 4
INTERVAL_FIELDS = ("side", "start", "end", "cens_start", "cens_end", "x", "y", "yaw", "n_stable", "flags")


def _speed(p, hz, horizontal=False):
    """Central-difference speed over +-2 frames; NaN-safe."""
    q = p[..., :2] if horizontal else p
    v = np.full(p.shape[:-1], np.nan)
    v[2:-2] = np.linalg.norm(q[4:] - q[:-4], axis=-1) * hz / 4
    return v


def _hysteresis(strict, loose):
    """Contact starts at the first strict frame of a loose run and lasts until the run ends."""
    out = np.zeros_like(loose)
    for s, e in runs(loose):
        k = np.flatnonzero(strict[s:e])
        if len(k):
            out[s + k[0]:e] = True
    return out


def marker_contact(z, v, valid, cfg, vz=None, vh=None):
    ok = valid & np.isfinite(z) & np.isfinite(v)
    slow = ok & (v < cfg["baseline_v"])
    ref = z[slow] if slow.sum() > 50 else z[ok]
    if len(ref) == 0:
        return np.zeros_like(ok), np.nan
    base = np.percentile(ref, cfg["baseline_pct"])
    h = z - base
    with np.errstate(invalid="ignore"):
        if vz is None:
            strict = ok & (h < cfg["h_on"]) & (v < cfg["v_on"])
            loose = ok & (h < cfg["h_off"]) & (v < cfg["v_off"])
        else:
            cap = vh < cfg["v_horiz_max"]
            strict = ok & (h < cfg["h_on"]) & (vz < cfg["v_vert_on"]) & cap
            loose = ok & (h < cfg["h_off"]) & (vz < cfg["v_vert_off"]) & cap
    c = _hysteresis(strict, loose)
    c = fill_short_gaps(c, cfg["marker_gap"]) & ok
    return drop_short_runs(c, cfg["marker_min"]), base


def compute_labels(mocap, duration, cfg=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    hz = LABEL_HZ
    t = np.arange(int(np.floor(duration * hz)) + 1) / hz
    names = list(mocap["marker_names"])
    mvalid = mocap["valid"].astype(bool)
    T = len(t)
    out = {k: np.zeros((T, 2), bool) for k in ("support", "stable", "heel", "fore", "valid")}
    base = np.full((2, 4), np.nan, np.float32)
    origin = np.full((T, 2, 2), np.nan, np.float32)
    heading = np.full((T, 2), np.nan, np.float32)
    rows = []
    for f, side in enumerate(FEET):
        P, V = [], []
        for m in SOLE_MARKERS:
            x, ok = interp_valid(mocap["t"], mocap["markers_m"][:, names.index(side + m)], mvalid, t, 0.05)
            P.append(x)
            V.append(ok)
        P = np.stack(P, 1)  # T, 4, 3
        valid = np.all(V, 0)
        sp3 = _speed(P, hz)
        sph = _speed(P, hz, horizontal=True)
        vz = np.full(sp3.shape, np.nan)
        vz[2:-2] = np.abs(P[4:, :, 2] - P[:-4, :, 2]) * hz / 4
        cm = []
        for k in range(4):
            vert = k == 0 and cfg["heel_mode"] == "vertical"
            c, base[f, k] = marker_contact(P[:, k, 2], sp3[:, k], valid, cfg,
                                           *((vz[:, k], sph[:, k]) if vert else ()))
            cm.append(c)
        heel, fore = cm[0], cm[1] | cm[2] | cm[3]
        sup = fill_short_gaps(heel | fore, cfg["support_gap"]) & valid
        sup = drop_short_runs(sup, cfg["support_min"])
        with np.errstate(invalid="ignore"):
            vmax = np.where(np.isfinite(sph).all(1), sph.max(1), np.inf)
        stable = sup & heel & fore & (vmax < cfg["v_stable"])
        o = 0.5 * (P[:, 0, :2] + P[:, 3, :2])
        d = P[:, 3, :2] - P[:, 0, :2]
        yaw = np.arctan2(d[:, 1], d[:, 0])
        out["support"][:, f], out["stable"][:, f] = sup, stable
        out["heel"][:, f], out["fore"][:, f], out["valid"][:, f] = heel, fore, valid
        origin[:, f], heading[:, f] = o, yaw
        for s, e in runs(sup):
            idx = np.arange(s, e)
            st = idx[stable[s:e]]
            flags = 0
            if len(st) < 3:
                flags |= FLAG_NO_STABLE
                st = idx[np.argsort(vmax[s:e])[:max(3, int(0.3 * (e - s)))]]
            st = st[np.isfinite(o[st]).all(1) & np.isfinite(yaw[st])]
            if len(st) == 0:
                x = y = yy = np.nan
            else:
                x, y = np.median(o[st], 0)
                yy = np.arctan2(np.sin(yaw[st]).mean(), np.cos(yaw[st]).mean())
                if np.max(np.linalg.norm(o[st] - [x, y], axis=1)) > cfg["slide_m"]:
                    flags |= FLAG_SLIDE
                if np.max(np.abs(wrap(yaw[st] - yy))) > cfg["pivot_rad"]:
                    flags |= FLAG_PIVOT
            cs = s == 0 or not valid[s - 1]
            ce = e == T or not valid[e]
            rows.append((f, s, e, cs, ce, x, y, yy, int(stable[s:e].sum()), flags))
    rows.sort(key=lambda r: (r[1], r[0]))
    iv = np.array(rows, np.float64).reshape(-1, len(INTERVAL_FIELDS))
    return dict(t=t, intervals=iv, sole_baseline_m=base, foot_origin=origin, foot_yaw=heading, **out)
