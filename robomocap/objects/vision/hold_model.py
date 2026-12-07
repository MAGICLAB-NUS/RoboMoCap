"""Per-hand "holding an object" model from body mocap only (works in sessions without object markers).

Features (per hand, per 30 Hz frame, Nokov raw frame Y-up metres; the right hand is mirrored into the left so one
model serves both): hand position in the pelvis frame (forward, lateral, up), height above the floor, hand speed
in the world and relative to the pelvis, pelvis speed, elbow angle, palm normal in the pelvis frame, distance to
and height difference from the other hand, SMPL-X finger flexion; plus means / spreads over 0.5 s and 1.5 s windows.

Labels (sessions with object rigid bodies, mocap_objects_clean.npz): a hand holds an object during one of the
object's moves if, in the object's own frame, the hand stays put (spread of its position < LABEL_STD_M) and lies
within LABEL_DIST_M + the object's marker spread of the rigid-body origin (the origin is not the object centre).
Objects moved with no hand close (pushed with a foot, slid) give no label.

Intervals: per-frame probabilities -> median filter, hysteresis (on/off), minimum duration, short gaps merged.

Run as a script to write a session's per-hand probabilities (track_carries.py calls it in a subprocess: the
classifier's OpenMP runtime must not share a process with PyTorch / TensorRT, which hung the tracker):
    python object_tracking/hold_model.py <processed_session_dir> --out <file.npz>
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

FPS = 30.0
MODEL = Path(__file__).resolve().parent / "models" / "hold_classifier.joblib"  # analysis/train_hold_classifier.py
LABEL_DIST_M, LABEL_STD_M = 0.25, 0.07
SIDES = {"L": ("LHandIn", "LHandOut", "LWristIn", "LWristOut", "LElbow", "LShoulderFront"),
         "R": ("RHandIn", "RHandOut", "RWristIn", "RWristOut", "RElbow", "RShoulderFront")}
WAIST = ("WaistLFront", "WaistRFront", "WaistLBack", "WaistRBack")
FEET = ("LToe", "RToe", "LHeel", "RHeel")


def _nanmean(X, names, cols):
    return np.nanmean(X[:, [names.index(c) for c in cols]], axis=1)


class Body:
    """Mocap markers resampled to FPS with a per-frame pelvis frame (x forward, y up, z = x cross y)."""

    def __init__(self, session: Path):
        from mocap_fill import markers
        t0, self.names, X, _ = markers(session)         # hand / wrist gaps filled from smplx.npz
        self.t = np.arange(t0[0], t0[-1], 1 / FPS)
        k = np.clip(np.searchsorted(t0, self.t), 0, len(t0) - 1)
        self.X = X[k] / 1000.0
        self.k120 = k
        n = self.names
        self.pel = _nanmean(self.X, n, WAIST)
        fwd = _nanmean(self.X, n, WAIST[:2]) - _nanmean(self.X, n, WAIST[2:])
        fwd[:, 1] = 0
        self.fwd = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
        self.lat = np.cross(self.fwd, np.array([0.0, 1.0, 0.0]))       # points to the person's right
        feet = self.X[:, [n.index(c) for c in FEET if c in n]]
        self.floor = float(np.nanpercentile(feet[..., 1], 2)) if feet.size else 0.0
        self.fingers = None
        sm = session / "smplx.npz"
        if sm.is_file():
            s = np.load(sm, allow_pickle=True)
            ks = np.clip(np.searchsorted(s["t"], self.t), 0, len(s["t"]) - 1)
            self.fingers = {"L": np.abs(s["left_hand_pose"][ks]).reshape(len(ks), -1).mean(1),
                            "R": np.abs(s["right_hand_pose"][ks]).reshape(len(ks), -1).mean(1)}

    def hand(self, side):
        return _nanmean(self.X, self.names, SIDES[side][:2])

    def body_frame(self, v):
        """World vectors (n, 3) -> (forward, lateral right, up)."""
        return np.c_[(v * self.fwd).sum(1), (v * self.lat).sum(1), v[:, 1]]


def _speed(p):
    v = np.r_[np.zeros((1, 3)), np.diff(p, axis=0)] * FPS
    return np.linalg.norm(v, axis=1), v


def features(body: Body, side: str) -> np.ndarray:
    n, X = body.names, body.X
    hi, ho, wi, wo, el, sh = (X[:, n.index(c)] for c in SIDES[side])
    other = "R" if side == "L" else "L"
    h, ho_ = body.hand(side), body.hand(other)
    rel = body.body_frame(h - body.pel)
    mirror = -1.0 if side == "R" else 1.0                               # right hand mirrored to the left
    rel[:, 1] *= mirror
    sp, v = _speed(h)
    psp, pv = _speed(body.pel)
    rel_sp = np.linalg.norm(v - pv, axis=1)
    w = (wi + wo) / 2
    a, b = sh - el, w - el
    elbow = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1)))
    palm = np.cross(ho - hi, w - (hi + ho) / 2)
    palm = body.body_frame(palm / np.linalg.norm(palm, axis=1, keepdims=True))
    palm[:, 1] *= mirror
    sep = np.linalg.norm(h - ho_, axis=1)
    dh = h[:, 1] - ho_[:, 1]
    fing = body.fingers[side] if body.fingers is not None else np.full(len(h), np.nan)
    base = np.c_[rel, h[:, 1] - body.floor, sp, rel_sp, psp, elbow, palm, sep, dh, fing]
    out = [base]
    for win in (0.5, 1.5):
        k = int(win * FPS) | 1
        f = np.nan_to_num(base)
        mu = uniform_filter1d(f, k, axis=0)
        sd = np.sqrt(np.maximum(uniform_filter1d(f * f, k, axis=0) - mu * mu, 0))
        out += [mu, sd]
    F = np.concatenate(out, 1)
    F[~np.isfinite(h).all(1)] = np.nan
    return F


def labels(body: Body, clean: Path, moves_fn) -> dict:
    """Per-hand 0/1 hold labels on body.t from mocap_objects_clean.npz (canonical -> Nokov raw via meta.json)."""
    import json
    S = clean.parent
    C = np.array(json.loads((S / "meta.json").read_text())["canonical"]["T_canon_nokov_mm"], float)
    Ci = np.linalg.inv(np.r_[np.c_[C[:3, :3] * 1000.0, C[:3, 3]], [[0, 0, 0, 1]]])
    z = np.load(clean)
    y = {s: np.zeros(len(body.t), np.int8) for s in SIDES}
    hands = {s: body.hand(s) for s in SIDES}
    for i in range(len(z["names"])):
        k = np.clip(np.searchsorted(z["t"], body.t), 0, len(z["t"]) - 1)
        T = z["T_world_rb"][i][k].astype(float)
        p = T[:, :3, 3] @ Ci[:3, :3].T + Ci[:3, 3]
        Rn = np.einsum("ij,njk->nik", Ci[:3, :3], T[:, :3, :3])              # rigid body -> Nokov raw
        tpl = z["template_mm"][i]
        tpl = tpl[np.isfinite(tpl).all(1)] / 1000.0
        size = float(np.linalg.norm(tpl[:, None] - tpl[None], axis=2).max()) if len(tpl) > 1 else 0.3
        for t0, t1 in moves_fn(z, i):
            sel = (body.t >= t0) & (body.t <= t1)
            for s in SIDES:
                rel = np.einsum("nji,nj->ni", Rn[sel], hands[s][sel] - p[sel])  # hand in the object frame
                rel = rel[np.isfinite(rel).all(1)]
                if len(rel) > 5 and np.median(np.linalg.norm(rel, axis=1)) < LABEL_DIST_M + size \
                        and np.sqrt(np.trace(np.cov(rel.T))) < LABEL_STD_M:
                    y[s][sel] = 1
    return y


def predict(session: Path) -> dict:
    """Per-hand holding probabilities on the FPS timeline, plus the model's interval settings."""
    import joblib
    mdl = joblib.load(MODEL)
    body = Body(session)
    out = dict(t=body.t, **{f"interval_{k}": v for k, v in mdl["intervals"].items()})
    for side in SIDES:
        F = features(body, side)
        p = mdl["model"].predict_proba(F)[:, 1]          # NaN features are handled by the model
        p[np.isnan(F).all(1)] = 0                          # hand not tracked: not holding
        out["p_" + side] = p
    return out


def intervals(prob, t, on=0.6, off=0.4, min_s=1.0, gap_s=0.5, smooth_s=0.5):
    """Hold intervals (s) from per-frame probabilities."""
    p = median_filter(np.nan_to_num(prob), size=int(smooth_s * FPS) | 1)
    state, inside = np.zeros(len(p), bool), False
    for i, x in enumerate(p):
        inside = x > on or (inside and x > off)
        state[i] = inside
    e = np.flatnonzero(np.diff(np.r_[0, state.astype(int), 0]))
    rs = []
    for a, b in zip(e[::2], e[1::2]):
        if rs and t[a] - t[rs[-1][1]] < gap_s:
            rs[-1][1] = b - 1
        else:
            rs.append([a, b - 1])
    return [(float(t[a]), float(t[b])) for a, b in rs if t[b] - t[a] >= min_s]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    np.savez(a.out, **predict(a.session))
