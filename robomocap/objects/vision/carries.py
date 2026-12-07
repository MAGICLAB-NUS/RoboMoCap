"""Carries from the mocap hands (no vision): hand pair, per-hand holding classifier and two-hand gate.

Used by track_carries.py (vision tracking) and robomocap.export.objects (held_by labels).
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import median_filter

HAND = {"L": ("LHandIn", "LHandOut"), "R": ("RHandIn", "RHandOut"),
        "LW": ("LWristIn", "LWristOut"), "RW": ("RWristIn", "RWristOut")}
WAIST = ("WaistLFront", "WaistRFront", "WaistLBack", "WaistRBack")


class Hands:
    def __init__(self, session: Path):
        from mocap_fill import markers
        self.t, names, X, _ = markers(session)          # hand / wrist gaps filled from smplx.npz
        X = X / 1000.0
        self.p = {k: np.nanmean(X[:, [names.index(n) for n in v]], axis=1) for k, v in HAND.items()}
        self.inout = {s: (X[:, names.index(HAND[s][0])], X[:, names.index(HAND[s][1])]) for s in ("L", "R")}
        self.session = session
        self.sep = np.linalg.norm(self.p["L"] - self.p["R"], axis=1)
        # Hand midpoint relative to the pelvis: forward (waist back -> front, horizontal) and up (Nokov Y-up).
        w = lambda *v: np.nanmean(X[:, [names.index(n) for n in v]], axis=1)
        self.front = self.up = None
        if all(n in names for n in WAIST):
            pel = w(*WAIST)
            fwd = w("WaistLFront", "WaistRFront") - w("WaistLBack", "WaistRBack")
            fwd[:, 1] = 0
            fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
            rel = (self.p["L"] + self.p["R"]) / 2 - pel
            self.front, self.up = np.einsum("ij,ij->i", rel, fwd), rel[:, 1]

    def at(self, t):
        k = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
        return {n: v[k] for n, v in self.p.items()}

    def point(self, t, grip="both"):
        """Where the object is held: hand midpoint for a two-handed grip, else that hand."""
        h = self.at(t)
        return (h["L"] + h["R"]) / 2 if grip == "both" else h[grip]

    def frame(self, t, grip="both"):
        """Rigid frame of the grip. Both hands: x left->right hand, y wrists->hands. One hand: x hand In->Out,
        y wrist->hand (the object moves rigidly with it while held)."""
        h = self.at(t)
        if grip == "both":
            keys, o = ("L", "R", "LW", "RW"), None
        else:
            keys = (grip, grip + "W")
        if not all(np.isfinite(h[k]).all() for k in keys):
            return None
        if grip == "both":
            o = (h["L"] + h["R"]) / 2
            x = h["R"] - h["L"]
            y = o - (h["LW"] + h["RW"]) / 2
        else:
            k120 = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
            hin, hout = self.inout[grip][0][k120], self.inout[grip][1][k120]
            if not (np.isfinite(hin).all() and np.isfinite(hout).all()):
                return None
            o, x, y = h[grip], hout - hin, h[grip] - h[grip + "W"]
        x = x / np.linalg.norm(x)
        y = y - x * (x @ y)
        y /= np.linalg.norm(y)
        T = np.eye(4)
        T[:3, :3] = np.c_[x, y, np.cross(x, y)]
        T[:3, 3] = o
        return T

    def carries(self, sep_max, min_s, gap_s, min_front=None, min_up=None, sep_exit=None):
        """Carry intervals (s). Hysteresis: a carry starts below sep_max and ends only above sep_exit (a wider
        grip mid-carry is not a put-down); sep_exit None = sep_max."""
        rate = 1.0 / np.median(np.diff(self.t))
        k = int(0.25 * rate) | 1
        s = median_filter(np.nan_to_num(self.sep, nan=9.0), size=k)
        on = s < sep_max
        if sep_exit is not None and sep_exit > sep_max:
            hold, inside = s < sep_exit, False
            for i in range(len(on)):
                inside = on[i] or (inside and hold[i])
                on[i] = inside
        if min_front is not None and self.front is not None:
            on &= median_filter(np.nan_to_num(self.front, nan=-9.0), size=k) > min_front
            on &= median_filter(np.nan_to_num(self.up, nan=-9.0), size=k) > min_up
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        runs = [[a, b - 1] for a, b in zip(edges[::2], edges[1::2])]
        merged = []
        for r in runs:
            if merged and self.t[r[0]] - self.t[merged[-1][1]] < gap_s:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        return [(float(self.t[a]), float(self.t[b])) for a, b in merged if self.t[b] - self.t[a] >= min_s]


def model_carries(hands, sep_max, sep_margin=0.15, overlap_frac=0.5, gate=None, probs=None, hold=None):
    """Carries from the per-hand holding classifier (hold_model.py): [(t0, t1, grip)], grip both / L / R.
    Overlapping left and right holds with the hands at most sep_max + sep_margin apart are one two-handed carry.
    gate: two-hand gate carries [(t0, t1)] added as two-handed carries; classifier holds overlapping one are merged
    into it. probs: {side: (t, p)} instead of running the model (held-out probabilities for evaluation).
    hold: overrides of the model's interval settings (on, off, min_s)."""
    import subprocess
    import sys
    import tempfile
    import hold_model as HM
    with tempfile.TemporaryDirectory() as d:          # classifier in its own process (OpenMP vs PyTorch / TensorRT)
        f = Path(d) / "hold.npz"
        subprocess.run([sys.executable, str(Path(HM.__file__)), str(hands.session), "--out", str(f)], check=True)
        z = dict(np.load(f))
    settings = {k.removeprefix("interval_"): float(v) for k, v in z.items() if k.startswith("interval_")} | (hold or {})
    if probs is None:
        probs = {side: (z["t"], z["p_" + side]) for side in HM.SIDES}
    iv = {side: HM.intervals(p, t, **settings) for side, (t, p) in probs.items()}
    used_l, used_r, out = set(), set(), []
    for i, (a0, a1) in enumerate(iv["L"]):
        for j, (b0, b1) in enumerate(iv["R"]):
            ov = min(a1, b1) - max(a0, b0)
            if j in used_r or ov <= overlap_frac * min(a1 - a0, b1 - b0):
                continue
            sel = (hands.t >= max(a0, b0)) & (hands.t <= min(a1, b1))
            if np.nanmedian(hands.sep[sel]) <= sep_max + sep_margin:
                out.append((min(a0, b0), max(a1, b1), "both"))
                used_l.add(i), used_r.add(j)
                break
    out += [(a0, a1, "L") for i, (a0, a1) in enumerate(iv["L"]) if i not in used_l]
    out += [(b0, b1, "R") for j, (b0, b1) in enumerate(iv["R"]) if j not in used_r]
    for g0, g1 in gate or []:                             # hands together: a two-handed carry, absorbing overlaps
        hit = [c for c in out if min(c[1], g1) - max(c[0], g0) > 0.5 * min(c[1] - c[0], g1 - g0)]
        out = [c for c in out if c not in hit] + [(min([g0] + [c[0] for c in hit]), max([g1] + [c[1] for c in hit]), "both")]
    # Both hands cannot hold anything else during a two-handed carry: merge whatever overlaps one.
    out, merged = sorted(out), []
    for c in out:
        if merged and c[0] < merged[-1][1] and "both" in (c[2], merged[-1][2]):
            merged[-1] = (merged[-1][0], max(merged[-1][1], c[1]), "both")
        else:
            merged.append(c)
    return merge_held(hands, merged)


def merge_held(hands, carries, max_gap_s=2.5, max_drop_m=0.15, cross_grip=True):
    """Join consecutive carries when the object was evidently never put down: the gap is short and the grip point of the
    hand(s) common to both carries does not drop more than max_drop_m (a set-down needs a support below the hand). The
    holding classifier dips briefly while walking with an object: LM18 split one continuous one-handed carry into 9. In
    the one-handed mocap sessions (LM16/18/36) every such gap with a clearly held marked box before and after kept the
    same box; hand reach relative to the body did not separate cases (arm swing while walking is 17-33 cm).
    cross_grip: a two-handed carry next to a one-handed carry of one of those hands is also joined (one hand let go and
    the other kept the box: LM67 session68 82-88 s); the joined carry follows the hand that held it throughout.
    A quick set-down onto a surface at hand height can still be merged wrongly."""
    def common(g1, g2):
        if g1 == g2:
            return g1
        if cross_grip and "both" in (g1, g2):
            return g2 if g1 == "both" else g1
        return None

    out = []
    for c in sorted(carries):
        for k in range(len(out) - 1, -1, -1):            # latest earlier carry sharing a hand
            g = common(out[k][2], c[2])
            if g is None or not 0 <= c[0] - out[k][1] < max_gap_s:
                continue
            if any(o[2] in (g, "both") or g == "both" for o in out[k + 1:]):
                break                                    # that hand held something else in between
            ts = np.arange(out[k][1] - 1.0, c[0], 1 / 30)
            h = np.array([hands.point(float(t), g)[1] for t in ts])
            ref = np.nanmedian(h[ts <= out[k][1]])
            if np.isfinite(ref) and np.nanmin(h[ts > out[k][1]], initial=ref) >= ref - max_drop_m:
                out[k] = (out[k][0], max(out[k][1], c[1]), g)
                c = None
            break
        if c is not None:
            out.append(c)
    return sorted(out)


def carry_args(argv=()):
    """Carry-detection options (defaults of track_carries.py) for callers that only need the carries."""
    ap = argparse.ArgumentParser()
    add_carry_args(ap)
    return ap.parse_args(list(argv))


def add_carry_args(ap):
    ap.add_argument("--sep-max", type=float, help="hand separation (m) that counts as holding; default mesh width + 0.22, >= 0.40")
    ap.add_argument("--min-front-m", type=float, default=0.15, help="wide objects: hands this far in front of the pelvis")
    ap.add_argument("--min-up-m", type=float, default=-0.08, help="wide objects: hands at least this high above the pelvis")
    ap.add_argument("--min-carry-s", type=float, default=1.5)
    ap.add_argument("--merge-gap-s", type=float, default=0.3)
    ap.add_argument("--detector", choices=("model", "gate"), default="model",
                    help="carries from the per-hand holding classifier (hold_model.py), or the two-hand separation gate")
    ap.add_argument("--sep-hyst-m", type=float, default=0.0, help="gate detector: hysteresis margin above --sep-max")
    ap.add_argument("--hold-off", type=float, default=0.15,
                    help="classifier release threshold (model default 0.3; 0.15 bridges one-handed carries held high: "
                         "LittleBox recall 0.78 -> 0.82, split 0.10 -> 0.08, false 0.39 -> 0.40, held-out sessions)")


def find_carries(hands, a, mesh=None):
    """[(t0, t1, grip)] from the holding classifier + two-hand gate (or the gate only). Sets a.sep_max if unset."""
    import hold_model as HM
    if a.sep_max is None:
        ext = trimesh.load(mesh or a.mesh, force="mesh", process=False).extents
        a.sep_max = max(0.40, float(max(ext[0], ext[1])) + 0.22)  # mesh Z-up: horizontal extents
    wide = a.sep_max > 0.45
    gate_iv = hands.carries(a.sep_max, a.min_carry_s, a.merge_gap_s, *((a.min_front_m, a.min_up_m) if wide else (None, None)),
                            sep_exit=a.sep_max + a.sep_hyst_m if a.sep_hyst_m else None)
    if a.detector == "model" and HM.MODEL.is_file():
        print(f"carry detector: per-hand holding model {HM.MODEL.name} + two-hand gate (sep < {a.sep_max:.2f} m)",
              flush=True)
        return model_carries(hands, a.sep_max, gate=gate_iv, hold=dict(off=a.hold_off))
    print(f"carry gate: sep < {a.sep_max:.2f} m" + (f", front > {a.min_front_m} m, up > {a.min_up_m} m" if wide else ""),
          flush=True)
    return [(s_, e_, "both") for s_, e_ in gate_iv]
