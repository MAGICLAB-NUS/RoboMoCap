"""Shared constants and human -> G1 footstep program conversion.

Interval rows (FMF labels / predictions): side(0=L), start, end (100 Hz frames), cens_start, cens_end, x, y, yaw,
n_stable, flags|gate. Robot program rows (PROG_FIELDS): side, t_start, t_end (robot seconds), x, y, yaw (robot,
session frame), conf.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # repository root
# Same data layout and environment variables as fmf.reconstruction.common
FMF = Path(os.environ.get("FMF_CACHE", ROOT / "data" / "cache")) / os.environ.get("FMF_VERSION", "v2")
DATA = Path(os.environ.get("FMF_DATA", ROOT / "data" / "dataset"))
OUT = Path(os.environ.get("FMF_G1_OUT", ROOT / "runs" / "policy"))

# Unitree G1 29-DoF (g1_29dof_rev_1_0.xml), measured in sim
G1_LEG = 0.341 + 0.300          # thigh + shank (m)
G1_STANCE_WIDTH = 0.237         # foot-site separation in the nominal standing pose (m)

PROG_FIELDS = ("side", "t_start", "t_end", "x", "y", "yaw", "conf")
EXCLUDED_FAMILIES = ("SM",)

# per-step feasibility limits, relative to the latest other-foot foothold (robot scale)
# dyaw: humans pivot 60-90 deg per step in turns; G1 hip yaw range is +-2.76 rad.
# lat: min separation when feet are side by side (|fwd| < overlap_fwd), else only no crossover (hip roll limit).
CLIP = dict(fwd=(-0.40, 0.60), lat=(0.12, 0.50), lat_cross=-0.02, overlap_fwd=0.25, dyaw=1.6)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def circmean(a, b):
    return np.arctan2(np.sin(a) + np.sin(b), np.cos(a) + np.cos(b))


def manifest():
    return json.loads((FMF / "manifest.json").read_text())["sessions"]


def splits():
    """Train / val / test session keys (splits/splits.json)."""
    return json.loads((ROOT / "splits" / "splits.json").read_text())


def load_label_intervals(key):
    iv = np.load(FMF / "labels" / f"{key}.npz")["intervals"]
    return clean(iv)


def clean(iv):
    iv = iv[np.isfinite(iv[:, 5:8]).all(1) & np.isfinite(iv[:, 1:3]).all(1)]
    return iv[np.argsort(iv[:, 1], kind="stable")]


def leg_length(session):
    """Thigh + shank (m) from mocap skeleton joint positions (median over valid frames)."""
    z = np.load(DATA / session / "motions" / "skeleton.npz")
    names = [str(n) for n in z["joint_names"]]
    p = z["positions_m"][z["valid"].astype(bool)]
    out = []
    for side in ("Left", "Right"):
        hip, knee, ank = (names.index(side + j) for j in ("UpLeg", "Leg", "Foot"))
        out.append(np.median(np.linalg.norm(p[:, hip] - p[:, knee], axis=1)) +
                   np.median(np.linalg.norm(p[:, knee] - p[:, ank], axis=1)))
    return float(np.mean(out))


def to_robot(iv, scale, conf=None, width=G1_STANCE_WIDTH, clip=CLIP, why=None):
    """Human intervals (sorted by start) -> robot program rows (PROG_FIELDS).

    Lengths x scale, times x sqrt(scale) (Froude). Body path (midpoint of the latest two footprints) and stride are
    scaled, stance width is the robot's, foot yaw is body heading. Steps are clipped to `clip` relative to the latest
    other-foot robot foothold. Returns rows and the number of clipped steps.
    """
    tscale = np.sqrt(scale)
    conf = np.ones(len(iv)) if conf is None else conf
    human = {}
    robot = {}
    rows, n_clip = [], 0
    for i, r in enumerate(iv):
        s = int(r[0])
        human[s] = r[5:8]
        p = human[s]
        q = human.get(1 - s)
        sign = 1.0 if s == 0 else -1.0
        if q is None:   # first contact of a session: place at nominal width around the scaled footprint
            h = p[2]
            xy = scale * p[:2]
        else:
            m = (p[:2] + q[:2]) / 2
            h = circmean(p[2], q[2])
            dx = (rot2(-h) @ (p[:2] - m))[0]
            xy = scale * m + rot2(h) @ np.array([scale * dx, sign * width / 2])
        yaw = h
        o = robot.get(1 - s)
        if o is not None:   # feasibility clip relative to the other robot foot
            rel = rot2(-o[2]) @ (xy - o[:2])
            dyaw = wrap(yaw - o[2])
            fwd = np.clip(rel[0], *clip["fwd"])
            lat_min = clip["lat"][0] if abs(fwd) < clip["overlap_fwd"] else clip["lat_cross"]
            c = np.array([fwd, sign * np.clip(sign * rel[1], lat_min, clip["lat"][1])])
            cy = np.clip(dyaw, -clip["dyaw"], clip["dyaw"])
            if not (np.allclose(c, rel) and cy == dyaw):
                n_clip += 1
                if why is not None:
                    why["fwd_lo"] += rel[0] < clip["fwd"][0]
                    why["fwd_hi"] += rel[0] > clip["fwd"][1]
                    why["lat_lo"] += sign * rel[1] < lat_min
                    why["lat_hi"] += sign * rel[1] > clip["lat"][1]
                    why["dyaw"] += cy != dyaw
                xy = o[:2] + rot2(o[2]) @ c
                yaw = wrap(o[2] + cy)
        robot[s] = np.array([xy[0], xy[1], yaw])
        rows.append([s, r[1] / 100 * tscale, r[2] / 100 * tscale, xy[0], xy[1], yaw, conf[i]])
    return np.array(rows, np.float32).reshape(-1, len(PROG_FIELDS)), n_clip
