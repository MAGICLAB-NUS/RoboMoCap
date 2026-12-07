"""Mocap markers with hand / wrist gaps filled from the SMPL-X fit (smplx.npz).

Hand markers (L/RHandIn/Out) are attached to the SMPL-X wrist joints: in a gap they are T_world_wrist @ marker offset
(1.4-2.2 mm median from the observed markers, LM67 session68). Wrist markers sit on the forearm joint, which
smplx.npz does not store; in a gap they take their median offset in the wrist-joint frame over observed frames.
Observed values are never changed. Without smplx.npz the markers are returned as they are.
"""
import json
from pathlib import Path

import numpy as np

FILL = ("LHandIn", "LHandOut", "LWristIn", "LWristOut", "RHandIn", "RHandOut", "RWristIn", "RWristOut")


def markers(session: Path, max_gap_s=None):
    """(t, names, markers_mm [n, k, 3] float, filled [n, k] bool) from mocap.npz; gaps of FILL markers filled from
    smplx.npz where the fit is valid (and the gap is at most max_gap_s, if given)."""
    m = np.load(session / "mocap.npz")
    t, names = m["t"], list(m["marker_names"])
    X = m["markers_mm"].astype(float)
    filled = np.zeros(X.shape[:2], bool)
    sm = session / "smplx.npz"
    if not sm.is_file():
        return t, names, X, filled
    s = np.load(sm, allow_pickle=True)
    C = np.array(json.loads((session / "meta.json").read_text())["canonical"]["T_canon_nokov_mm"], float)
    Ci = np.linalg.inv(np.r_[np.c_[C[:3, :3] * 1000.0, C[:3, 3]], [[0, 0, 0, 1]]])   # canonical (m) -> Nokov (m)
    k = np.clip(np.searchsorted(s["t"], t), 0, len(s["t"]) - 1)
    ok = s["valid"][k] & (np.abs(s["t"][k] - t) < 0.02)
    W = s["T_world_wrist"][k].astype(float)                                           # canonical, metres
    Wn = np.einsum("ij,nsjk->nsik", Ci, W)                                            # Nokov, metres
    sm_names = list(s["marker_names"])
    for name in FILL:
        if name not in names:
            continue
        j, side = names.index(name), 0 if name[0] == "L" else 1
        miss = ~np.isfinite(X[:, j]).all(1) & ok
        if max_gap_s is not None:
            e = np.flatnonzero(np.diff(np.r_[0, miss.astype(int), 0]))
            for a, b in zip(e[::2], e[1::2]):
                if t[b - 1] - t[a] > max_gap_s:
                    miss[a:b] = False
        if not miss.any():
            continue
        if "Hand" in name and name in sm_names:
            off = s["marker_offsets"][sm_names.index(name)].astype(float)
        else:
            obs = np.isfinite(X[:, j]).all(1) & ok
            if obs.sum() < 30:
                continue
            R, p = Wn[obs, side, :3, :3], Wn[obs, side, :3, 3]
            off = np.median(np.einsum("nji,nj->ni", R, X[obs, j] / 1000.0 - p), axis=0)
        X[miss, j] = (np.einsum("nij,j->ni", Wn[miss, side, :3, :3], off) + Wn[miss, side, :3, 3]) * 1000.0
        filled[miss, j] = True
    return t, names, X, filled
