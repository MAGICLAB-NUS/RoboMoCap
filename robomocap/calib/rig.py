"""Rig-to-Tracker0 transform per session: provider calibration with a gyro gate, video solve as fallback.

The provider gives T_rigid_cam per camera in its own Tracker0 frame P (calibration/<device>/mocap_extrinsic.yaml).
Each session's Tracker0 frame S is a different Nokov definition, so P is mapped to S through the physical plate:
the 4 provider markers are matched to the session's 4 markers over all 24 label permutations with Kabsch.

    T_tracker0_cam  = T_S_P @ T_rigid_cam                      (per camera, used for camera poses)
    T_tracker0_imu0 = T_tracker0_cam @ T_cam_imu (Kalibr)      (pooled over cameras: chordal mean R, mean p)
    T_world_cam(t)  = T_world_tracker0(t) @ T_tracker0_cam

Gyro gate: R_tracker0_imu0 is checked against the rotation mapping head gyro (imu0) onto Tracker0 body angular
velocity. Candidates: the 4-marker fit, then each 3-marker fit (one plate marker dropped) under PLATE3_MAX_MM.
The first within GYRO_MAX_DEG wins: rig_check.status ok / dropped_marker / gyro_fail / unchecked.

gyro_fail (or unchecked with plate RMS above --max-rms-mm) runs the video solve: eye cameras see the body
markers, and rotation (gyro initialised), lever arm (grid search) are refined against detected blobs.
Accepted solve -> video_solve; tried but rejected -> gyro_rotation (gyro R + provider lever arm); provider fit
off by more than FLIP_DEG and no acceptable solve -> no_rig (no camera poses).

Writes <work>/<session>/rig_tracker.json and meta.json['rig_tracker'].

    python -m robomocap.calib.rig 'actions/*/P01/*' --jobs 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np

from ..fit.attach import quat_to_matrix
from ..io.calibration import server_cameras
from ..io.nokov_csv import read_body_csv
from ..io.session import Session, discover, file_state
from ..io.trc import read_trc
from ..io.video import _ffmpeg_passthrough

PLATE3_MAX_MM = 2.0     # 3-marker candidates; good sessions: median 0.40, max 1.28 mm
GYRO_MAX_DEG = 2.5      # good sessions: median 1.06, p95 1.75 deg
GYRO_MIN_SAMPLES = 200
VIDEO_MAX_PX = 4.0      # video solve: median marker reprojection after the 5 px gate
FLIP_DEG = 20.0         # provider fit this far off: plate labels wrong, lever arm unusable
FLIP_VIDEO_MAX_DEG = 5.0
COMPOSE = "T_world_cam(t) = T_world_tracker0(t) @ T_tracker0_cam"

# video solve
DETECT_W, DETECT_H = 960, 540
GATES_PX = (25.0, 15.0, 8.0, 5.0)
HUBER_PX = 3.0
GRID_HALF_M, GRID_STEP_M, GRID_FINE_M = 0.25, 0.05, 0.01
MIN_ASSOC = 200
TOPHAT_SE, TOPHAT_THR = 21, 28.0
AREA_MIN, AREA_MAX = 6, 400
ASPECT_MAX = 2.4
SURROUND_MAX = 95.0


# ------------------------------------------------------------------ geometry

def rodrigues(v: np.ndarray) -> np.ndarray:
    t = np.linalg.norm(v)
    if t < 1e-12:
        return np.eye(3)
    k = v / t
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * kx + (1 - np.cos(t)) * kx @ kx


def geodesic_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def chordal_mean(Rs) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def quat_xyzw(R: np.ndarray) -> list[float]:
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    zq = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [round(float(v), 6) for v in (x, y, zq, w)]


def rot_fit(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation R with B ~ R @ A (rows), no translation."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T


def kabsch(P: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """R, t with S ~ R @ P + t; RMS residual in the input units."""
    cp, cs = P.mean(0), S.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (S - cs))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cs - R @ cp
    return R, t, float(np.sqrt(((P @ R.T + t - S) ** 2).sum(1).mean()))


# ------------------------------------------------------------------ Tracker0 definition and provider fit

def capture_block(trc_path: Path) -> str | None:
    """Nokov capture folder from the TRC header, e.g. ``20260925-afternoon``."""
    import re
    first = trc_path.open("r", encoding="latin-1").readline()
    parts = re.split(r"[\\/]", first.strip().split("\t")[-1])
    return parts[-3] if len(parts) >= 3 else None


def tracker_definition(s: Session) -> dict:
    """Capture block, label signature and Tracker0 marker coordinates in the Tracker0 frame (mm)."""
    body_trc = s.mocap(f"{s.main_body()}.trc")
    trk_trc, trk_csv = s.mocap("Tracker0.trc"), s.mocap("Tracker0.csv")
    out = {"block": None, "labels": None, "local_mm": None}
    if body_trc and file_state(body_trc)[0] == "ok":
        out["block"] = capture_block(body_trc)
    if not (trk_trc and trk_csv and file_state(trk_trc)[0] == "ok" and file_state(trk_csv)[0] == "ok"):
        return out
    t = read_trc(str(trk_trc))
    tk = read_body_csv(str(trk_csv))
    phys = [i for i, n in enumerate(t.marker_names) if not n.startswith("RCalc")][:4]
    n = min(t.n_frames, tk.n_frames)
    R = quat_to_matrix(tk.quaternions[:n, 0])
    ok = tk.valid[:n] & np.isfinite(R[:, 0, 0])
    mk = t.positions[:n][:, phys]
    ok &= np.isfinite(mk).all(axis=(1, 2))
    if ok.sum() < 50:
        return out
    local = np.einsum("fji,fmj->fmi", R[ok], mk[ok] - tk.positions[:n][ok][:, None, 0])
    L = np.median(local, axis=0)
    names = [t.marker_names[i] for i in phys]
    d = {f"{names[a]}-{names[b]}": float(np.linalg.norm(L[a] - L[b])) for a in range(4) for b in range(a + 1, 4)}
    out["labels"] = "".join(str(int(i)) for i in np.argsort([d[k] for k in sorted(d)]))
    out["local_mm"] = np.round(L, 3).tolist()
    out["marker_names"] = names
    return out


def def_key(d: dict) -> str:
    return f"{d.get('device')}/{d.get('block') or '?'}/labels-{d.get('labels') or '?'}"


def align_plate(P_mm: np.ndarray, S_mm: np.ndarray) -> dict:
    """Best of 24 label permutations: T_S_P (metres) mapping provider-frame points into the session frame."""
    best = None
    for perm in itertools.permutations(range(4)):
        R, t, rms = kabsch(P_mm, S_mm[list(perm)])
        if best is None or rms < best[2]:
            best = (R, t, rms, perm)
    R, t, rms, perm = best
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t / 1000.0
    dP = np.linalg.norm(P_mm[:, None] - P_mm[None], axis=2)
    dS = np.linalg.norm(S_mm[list(perm)][:, None] - S_mm[list(perm)][None], axis=2)
    return {"T_S_P": T, "rms_mm": rms, "permutation": list(perm),
            "pair_distance_max_diff_mm": float(np.abs(dP - dS).max())}


def plate_candidates(P_mm: np.ndarray, S_mm: np.ndarray) -> list[dict]:
    """4-marker fit, then the best fit per dropped plate marker (RMS below PLATE3_MAX_MM), by RMS."""
    cands = [align_plate(P_mm, S_mm) | {"dropped_marker": None}]
    drops = []
    for k in range(4):
        keep = [i for i in range(4) if i != k]
        best = None
        for perm in itertools.permutations(range(4)):
            R, t, rms = kabsch(P_mm[keep], S_mm[list(perm)][keep])
            if best is None or rms < best[2]:
                best = (R, t, rms, perm)
        R, t, rms, perm = best
        if rms <= PLATE3_MAX_MM:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t / 1000.0
            drops.append({"T_S_P": T, "rms_mm": rms, "permutation": list(perm), "dropped_marker": k})
    return cands + sorted(drops, key=lambda c: c["rms_mm"])


def gyro_rotation(work_dir: Path) -> tuple[np.ndarray | None, int]:
    """R_tracker0_imu0 from imu0 gyro vs Tracker0 body angular velocity (synced session), samples used."""
    from scipy.spatial.transform import Rotation
    tp, gp = work_dir / "tracker0.npz", work_dir / "imu_head_right.npz"
    if not (tp.is_file() and gp.is_file()):
        return None, 0
    tk, g = np.load(tp), np.load(gp)
    t, q = tk["t"], tk["quaternion_xyzw"]
    v = tk["valid"].astype(bool) & (np.linalg.norm(q, axis=1) > 0.5)
    R = Rotation.from_quat(np.where(v[:, None], q, [0, 0, 0, 1.0]))
    dt = np.diff(t)
    w = (R[:-1].inv() * R[1:]).as_rotvec() / np.maximum(dt, 1e-6)[:, None]
    tm = 0.5 * (t[:-1] + t[1:])
    wi = np.stack([np.interp(tm, g["t_gyro"], g["gyro_rad_s"][:, k]) for k in range(3)], 1)
    n, ni = np.linalg.norm(w, axis=1), np.linalg.norm(wi, axis=1)
    m = (v[:-1] & v[1:] & (dt > 0) & (dt < 0.02) & (n > 0.5) & (n < np.radians(600)) & (ni > 0.5)
         & (tm > g["t_gyro"][0]) & (tm < g["t_gyro"][-1]))
    if m.sum() < GYRO_MIN_SAMPLES:
        return None, int(m.sum())
    a, b = wi[m], w[m]
    for _ in range(3):  # Kabsch on angular velocity vectors, then trim the worst 10 %
        R_ti = rot_fit(a, b)
        r = np.linalg.norm(a @ R_ti.T - b, axis=1)
        keep = r < np.percentile(r, 90)
        a, b = a[keep], b[keep]
    return R_ti, int(m.sum())


def load_provider(cal_root: Path, dev: str) -> dict | None:
    import yaml
    p = cal_root / dev / "mocap_extrinsic.yaml"
    if not p.is_file():
        return None
    y = yaml.safe_load(p.read_text())
    mk = y["rigid_body"]["markers_mm"]
    return {"file": f"calibration/{dev}/mocap_extrinsic.yaml", "markers_mm": np.array([mk[k] for k in sorted(mk)], float),
            "T_rigid_cam": {k.replace("-", "_"): np.array(v["T_rigid_cam"], float) for k, v in y["cameras"].items()}}


def solve_provider(row: dict, prov: dict, cal: dict | None) -> dict:
    S = np.asarray(row["local_mm"], dtype=float)
    if S.shape != (4, 3) or not np.isfinite(S).all():
        raise ValueError("Tracker0 marker layout must be a finite 4x3 array")
    cands = plate_candidates(prov["markers_mm"], S)
    R_g = row.get("gyro_R_tracker0_imu0")
    check = {"gyro_samples": row.get("gyro_samples", 0), "gyro_max_deg": GYRO_MAX_DEG, "candidates": []}
    chosen = None
    for c in cands:
        if not cal:
            break
        Rm = chordal_mean([(c["T_S_P"] @ T_rc @ np.array(cal[cam]["extrinsics"]["T_cam_imu"], float))[:3, :3]
                           for cam, T_rc in prov["T_rigid_cam"].items() if cam in cal])
        err = None if R_g is None else round(geodesic_deg(np.array(R_g), Rm), 3)
        check["candidates"].append({"dropped_marker": c["dropped_marker"], "rms_mm": round(c["rms_mm"], 3), "gyro_deg": err})
        if err is None or err <= GYRO_MAX_DEG or R_g is None:
            chosen = c
            break
    if chosen is None:
        chosen = cands[0]
        check["status"] = "gyro_fail" if R_g is not None and cal else "unchecked"
    else:
        check["status"] = ("unchecked" if R_g is None else "ok" if chosen["dropped_marker"] is None else "dropped_marker")
    check["dropped_marker"] = chosen["dropped_marker"]
    check["gyro_deg"] = check["candidates"][0]["gyro_deg"] if check["status"] == "gyro_fail" else next(
        (x["gyro_deg"] for x in check["candidates"] if x["dropped_marker"] == chosen["dropped_marker"]), None)
    if R_g is not None:
        check["gyro_R_tracker0_imu0"] = np.round(np.array(R_g), 8).tolist()
    al = cands[0]
    T_SP = chosen["T_S_P"]
    info = {"session": row["session"], "definition": def_key(row), "alignment_scope": "session",
            "provider_file": prov["file"], "T_S_P": np.round(T_SP, 10).tolist(),
            "plate_alignment": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in al.items() if k != "T_S_P"},
            "plate_local_mm": np.round(S, 3).tolist(), "rig_check": check, "T_tracker0_cam": {}}
    implied = {}
    for cam, T_rc in sorted(prov["T_rigid_cam"].items()):
        T_tc = T_SP @ T_rc
        info["T_tracker0_cam"][cam] = np.round(T_tc, 10).tolist()
        if cal and cam in cal:
            implied[cam] = T_tc @ np.array(cal[cam]["extrinsics"]["T_cam_imu"], float)
    if implied:
        Rm = chordal_mean([T[:3, :3] for T in implied.values()])
        pm = np.mean([T[:3, 3] for T in implied.values()], axis=0)
        info.update(R_tracker0_imu0=np.round(Rm, 8).tolist(), quaternion_xyzw=quat_xyzw(Rm),
                    p_tracker0_imu0_m=[float(v) for v in pm], p_mm=[round(float(v) * 1000, 3) for v in pm],
                    imu0_spread_across_cameras={
                        "pos_max_mm": round(float(max(np.linalg.norm(T[:3, 3] - pm) for T in implied.values()) * 1000), 3),
                        "rot_max_deg": round(max(geodesic_deg(Rm, T[:3, :3]) for T in implied.values()), 3)})
    return info


def apply_video_solve(info: dict, video: dict | None) -> None:
    """gyro_fail -> video_solve (accepted solve) or gyro_rotation (solve tried, rejected); in place."""
    ck = info["rig_check"]
    if ck["status"] != "gyro_fail" or video is None:
        return
    R_g = np.array(ck["gyro_R_tracker0_imu0"])
    vs = {"status": video.get("status"), "reason": video.get("reason", ""),
          "reprojection_px": (video.get("reprojection_px") or {}).get("median"), "n_assoc": video.get("n_assoc")}
    if video.get("R_tracker0_imu0") is not None:
        vs["gyro_deg"] = round(geodesic_deg(R_g, np.array(video["R_tracker0_imu0"])), 3)
    ck["video_solve"] = vs
    flipped = (ck["candidates"][0]["gyro_deg"] or 0) > FLIP_DEG
    ok_video = vs["status"] == "ok" and (vs["reprojection_px"] or 1e9) <= VIDEO_MAX_PX
    info.pop("T_tracker0_cam", None)
    if ok_video and vs.get("gyro_deg", 1e9) <= (FLIP_VIDEO_MAX_DEG if flipped else GYRO_MAX_DEG):
        R, p, ck["status"], ck["gyro_deg"] = np.array(video["R_tracker0_imu0"]), video["p_tracker0_imu0_m"], "video_solve", vs["gyro_deg"]
    elif flipped:
        ck["status"], ck["gyro_deg"] = "no_rig", None
        for k in ("R_tracker0_imu0", "quaternion_xyzw", "p_tracker0_imu0_m", "p_mm"):
            info.pop(k, None)
        return
    else:
        R, p, ck["status"], ck["gyro_deg"] = R_g, info["p_tracker0_imu0_m"], "gyro_rotation", 0.0
    info.update(R_tracker0_imu0=np.round(R, 8).tolist(), quaternion_xyzw=quat_xyzw(R),
                p_tracker0_imu0_m=[float(v) for v in p], p_mm=[round(float(v) * 1000, 3) for v in p])


# ------------------------------------------------------------------ video solve

def detect_markers(gray: np.ndarray) -> np.ndarray:
    """(N, 2) sub-pixel centroids of retroreflective markers (white top-hat, dark surround)."""
    import cv2
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_SE, TOPHAT_SE))
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, se)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((top > TOPHAT_THR).astype(np.uint8), 8)
    background = cv2.GaussianBlur(gray, (0, 0), 11)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (AREA_MIN <= area <= AREA_MAX):
            continue
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if max(w, h) / max(1, min(w, h)) > ASPECT_MAX:
            continue
        ys, xs = np.where(lab == i)
        wgt = top[ys, xs]
        u = float((xs * wgt).sum() / wgt.sum())
        v = float((ys * wgt).sum() / wgt.sum())
        if background[int(v), int(u)] > SURROUND_MAX:
            continue
        out.append((u, v))
    return np.array(out, dtype=float).reshape(-1, 2)


class Camera:
    """Kannala-Brandt fisheye with intrinsics scaled to the detection resolution."""

    def __init__(self, entry: dict, width: int):
        i = entry["intrinsics"]
        s = width / i["width"]
        self.fx, self.fy, self.cx, self.cy = i["fx"] * s, i["fy"] * s, i["cx"] * s, i["cy"] * s
        self.k = np.array(entry["distortion_coeffs"], float)
        self.T_ci = np.array(entry["extrinsics"]["T_cam_imu"], float)
        self.T_ic = np.linalg.inv(self.T_ci)

    def project(self, pc: np.ndarray) -> np.ndarray:
        z = pc[:, 2]
        a, b = pc[:, 0] / z, pc[:, 1] / z
        r = np.hypot(a, b)
        th = np.arctan(r)
        t2 = th * th
        thd = th * (1 + self.k[0] * t2 + self.k[1] * t2 ** 2 + self.k[2] * t2 ** 3 + self.k[3] * t2 ** 4)
        s = np.where(r > 1e-9, thd / np.maximum(r, 1e-12), 1.0)
        uv = np.stack([self.fx * s * a + self.cx, self.fy * s * b + self.cy], axis=1)
        uv[z <= 1e-6] = np.nan
        return uv


def decode_gray(path: Path, dur: float) -> np.ndarray:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(path), "-t", f"{dur:.2f}", *_ffmpeg_passthrough(),
           "-vf", f"scale={DETECT_W}:{DETECT_H},format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL).stdout
    n = len(raw) // (DETECT_W * DETECT_H)
    return np.frombuffer(raw[: n * DETECT_W * DETECT_H], np.uint8).reshape(n, DETECT_H, DETECT_W)


def video_solve(s: Session, work_dir: Path, cal: dict, opts: dict) -> dict:
    """T_tracker0_imu0 from the eye cameras seeing the body markers (no time offset fitted by default)."""
    from scipy.optimize import least_squares

    meta = json.loads((work_dir / "meta.json").read_text())
    res = {"session": s.rel, "status": "failed", "reason": ""}
    t0 = time.time()
    tk = np.load(work_dir / "tracker0.npz")
    mo = np.load(work_dir / "mocap.npz")
    if "markers_mm" not in mo.files:
        return res | {"reason": "no Body0 markers in mocap.npz"}
    rate = meta["time_base"]["mocap_rate_hz"]
    k0 = meta["time_base"]["first_solved_frame"]
    t_trk = tk["t"]
    R_wt_all = quat_to_matrix(tk["quaternion_xyzw"])
    p_wt_all = tk["position_mm"] / 1000.0
    ok_t = tk["valid"] & np.isfinite(R_wt_all[:, 0, 0])
    t_mk = (mo["markers_frame_index"] - k0) / rate
    mk_all = mo["markers_mm"] / 1000.0

    # 1. Rotation from gyro vs Tracker0 body rate (both on the common clock).
    g = np.load(work_dir / "imu_head_right.npz")
    dR = (R_wt_all[2:] - R_wt_all[:-2]) * (rate / 2)
    sk = np.einsum("fki,fkj->fij", R_wt_all[1:-1], dR)
    om = np.stack([sk[:, 2, 1] - sk[:, 1, 2], sk[:, 0, 2] - sk[:, 2, 0], sk[:, 1, 0] - sk[:, 0, 1]], 1) / 2
    good = ok_t[:-2] & ok_t[1:-1] & ok_t[2:]
    tt = t_trk[1:-1]
    wi = np.stack([np.interp(tt, g["t_gyro"], g["gyro_rad_s"][:, k]) for k in range(3)], 1)
    n_o, n_i = np.linalg.norm(om, axis=1), np.linalg.norm(wi, axis=1)
    sel = good & (n_o > 0.5) & (n_o < 8) & (n_i > 0.5) & (n_i < 8)
    if sel.sum() < 200:
        return res | {"reason": "too little rotation for the gyro initialisation"}
    R_init = rot_fit(wi[sel], om[sel])
    speed_at = lambda t: np.interp(t, g["t_gyro"], np.linalg.norm(g["gyro_rad_s"], axis=1))

    obs = []
    for cam_name in opts["cameras"]:
        vid = s.video(f"head_{cam_name}")
        vt_path = work_dir / f"video_{cam_name}.npz"
        if cam_name not in cal or not vt_path.is_file() or file_state(vid)[0] != "ok":
            continue
        vt = np.load(vt_path)["t"]
        frames = decode_gray(vid, opts["window_s"])
        n = min(len(frames), len(vt))
        cand = np.arange(0, n, opts["stride"])
        cand = cand[(vt[cand] > t_trk[0] + 0.1) & (vt[cand] < min(t_trk[-1], t_mk[-1]) - 0.1)]
        cand = cand[speed_at(vt[cand]) < opts["max_speed"]]
        if len(cand) > opts["frames"]:
            cand = cand[np.linspace(0, len(cand) - 1, opts["frames"]).astype(int)]
        cam = Camera(cal[cam_name], DETECT_W)
        for k in cand:
            det = detect_markers(frames[k].astype(np.float32))
            if len(det):
                obs.append((float(vt[k]), cam, det))
    if len(obs) < 20:
        return res | {"reason": f"only {len(obs)} usable eye frames"}

    def mocap_at(t: float):
        f = (t - t_trk[0]) * rate
        i = int(np.floor(f))
        if i < 0 or i >= len(t_trk) - 1 or not (ok_t[i] and ok_t[i + 1]):
            return None
        w = f - i
        U, _, Vt = np.linalg.svd(R_wt_all[i] * (1 - w) + R_wt_all[i + 1] * w)
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        p = p_wt_all[i] * (1 - w) + p_wt_all[i + 1] * w
        j = int(np.floor((t - t_mk[0]) * rate))
        if j < 0 or j >= len(t_mk) - 1:
            return None
        wm = (t - t_mk[j]) * rate
        return R, p, mk_all[j] * (1 - wm) + mk_all[j + 1] * wm

    fit_dt = opts.get("fit_dt", False)
    full = lambda x: x if fit_dt else np.r_[x, 0.0]

    def predict(params, t, cam):
        got = mocap_at(t + params[6])
        if got is None:
            return None, None
        R_wt, p_wt, mk = got
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rodrigues(params[:3]) @ R_init, params[3:6]
        Tw = np.eye(4)
        Tw[:3, :3], Tw[:3, 3] = R_wt, p_wt
        T_cw = np.linalg.inv(Tw @ T @ cam.T_ic)
        fin = np.isfinite(mk).all(axis=1)
        uv = cam.project((T_cw[:3, :3] @ mk[fin].T).T + T_cw[:3, 3])
        return uv, np.flatnonzero(fin)

    def associate(params, gate, subset=None):
        pairs = []
        for t, cam, det in (obs if subset is None else subset):
            uv, ids = predict(params, t, cam)
            if uv is None:
                continue
            ok = np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] < DETECT_W) & (uv[:, 1] >= 0) & (uv[:, 1] < DETECT_H)
            uv, ids = uv[ok], ids[ok]
            if not len(uv):
                continue
            d = np.linalg.norm(det[:, None] - uv[None], axis=2)
            i_best = np.argmin(d, axis=0)
            for j, i in enumerate(i_best):
                if d[i, j] < gate and int(np.argmin(d[i])) == j:
                    pairs.append((t, cam, det[i], ids[j]))
        return pairs

    def residuals(params, pairs):
        r = np.zeros(2 * len(pairs))
        cache = {}
        for n_, (t, cam, det, mid) in enumerate(pairs):
            key = (t, id(cam))
            if key not in cache:
                uv, ids = predict(params, t, cam)
                cache[key] = (uv, {m: k for k, m in enumerate(ids)} if ids is not None else {})
            uv, lut = cache[key]
            k = lut.get(mid)
            if uv is not None and k is not None and np.isfinite(uv[k]).all():
                r[2 * n_:2 * n_ + 2] = uv[k] - det
        return r

    # 2. Lever arm: coarse then fine grid on association count.
    sub = obs[:: max(1, len(obs) // 40)]
    best = (-1, np.zeros(3))
    for step, half, centre in ((GRID_STEP_M, GRID_HALF_M, np.zeros(3)), (GRID_FINE_M, GRID_STEP_M, None)):
        c0 = best[1] if centre is None else centre
        ax = np.arange(-half, half + 1e-9, step)
        for dx in ax:
            for dy in ax:
                for dz in ax:
                    p = c0 + np.array([dx, dy, dz])
                    n_a = len(associate(np.r_[np.zeros(3), p, 0.0], GATES_PX[0], sub))
                    if n_a > best[0]:
                        best = (n_a, p)

    # 3. Joint refinement with tightening gates.
    params = np.r_[np.zeros(3), best[1], 0.0]
    history = []
    for gate in GATES_PX:
        pairs = associate(params, gate)
        if len(pairs) < 50:
            break
        x0 = params if fit_dt else params[:6]
        sol = least_squares(lambda x: residuals(full(x), pairs), x0, loss="huber", f_scale=HUBER_PX, max_nfev=60)
        params = full(sol.x)
        e = np.linalg.norm(residuals(params, pairs).reshape(-1, 2), axis=1)
        history.append({"gate_px": gate, "assoc": len(pairs), "median_px": round(float(np.median(e)), 3)})
    pairs = associate(params, GATES_PX[-1])
    e = np.linalg.norm(residuals(params, pairs).reshape(-1, 2), axis=1) if pairs else np.array([np.inf])
    R_ti = rodrigues(params[:3]) @ R_init
    res.update(
        status="ok" if len(pairs) >= MIN_ASSOC else "weak", reason="" if len(pairs) >= MIN_ASSOC else f"{len(pairs)} associations",
        R_tracker0_imu0=np.round(R_ti, 8).tolist(), p_tracker0_imu0_m=[float(v) for v in params[3:6]],
        time_offset_ms=round(float(params[6] * 1000), 2), rotation_change_from_gyro_deg=round(geodesic_deg(R_init, R_ti), 3),
        n_frames=len(obs), n_assoc=len(pairs), grid_assoc=int(best[0]),
        reprojection_px={"median": round(float(np.median(e)), 3), "p95": round(float(np.percentile(e, 95)), 3)},
        history=history, seconds=round(time.time() - t0, 1))
    return res


# ------------------------------------------------------------------ per session

def process_session(data_root: str, rel: str, work_root: str, opts: dict) -> dict:
    data_root, work_root = Path(data_root), Path(work_root)
    s, wd = Session(data_root, rel), Path(work_root) / rel
    if not (wd / "meta.json").is_file():
        return {"session": rel, "status": "skipped", "reason": "not synced"}
    meta = json.loads((wd / "meta.json").read_text())
    dev = (meta.get("device_ids") or {}).get("main")
    row = tracker_definition(s) | {"device": dev, "session": rel}
    R_g, n = gyro_rotation(wd)
    row["gyro_R_tracker0_imu0"], row["gyro_samples"] = (None if R_g is None else R_g.tolist()), n
    if row.get("local_mm") is None or not dev:
        return {"session": rel, "status": "skipped", "reason": "no readable Tracker0 files"}
    cal_root = data_root / "calibration"
    prov, cal = load_provider(cal_root, str(dev)), server_cameras(cal_root, str(dev))
    if prov is None:
        return {"session": rel, "status": "skipped", "reason": f"no mocap_extrinsic.yaml for {dev}"}
    info = solve_provider(row, prov, cal)
    ck = info["rig_check"]
    need_video = ck["status"] == "gyro_fail" or (ck["status"] == "unchecked"
                                                 and info["plate_alignment"]["rms_mm"] > opts["max_rms_mm"])
    if need_video and cal and opts["video"]:
        vs = video_solve(s, wd, cal, opts)
        info["video_solve_result"] = {k: v for k, v in vs.items() if k != "history"}
        if ck["status"] == "unchecked":  # no gyro to gate with: accept a good solve directly
            if vs.get("status") == "ok" and (vs.get("reprojection_px") or {}).get("median", 1e9) <= VIDEO_MAX_PX:
                info.pop("T_tracker0_cam", None)
                R = np.array(vs["R_tracker0_imu0"])
                ck["status"] = "video_solve"
                info.update(R_tracker0_imu0=np.round(R, 8).tolist(), quaternion_xyzw=quat_xyzw(R),
                            p_tracker0_imu0_m=vs["p_tracker0_imu0_m"],
                            p_mm=[round(float(v) * 1000, 3) for v in vs["p_tracker0_imu0_m"]])
        else:
            apply_video_solve(info, vs)
    payload = {"schema_version": 2, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "generated_by": "robomocap.calib.rig",
               "convention": {"R_p": "map a point from imu0 (Kalibr rig = robocap imu_right) into Tracker0; translation metres",
                              "T_tracker0_cam": "map a point from the camera frame into Tracker0 (session frame), metres",
                              "compose": COMPOSE},
               **info}
    (wd / "rig_tracker.json").write_text(json.dumps(payload, indent=2, default=float) + "\n")
    rc = {k: v for k, v in ck.items() if k not in ("candidates", "gyro_R_tracker0_imu0")}
    if "R_tracker0_imu0" in info:
        meta["rig_tracker"] = {"definition": info["definition"], "R_tracker0_imu0": info["R_tracker0_imu0"],
                               "p_tracker0_imu0_m": info["p_tracker0_imu0_m"],
                               "source": {"video_solve": "video solve", "gyro_rotation": "gyro rotation + provider lever arm"}.get(
                                   ck["status"], "provider"), "rig_check": rc, "file": "rig_tracker.json", "compose": COMPOSE}
    else:
        meta["rig_tracker"] = {"definition": info["definition"], "source": "none", "file": "rig_tracker.json", "rig_check": rc}
    (wd / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return {"session": rel, "status": ck["status"], "rms_mm": info["plate_alignment"]["rms_mm"], "gyro_deg": ck.get("gyro_deg")}


def load_rig(work_dir: Path) -> dict | None:
    """rig_tracker.json of a session for canonicalisation: None, {'no_rig': True, ...} or the definition."""
    p = Path(work_dir) / "rig_tracker.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    if "R_tracker0_imu0" in d:
        return d
    if d.get("rig_check", {}).get("status") == "no_rig":
        return {"no_rig": True, "definition": d.get("definition"), "rig_check": d["rig_check"]}
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-rms-mm", type=float, default=2.0, help="plate RMS above this -> video solve when the gyro check is unchecked")
    ap.add_argument("--no-video", action="store_true", help="never run the video solve")
    ap.add_argument("--cameras", default="left_eye,right_eye")
    ap.add_argument("--stride", type=int, default=6, help="video solve: every Nth frame")
    ap.add_argument("--frames", type=int, default=100, help="video solve: max frames per camera")
    ap.add_argument("--window", type=float, default=90.0, help="video solve: seconds decoded")
    ap.add_argument("--max-speed", type=float, default=2.0, help="video solve: skip frames above this head speed (rad/s)")
    args = ap.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    opts = {"max_rms_mm": args.max_rms_mm, "video": not args.no_video, "cameras": args.cameras.split(","),
            "stride": args.stride, "frames": args.frames, "window_s": args.window, "max_speed": args.max_speed}
    rels = [r for r in discover(data, args.patterns) if (work / r / "meta.json").is_file()]
    print(f"{len(rels)} synced session(s)")
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(process_session, str(data), r, str(work), opts): r for r in rels}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                r = {"session": futs[f], "status": "error", "reason": f"{type(e).__name__}: {e}"}
            print(f"  [{i}/{len(rels)}] {r['session']:52} {r['status']}  "
                  + (f"plate {r['rms_mm']:.2f} mm gyro {r['gyro_deg']} deg" if "rms_mm" in r else r.get("reason", "")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
