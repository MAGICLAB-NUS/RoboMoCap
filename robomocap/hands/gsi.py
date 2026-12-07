"""Optional: import GSI hand tracking (rerun .rrd: MANO hands, optionally SLAM) into one session.

GSI (General Spatial Intelligence) hand tracking v2 is a commercial cloud service; the released hands_mano.npz and
slam.npz were produced by sending each session's head videos + calibration to it (batch delivery per session:
hand/hand_v2_outputs.tar and slam/trajectory.txt). This module only imports such a delivery; it does not call GSI.

GSI delivers one .rrd per session (rerun >= 0.38, application hand_tracking_v2-<device>): earlier as
<primitive>_<session>.rrd with SLAM and per-view bboxes, since 2026-10 as hand/save_rerun/hands.rrd in the
hand_v2_outputs.tar bundle (scripts/gsi_api_session.py), without /slam and bboxes, MANO zero-filled where
not usable (stored as NaN here). Contents used here, all at the head-camera frame rate (30 Hz):
    /slam/rig                 optional; T_slam_lf: SLAM world <- left_front FLU body frame (xyzw quaternion,
                              metres, gravity levelled, +Z up; yaw and origin arbitrary)
    /hand/<side>/mano         global_orient (3x3), hand_pose (15x3x3), betas (10), transl (= wrist joint),
                              is_detected / is_interpolated / is_usable
    /hand/<side>/keypoints3d  21 joints, OpenPose order, left_front FLU frame
    /camera/<view>, /meta/calibration   GSI's own rig extrinsics and pinhole K (4 or 6 views; checks only)
    /camera/<view>/image/bbox/<side>    optional; which views saw a hand (eye-extrinsic correction)
    capture_time              device clock (same clock as video_<cam>.npz t_device)

MANO conventions (verified against the logged meshes, 0.00 mm):
  * hand_pose is absolute (flat_hand_mean=True semantics), although /meta/provenance says
    flat_hand_mean=false: right mesh = MANO_RIGHT(go, hp, betas, flat_hand_mean=True), wrist at transl.
  * the left hand is a mirrored right MANO: V = go @ diag(-1,1,1) @ MANO_RIGHT_local(hp) + c.
    Native left MANO equivalent: go unchanged, hand_pose_left = Mx @ hp @ Mx (rotvec x,-y,-z),
    exact once MANO_LEFT's shapedirs x-sign bug is fixed (0.2 mm without).
  hands.npz stores the native convention, so SMPL-X takes rotvec(hand_pose) directly
  (our smplx.npz uses flat_hand_mean=True; no hands_mean is added, unlike ACE).

Frames: GSI's left_front FLU frame vs our OpenCV optical frame: p_flu = FLU_FROM_OPT @ p_opt.

Stages (default all), outputs in <session>/gsi_hand/:
    extract  gsi_raw.npz   (needs rerun-sdk >= 0.38; installed in egomocap)
    export   head/hands.npz (register_hands_smplx.py --source gsi reads it), eval.json:
             clock match to our video frames, SLAM vs mocap head trajectory (rigid fit, ATE, drift),
             GSI rig extrinsics vs our calibration, wrist error vs mocap WristIn/Out midpoint and the
             SMPL-X wrist, with the hand placed by our mocap camera pose and by GSI's aligned SLAM.

    release  hands_mano.npz (hands only: MANO + joints in world and head-camera optical frame, body_consistent flag),
             slam.npz (GSI SLAM camera trajectory, raw and rigidly aligned to the mocap world); see release().

SLAM: the batch delivery has no /slam in the rrd; pass --slam-traj slam/trajectory.txt
(TUM, SLAM world <- left_front OPTICAL, device clock, ~1-25 mm ATE vs mocap). Hands are always placed with the mocap
head pose by default: on 10 test sessions SLAM placement was never better (<=10 mm apart).

Needs rerun-sdk >= 0.38 (extract) and a session with sync, rig, canonical and smplx done (export, release).
A delivery folder (--bundle) holds hand/hand_v2_outputs.tar (or its extracted hand/ tree) and slam/trajectory.txt;
its calibration, yield and intervals are kept in <session>/gsi_hand/gsi/ as in the release.

    python -m robomocap.hands.gsi <session> --bundle <delivery dir>         # extract,export,release
    python -m robomocap.hands.gsi <session> --rrd hands.rrd --slam-traj trajectory.txt
    python -m robomocap.hands.gsi <session> --pose slam --stages export,release
    python -m robomocap.hands.register <session> --source gsi
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np
from scipy.spatial.transform import Rotation

from ..io.session import discover

OUT_NAME = "gsi_hand"
SIDES = ("left", "right")
VIEWS = ("left_front", "right_front", "left_eye", "right_eye")
FLU_FROM_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
MX = np.diag([-1.0, 1.0, 1.0])
MAX_DT = 0.005  # GSI frame <-> our video frame match, s
SLAM_MAX_GAP = 0.1  # no SLAM pose interpolation across larger trajectory gaps, s
BODY_MAX_DIST = 0.10  # hands_mano body_consistent: wrist to SMPL-X wrist, m
BODY_MAX_DEV_DEG = 30.0  # and wrist orientation deviation from the per-hand constant offset (= register gate)


# ---------------------------------------------------------------- extract

def load_slam_traj(path: Path, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GSI slam/trajectory.txt (TUM: t tx ty tz qx qy qz qw; SLAM world <- left_front OPTICAL, device clock)
    -> T_slam_lf (FLU body, interpolated at t; NaN outside / across gaps > SLAM_MAX_GAP), raw t, raw T (optical)."""
    from scipy.spatial.transform import Slerp
    tr = np.loadtxt(path, ndmin=2)
    tr = tr[np.argsort(tr[:, 0])]
    ts = tr[:, 0]
    T_raw = np.tile(np.eye(4), (len(tr), 1, 1))
    T_raw[:, :3, :3] = Rotation.from_quat(tr[:, 4:8]).as_matrix()
    T_raw[:, :3, 3] = tr[:, 1:4]
    T = np.full((len(t), 4, 4), np.nan)
    if len(ts) < 2:
        return T, ts, T_raw
    j = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    ok = (t >= ts[0]) & (t <= ts[-1]) & (ts[j] - ts[j - 1] <= SLAM_MAX_GAP)
    T_opt_flu = np.eye(4)
    T_opt_flu[:3, :3] = FLU_FROM_OPT.T
    T[ok] = np.eye(4)
    T[ok, :3, :3] = Slerp(ts, Rotation.from_matrix(T_raw[:, :3, :3]))(t[ok]).as_matrix()
    for a in range(3):
        T[ok, a, 3] = np.interp(t[ok], ts, tr[:, 1 + a])
    T[ok] = T[ok] @ T_opt_flu
    return T, ts, T_raw


def extract(rrd: Path, out: Path, slam_traj: Path | None = None) -> dict:
    from rerun.chunk import RrdReader

    reader = RrdReader(rrd)
    rec = reader.recordings()[0]
    timed = ({"/slam/rig", "/slam/trajectory"} | {f"/hand/{s}/{e}" for s in SIDES for e in ("mano", "keypoints3d")}
             | {f"/camera/{v}/image/bbox/{s}" for v in VIEWS for s in SIDES})
    static = {"/meta/calibration", "/meta/provenance", "/slam/meta", "/meta/yield", "/meta/intervals"}
    is_static = lambda ep: ep in static or (ep.startswith("/camera/") and ep.count("/") == 2)
    cols, meta = {}, {}
    for ch in reader.stream(store=rec):
        ep = ch.entity_path
        if ep not in timed and not is_static(ep):
            continue
        rb = ch.to_record_batch()
        names = [n for n in rb.schema.names if not n.startswith("rerun.") and n not in ("frame", "capture_time")]
        if is_static(ep):
            for n in names:
                meta[f"{ep}:{n}"] = rb.column(n)[0].as_py()
            continue
        if "frame" not in rb.schema.names:                          # static styling on a timed entity
            continue
        fr = rb.column("frame").to_numpy()
        tn = rb.column("capture_time").cast("int64").to_numpy()
        for n in names:
            cols.setdefault(f"{ep}:{n}", []).append((fr, tn, rb.column(n).to_pylist()))

    has_slam = "/slam/rig:Transform3D:translation" in cols
    has_bbox = any(k.startswith("/camera/") for k in cols)
    frames = np.unique(np.concatenate([p[0] for s in SIDES for p in cols[f"/hand/{s}/mano:is_usable"]]
                                      + [p[0] for p in cols.get("/slam/rig:Transform3D:translation", [])]))
    N = len(frames)
    pos = {f: i for i, f in enumerate(frames)}
    t_ns = np.zeros(N, np.int64)

    def dense(key, shape, dtype=np.float64, fill=np.nan):
        a = np.full((N, *shape), fill, dtype)
        for fr, tn, vals in cols.get(key, []):
            for f, t, v in zip(fr, tn, vals):
                if v is not None and len(v):
                    i = pos[f]
                    a[i] = np.asarray(v, dtype).reshape(shape)
                    t_ns[i] = t
        return a

    T_slam_lf = np.full((N, 4, 4), np.nan)
    if has_slam:
        T_slam_lf = np.tile(np.eye(4), (N, 1, 1))
        T_slam_lf[:, :3, :3] = Rotation.from_quat(dense("/slam/rig:Transform3D:quaternion", (4,))).as_matrix()
        T_slam_lf[:, :3, 3] = dense("/slam/rig:Transform3D:translation", (3,))
    out_d = {"frame": frames, "t_device": None, "T_slam_lf": T_slam_lf, "has_slam": np.bool_(has_slam), "has_bbox": np.bool_(has_bbox),
             "slam_extrapolated": dense("/slam/trajectory:is_extrapolated", (), bool, False)}
    for s in SIDES:
        m = f"/hand/{s}/mano"
        out_d[f"{s}_global_orient"] = dense(f"{m}:global_orient", (3, 3))
        out_d[f"{s}_hand_pose"] = dense(f"{m}:hand_pose", (15, 3, 3))
        out_d[f"{s}_betas"] = dense(f"{m}:betas", (10,))
        out_d[f"{s}_wrist"] = dense(f"{m}:transl", (3,))
        for flag in ("is_detected", "is_interpolated", "is_usable"):
            out_d[f"{s}_{flag}"] = dense(f"{m}:{flag}", (), bool, False)
        out_d[f"{s}_keypoints"] = dense(f"/hand/{s}/keypoints3d:Points3D:positions", (21, 3))
        out_d[f"{s}_bbox_present"] = np.stack([dense(f"/camera/{v}/image/bbox/{s}:present", (), bool, False) for v in VIEWS], 1)
        out_d[f"{s}_bbox_score"] = np.stack([dense(f"/camera/{v}/image/bbox/{s}:score", (), np.float32, 0) for v in VIEWS], 1)
        bad = ~out_d[f"{s}_is_usable"]                              # newer rrds zero-fill these
        for k in ("global_orient", "hand_pose", "betas", "wrist", "keypoints"):
            out_d[f"{s}_{k}"][bad] = np.nan
    out_d["t_device"] = t_ns / 1e9
    if (t_ns == 0).any():
        raise SystemExit(f"{(t_ns == 0).sum()} frames without capture_time in {rrd}")
    if slam_traj is not None:                                       # since 2026-10: SLAM delivered separately
        out_d["T_slam_lf"], out_d["slam_t_device"], out_d["slam_T_slam_cam"] = load_slam_traj(slam_traj, out_d["t_device"])
        has_slam = bool(np.isfinite(out_d["T_slam_lf"]).all(axis=(1, 2)).any())
        out_d["has_slam"] = np.bool_(has_slam)

    views = list(meta["/meta/calibration:views"])
    cal = {}
    for v in views:
        T = np.eye(4)
        T[:3, :3] = np.asarray(meta[f"/camera/{v}:Transform3D:mat3x3"][0]).reshape(3, 3).T   # rerun Mat3x3 is column-major
        T[:3, 3] = meta[f"/camera/{v}:Transform3D:translation"][0]
        cal[v] = T                                                  # left_front FLU <- view FLU
    K = np.asarray(meta["/meta/calibration:K"]).reshape(-1, 3, 3)
    res = np.asarray(meta["/meta/calibration:resolution"]).reshape(-1, 2)
    out_d.update(views=np.array(views), bbox_views=np.array(VIEWS), T_lf_view=np.stack([cal[v] for v in views]), K=K, resolution=res,
                 preview_scale=np.float64(meta["/meta/calibration:preview_scale"][0]))
    info = {"rrd": str(rrd), "slam_traj": str(slam_traj) if slam_traj else None,
            "recording_id": rec.recording_id, "application_id": rec.application_id, "frames": int(N),
            "provenance": json.loads(meta["/meta/provenance:json"][0]), "has_slam": has_slam, "has_bbox": has_bbox,
            "slam_meta": json.loads(meta["/slam/meta:json"][0]) if "/slam/meta:json" in meta else None,
            "yield": json.loads(meta["/meta/yield:json"][0])}
    np.savez_compressed(out / "gsi_raw.npz", **out_d)
    print(f"[extract] {N} frames from {rrd.name}, left usable {out_d['left_is_usable'].mean():.1%}, "
          f"right usable {out_d['right_is_usable'].mean():.1%}")
    return info


# ---------------------------------------------------------------- export + checks

def to_world(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    flat = p.reshape(len(p), -1, 3)
    return (np.einsum("fij,fnj->fni", T[:, :3, :3], flat) + T[:, None, :3, 3]).reshape(p.shape)


def umeyama(src: np.ndarray, dst: np.ndarray, scale: bool) -> tuple[np.ndarray, float]:
    """dst ~ s R src + t; returns 4x4 (rotation and translation; s applied to the rotation block) and s."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / a.var(0).sum()) if scale else 1.0
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, md - s * R @ ms
    return T, s


def pose_fit(T_src: np.ndarray, T_dst: np.ndarray) -> np.ndarray:
    """T with T @ T_src ~ T_dst: rotation = chordal mean of R_dst R_src^T, translation = mean position residual."""
    U, _, Vt = np.linalg.svd(np.einsum("nij,nkj->ik", T_dst[:, :3, :3], T_src[:, :3, :3]))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, (T_dst[:, :3, 3] - T_src[:, :3, 3] @ R.T).mean(0)
    return T


def angle_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def med(x) -> float:
    return round(float(np.nanmedian(x)), 1)


def wrist_stats(p: np.ndarray, g: np.ndarray, other: np.ndarray, cam: np.ndarray) -> dict:
    """p, g, other, cam: (N,3) world. Error split along / across the camera -> true wrist ray."""
    if not len(p):
        return {"frames": 0}
    e = p - g
    ray = (g - cam) / np.linalg.norm(g - cam, axis=1, keepdims=True)
    along = (e * ray).sum(1)
    err = np.linalg.norm(e, axis=1)
    return {"frames": int(len(p)), "err3d_mm": med(err * 1e3), "err3d_mm_p90": round(float(np.percentile(err, 90) * 1e3), 1),
            "along_ray_mm": med(along * 1e3), "lateral_mm": med(np.linalg.norm(e - along[:, None] * ray, axis=1) * 1e3),
            "pct_under_50mm": round(float((err < 0.05).mean() * 100), 1), "pct_under_100mm": round(float((err < 0.1).mean() * 100), 1),
            "err_vs_other_hand_mm": med(np.linalg.norm(p - other, axis=1) * 1e3)}


def export(session: Path, out: Path, pose: str, extrinsics: str, raw_info: dict) -> dict:
    g = dict(np.load(out / "gsi_raw.npz"))
    N = len(g["frame"])
    ev = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "generated_by": "robomocap.hands.gsi",
          "hand_pose_source": pose, "extrinsics": extrinsics}

    # clock: GSI capture_time is the device clock of video_left_front.npz t_device
    v = np.load(session / "video_left_front.npz")
    k = np.clip(np.searchsorted(v["t_device"], g["t_device"]), 1, len(v["t_device"]) - 1)
    k = np.where(np.abs(v["t_device"][k - 1] - g["t_device"]) < np.abs(v["t_device"][k] - g["t_device"]), k - 1, k)
    dt = g["t_device"] - v["t_device"][k]
    matched = np.abs(dt) < MAX_DT
    t = v["t"][k] + dt
    ev["clock"] = {"gsi_frames": N, "video_frames": int(len(v["t"])), "matched": int(matched.sum()),
                   "video_frame_offset": int(np.median(k - np.arange(N))),
                   "dt_ms_median": round(float(np.median(dt[matched]) * 1e3), 2), "dt_ms_max": round(float(np.abs(dt[matched]).max() * 1e3), 2)}

    # our head camera: world <- left_front optical (mocap rig solve) -> world <- left_front FLU
    cz = np.load(session / "cameras_zup.npz")
    T_w_opt = cz["T_world_left_front"][k].astype(float)
    ok_cam = cz["valid_left_front"][k] & matched & np.isfinite(T_w_opt).all(axis=(1, 2))
    T_opt_flu = np.eye(4)
    T_opt_flu[:3, :3] = FLU_FROM_OPT.T
    T_w_lf_mocap = T_w_opt @ T_opt_flu

    # GSI rig extrinsics vs ours (view position / rotation in left_front FLU)
    ext, T_ours_view = {}, {}
    for vi, view in enumerate(g["views"]):
        view = str(view)
        if view == "left_front":
            continue
        Tv = cz[f"T_world_{view}"]
        sel = ok_cam & (k < len(Tv))                                          # view tracks can be shorter
        sel &= np.isfinite(Tv[np.minimum(k, len(Tv) - 1)]).all(axis=(1, 2))
        T_ours = np.linalg.inv(T_w_lf_mocap[sel]) @ (Tv[k[sel]].astype(float) @ T_opt_flu)
        T_ours = T_ours_view[view] = T_ours[len(T_ours) // 2]                 # rigid rig: any frame
        ext[view] = {"translation_diff_mm": round(float(np.linalg.norm(T_ours[:3, 3] - g["T_lf_view"][vi][:3, 3]) * 1e3), 1),
                     "rotation_diff_deg": round(float(angle_deg((T_ours[:3, :3].T @ g["T_lf_view"][vi][:3, :3])[None])[0]), 2),
                     "ours_t_flu_m": np.round(T_ours[:3, 3], 4).tolist(), "gsi_t_flu_m": np.round(g["T_lf_view"][vi][:3, 3], 4).tolist()}
    ev["rig_extrinsics_vs_ours"] = ext

    # SLAM vs mocap head trajectory: rigid (and similarity) fit of SLAM world into our Z-up world
    ok_slam = ok_cam & ~g["slam_extrapolated"] & np.isfinite(g["T_slam_lf"]).all(axis=(1, 2))
    T_w_lf_slam = np.full_like(T_w_lf_mocap, np.nan)
    ev["slam_vs_mocap"] = {"frames": int(ok_slam.sum()), "note": "no SLAM in this rrd"}
    if ok_slam.sum() >= 20:
        p_s, p_w = g["T_slam_lf"][ok_slam, :3, 3], T_w_lf_mocap[ok_slam, :3, 3]
        # rotation from the camera orientations (well constrained even when the head hardly moves), then translation
        T_w_s = pose_fit(g["T_slam_lf"][ok_slam], T_w_lf_mocap[ok_slam])
        T_pos, _ = umeyama(p_s, p_w, scale=False)                   # position-only fit, cross-check
        _, s_sim = umeyama(p_s, p_w, scale=True)
        T_w_lf_slam = T_w_s @ g["T_slam_lf"]
        pe = np.linalg.norm(T_w_lf_slam[ok_slam, :3, 3] - p_w, axis=1)
        re = angle_deg(np.einsum("nji,njk->nik", T_w_lf_slam[ok_slam, :3, :3], T_w_lf_mocap[ok_slam, :3, :3]))
        # drift: error growth when fitting on the first 20 s only
        first = np.flatnonzero(ok_slam)[t[ok_slam] - t[ok_slam][0] < 20]
        T_w_s0 = pose_fit(g["T_slam_lf"][first], T_w_lf_mocap[first])
        pe0 = np.linalg.norm((T_w_s0 @ g["T_slam_lf"][ok_slam])[:, :3, 3] - p_w, axis=1)
        ev["slam_vs_mocap"] = {
            "frames": int(ok_slam.sum()), "extrapolated": int(g["slam_extrapolated"].sum()),
            "ate_mm_rmse": round(float(np.sqrt((pe ** 2).mean()) * 1e3), 1), "ate_mm_median": med(pe * 1e3),
            "ate_mm_max": round(float(pe.max() * 1e3), 1), "rot_err_deg_median": round(float(np.median(re)), 2),
            "rot_err_deg_p90": round(float(np.percentile(re, 90)), 2), "similarity_scale": round(s_sim, 4),
            "gravity_tilt_deg": round(float(np.degrees(np.arccos(np.clip(T_w_s[2, 2], -1, 1)))), 2),
            "rotation_fit_vs_position_fit_deg": round(float(angle_deg((T_pos[:3, :3].T @ T_w_s[:3, :3])[None])[0]), 2),
            "fit_first_20s_ate_mm_median_last_10s": med(pe0[t[ok_slam] > t[ok_slam][-1] - 10] * 1e3),
            "T_world_slam": np.round(T_w_s, 6).tolist()}
    if pose == "slam" and not np.isfinite(T_w_lf_slam).any():
        raise SystemExit("--pose slam: this rrd has no SLAM")
    T_w_lf = T_w_lf_mocap if pose == "mocap" else T_w_lf_slam
    ok_pose = ok_cam if pose == "mocap" else ok_slam

    # hands: native MANO convention (left un-mirrored), world joints
    go = np.stack([g[f"{s}_global_orient"] for s in SIDES], 1)[:, :, None]      # (N,2,1,3,3) in left_front FLU
    hp = np.stack([g[f"{s}_hand_pose"] for s in SIDES], 1)                     # (N,2,15,3,3)
    hp[:, 0] = MX @ hp[:, 0] @ MX
    kp = np.stack([g[f"{s}_keypoints"] for s in SIDES], 1)                     # (N,2,21,3) FLU
    usable = np.stack([g[f"{s}_is_usable"] for s in SIDES], 1) & ok_pose[:, None]

    # GSI fuses the views with its own rig extrinsics, and its eye cameras sit ~20 mm from ours. With --extrinsics ours
    # a hand that an eye camera saw is moved by D = T_lf_eye(ours) @ T_lf_eye(gsi)^-1 (mean over the eyes that saw it).
    corrected = np.zeros((N, 2), bool)
    views, bv = list(map(str, g["views"])), list(map(str, g["bbox_views"]))
    D = {v: T_ours_view[v] @ np.linalg.inv(g["T_lf_view"][views.index(v)]) for v in ("left_eye", "right_eye")}
    ev["eye_correction"] = {v: {"t_mm_flu": np.round(d[:3, 3] * 1e3, 1).tolist(), "rot_deg": round(float(angle_deg(d[None, :3, :3])[0]), 2)}
                            for v, d in D.items()}
    if extrinsics == "ours" and not bool(g.get("has_bbox", True)):
        ev["eye_correction"]["applied"] = "no: rrd has no per-view hand detections; GSI extrinsics kept"
    elif extrinsics == "ours":
        for slot, side in enumerate(SIDES):
            P = g[f"{side}_bbox_present"]
            le, ri = P[:, bv.index("left_eye")], P[:, bv.index("right_eye")]
            for mask, Ds in ((le & ~ri, [D["left_eye"]]), (~le & ri, [D["right_eye"]]), (le & ri, [D["left_eye"], D["right_eye"]])):
                if not mask.any():
                    continue
                R = Rotation.from_matrix(np.stack([d[:3, :3] for d in Ds])).mean().as_matrix()
                kp[mask, slot] = kp[mask, slot] @ R.T + np.mean([d[:3, 3] for d in Ds], 0)
                go[mask, slot, 0] = R @ go[mask, slot, 0]
                corrected[mask, slot] = True
            ev["eye_correction"][f"{side}_frames_corrected_pct"] = round(float(corrected[usable[:, slot], slot].mean() * 100), 1)
    kp_w = to_world(T_w_lf, kp)
    kp_w_mocap = to_world(T_w_lf_mocap, kp)
    kp_w_slam = to_world(T_w_lf_slam, kp)

    # ground truth: mocap WristIn/WristOut midpoint, and the SMPL-X wrist joint
    m = np.load(session / "mocap_zup.npz", allow_pickle=True)
    names = list(m["marker_names"])
    gt = np.zeros((N, 2, 3))
    for slot, side in enumerate("LR"):
        mid = 0.5 * (m["markers_m"][:, names.index(f"{side}WristIn")] + m["markers_m"][:, names.index(f"{side}WristOut")])
        gt[:, slot] = np.stack([np.interp(t, m["t"], mid[:, a]) for a in range(3)], 1)
    sm = np.load(session / "smplx.npz", allow_pickle=True)
    j = np.clip(np.searchsorted(sm["t"], t), 1, len(sm["t"]) - 1)
    j = np.where(np.abs(sm["t"][j - 1] - t) < np.abs(sm["t"][j] - t), j - 1, j)
    sm_w = sm["T_world_wrist"][j][:, :, :3, 3].astype(float)
    sm_ok = sm["valid"][j] & (np.abs(sm["t"][j] - t) < 0.01)

    ev["hands"] = {}
    cam_c = T_w_lf_mocap[:, :3, 3]
    for slot, side in enumerate(SIDES):
        sel = usable[:, slot] & np.isfinite(gt[:, slot]).all(1) & np.isfinite(kp_w[:, slot, 0]).all(1)
        sel_s = sel & sm_ok & np.isfinite(sm_w[:, slot]).all(1)
        o = 1 - slot
        ev["hands"][side] = {
            "usable_pct": round(float(g[f"{side}_is_usable"].mean() * 100), 1),
            "detected_pct": round(float(g[f"{side}_is_detected"].mean() * 100), 1),
            "interpolated_pct": round(float(g[f"{side}_is_interpolated"].mean() * 100), 1),
            "wrist_vs_mocap_markers_pose_mocap": wrist_stats(kp_w_mocap[sel, slot, 0], gt[sel, slot], gt[sel, o], cam_c[sel]),
            "wrist_vs_mocap_markers_pose_slam": wrist_stats(kp_w_slam[sel & ok_slam, slot, 0], gt[sel & ok_slam, slot],
                                                            gt[sel & ok_slam, o], cam_c[sel & ok_slam]),
            "wrist_vs_smplx_wrist": wrist_stats(kp_w[sel_s, slot, 0], sm_w[sel_s, slot], sm_w[sel_s, o], cam_c[sel_s])}

    (out / "head").mkdir(exist_ok=True)
    np.savez_compressed(
        out / "head" / "hands.npz", t=t, frame_index=v["frame_index"][k], gsi_frame=g["frame"],
        slot_names=np.array(SIDES), T_world_cam=T_w_lf.astype(np.float32),
        T_world_cam_mocap=T_w_lf_mocap.astype(np.float32), T_world_cam_slam=T_w_lf_slam.astype(np.float32),
        global_orient=go.astype(np.float32), hand_pose=hp.astype(np.float32),
        betas=np.stack([g[f"{s}_betas"] for s in SIDES], 1).astype(np.float32),
        exists_3d=usable.astype(np.float32), eye_corrected=corrected, extrinsics=np.array(extrinsics),
        is_detected=np.stack([g[f"{s}_is_detected"] for s in SIDES], 1),
        is_interpolated=np.stack([g[f"{s}_is_interpolated"] for s in SIDES], 1),
        joints_cam=kp.astype(np.float32), joints_world_mano=kp_w.astype(np.float32),
        gt_wrist_world=gt.astype(np.float32), pose_source=np.array(pose),
        convention=np.array("native MANO per side, flat_hand_mean=True (absolute pose); global_orient and joints_cam "
                            "in GSI left_front FLU frame, T_world_cam = world <- left_front FLU"))
    ev["source"] = raw_info
    (out / "eval.json").write_text(json.dumps(ev, indent=1))

    c, s = ev["clock"], ev["slam_vs_mocap"]
    print(f"[clock] {c['matched']}/{c['gsi_frames']} GSI frames matched to video frames (offset {c['video_frame_offset']}, "
          f"dt median {c['dt_ms_median']} ms, max {c['dt_ms_max']} ms)")
    if "ate_mm_median" in s:
        print(f"[slam] vs mocap head: ATE median {s['ate_mm_median']} / rmse {s['ate_mm_rmse']} / max {s['ate_mm_max']} mm, "
          f"rot {s['rot_err_deg_median']} deg (p90 {s['rot_err_deg_p90']}), scale {s['similarity_scale']}, "
          f"gravity tilt {s['gravity_tilt_deg']} deg; fit on first 20 s -> last 10 s err {s['fit_first_20s_ate_mm_median_last_10s']} mm")
    for view, e in ext.items():
        print(f"[rig] {view:11} GSI vs our extrinsic: {e['translation_diff_mm']} mm, {e['rotation_diff_deg']} deg")
    for side, h in ev["hands"].items():
        a, b, cc = h["wrist_vs_mocap_markers_pose_mocap"], h["wrist_vs_mocap_markers_pose_slam"], h["wrist_vs_smplx_wrist"]
        print(f"[hand] {side:5} usable {h['usable_pct']}% | wrist vs markers: mocap pose {a.get('err3d_mm')} mm "
              f"(p90 {a.get('err3d_mm_p90')}, ray {a.get('along_ray_mm')}, lat {a.get('lateral_mm')}, other hand {a.get('err_vs_other_hand_mm')}), "
              f"SLAM pose {b.get('err3d_mm')} mm | vs SMPL-X wrist {cc.get('err3d_mm')} mm")
    return ev


# ---------------------------------------------------------------- release files

def rotvec(R: np.ndarray) -> np.ndarray:
    out = np.full(R.shape[:-2] + (3,), np.nan, np.float32)
    ok = np.isfinite(R).all(axis=(-1, -2))
    out[ok] = Rotation.from_matrix(R[ok]).as_rotvec()
    return out


def release(session: Path, out: Path) -> dict:
    """gsi_hand/hands_mano.npz (hands only, world + head camera) and gsi_hand/slam.npz (GSI SLAM, raw + aligned).
    Frames: world = canonical Z-up metres; cam = left_front OpenCV optical (as cameras_zup.npz / release cameras)."""
    h, g = np.load(out / "head" / "hands.npz"), np.load(out / "gsi_raw.npz")
    ev = json.loads((out / "eval.json").read_text())
    t, N = h["t"], len(h["t"])
    T_flu_opt = np.eye(4)
    T_flu_opt[:3, :3] = FLU_FROM_OPT
    T_w_cam = h["T_world_cam_mocap"].astype(float) @ T_flu_opt              # world <- left_front optical
    usable = h["exists_3d"] > 0
    go_w = np.einsum("nij,nsjk->nsik", h["T_world_cam_mocap"][:, :3, :3].astype(float), h["global_orient"][:, :, 0].astype(float))
    j_w = h["joints_world_mano"].astype(float)
    j_cam = h["joints_cam"].astype(float) @ FLU_FROM_OPT                    # FLU -> optical (row vectors)
    for a in (go_w, j_w, j_cam):
        a[~usable] = np.nan

    # agreement with the SMPL-X body wrist (position, and orientation after the per-hand constant MANO-root offset)
    sm = np.load(session / "smplx.npz", allow_pickle=True)
    k = np.clip(np.searchsorted(sm["t"], t), 1, len(sm["t"]) - 1)
    k = np.where(np.abs(sm["t"][k - 1] - t) < np.abs(sm["t"][k] - t), k - 1, k)
    sm_ok = sm["valid"][k] & (np.abs(sm["t"][k] - t) < 0.01)
    Tw = sm["T_world_wrist"][k].astype(float)                               # (N,2,4,4)
    dist = np.linalg.norm(j_w[:, :, 0] - Tw[:, :, :3, 3], axis=-1)
    dev = np.full((N, 2), np.nan)
    stats = {}
    for s in range(2):
        sel = usable[:, s] & sm_ok & np.isfinite(dist[:, s])
        if sel.sum() < 10:
            continue
        R_off = np.einsum("nji,njk->nik", Tw[sel, s, :3, :3], go_w[sel, s])
        U, _, Vt = np.linalg.svd(R_off.sum(0))
        R_c = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        dev[sel, s] = angle_deg(np.einsum("ij,njk->nik", R_c.T, R_off))
    consistent = usable & (dist < BODY_MAX_DIST) & (dev < BODY_MAX_DEV_DEG)
    for s, side in enumerate(SIDES):
        n = int(usable[:, s].sum())
        stats[side] = {"usable_pct": round(100 * n / N, 1),
                       "body_consistent_pct_of_usable": round(100 * float(consistent[:, s].sum()) / max(n, 1), 1),
                       "wrist_to_smplx_mm_median": med(dist[usable[:, s] & sm_ok, s] * 1e3)}

    betas = h["betas"].astype(np.float32)
    np.savez_compressed(
        out / "hands_mano.npz", t=t, frame_index=h["frame_index"], slot_names=np.array(SIDES),
        global_orient=rotvec(go_w), hand_pose=rotvec(h["hand_pose"].astype(float)),
        betas=betas, betas_median=np.nanmedian(np.where(usable[..., None], betas, np.nan), 0).astype(np.float32),
        wrist=j_w[:, :, 0].astype(np.float32), joints_world=j_w.astype(np.float32), joints_cam=j_cam.astype(np.float32),
        T_world_cam=T_w_cam.astype(np.float32),
        usable=usable, detected=h["is_detected"], interpolated=h["is_interpolated"],
        body_consistent=consistent, wrist_to_smplx_m=dist.astype(np.float32), wrist_dev_deg=dev.astype(np.float32),
        joint_names=np.array(["wrist", "thumb1", "thumb2", "thumb3", "thumb4", "index1", "index2", "index3", "index4",
                              "middle1", "middle2", "middle3", "middle4", "ring1", "ring2", "ring3", "ring4",
                              "pinky1", "pinky2", "pinky3", "pinky4"]),
        convention=np.array(
            "GSI hand tracking v2, 30 Hz head-camera frames. Native MANO per side (left = MANO_LEFT), flat_hand_mean=True "
            "(hand_pose absolute, axis-angle, 15x3). global_orient: axis-angle, world <- MANO root. wrist / joints_world: "
            "world (canonical Z-up, m), placed with the mocap head-camera pose T_world_cam (world <- left_front OpenCV "
            "optical). joints_cam: same joints in the left_front optical frame. NaN where not usable. body_consistent: "
            f"wrist within {BODY_MAX_DIST * 1e3:.0f} mm and {BODY_MAX_DEV_DEG:.0f} deg of the SMPL-X wrist."))

    rep = {"hands": stats}
    if "slam_t_device" in g.files and len(g["slam_t_device"]) >= 2 and "T_world_slam" in ev.get("slam_vs_mocap", {}):
        v = np.load(session / "video_left_front.npz")
        ts = g["slam_t_device"]
        T_ws = np.asarray(ev["slam_vs_mocap"]["T_world_slam"], float)
        T_raw = g["slam_T_slam_cam"]
        m = {k2: v2 for k2, v2 in ev["slam_vs_mocap"].items() if k2 != "T_world_slam"}
        np.savez_compressed(
            out / "slam.npz", t=np.interp(ts, v["t_device"], v["t"]), t_device=ts,
            T_slam_cam=T_raw.astype(np.float64), T_world_slam=T_ws, T_world_cam=(T_ws @ T_raw).astype(np.float64),
            metrics_json=np.array(json.dumps(m)),
            convention=np.array(
                "GSI visual-inertial SLAM, as delivered (slam/trajectory.txt). T_slam_cam: SLAM world <- left_front OpenCV "
                "optical camera, metres, gravity-aligned SLAM world with arbitrary yaw/origin. T_world_slam: rigid fit of "
                "the SLAM camera positions to the mocap head camera (whole session); T_world_cam = T_world_slam @ T_slam_cam. "
                "t: session timebase (s), t_device: device clock."))
        rep["slam"] = {k2: m.get(k2) for k2 in ("frames", "ate_mm_median", "ate_mm_rmse", "rot_err_deg_median",
                                                "fit_first_20s_ate_mm_median_last_10s")}
    else:
        (out / "slam.npz").unlink(missing_ok=True)
        rep["slam"] = None
    print(f"[release] hands_mano.npz {json.dumps(stats)}; slam.npz {json.dumps(rep['slam'])}")
    return rep


def import_bundle(bundle: Path, out: Path) -> tuple[Path, Path | None, Path | None]:
    """Unpack a GSI batch delivery into out/gsi/ (calibration, yield, intervals, batch results, trajectory).

    Returns (hands.rrd, slam trajectory or None, temporary dir to delete or None)."""
    tmp = None
    hand = bundle / "hand"
    tar = hand / "hand_v2_outputs.tar"
    if tar.is_file():
        tmp = out / "_bundle"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        subprocess.run(["tar", "xf", str(tar), "-C", str(tmp)], check=True)
        hand = tmp
    inner = hand / "hand" if (hand / "hand" / "save_rerun").is_dir() else hand
    rrd = inner / "save_rerun" / "hands.rrd"
    if not rrd.is_file():
        raise SystemExit(f"no hand/save_rerun/hands.rrd in {bundle}")
    gdir = out / "gsi"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True)
    if (inner / "calibration").is_dir():
        shutil.copytree(inner / "calibration", gdir / "calibration")
    for f in ("yield.json", "continuous_intervals.json"):
        if (inner / "save_rerun" / f).is_file():
            shutil.copy2(inner / "save_rerun" / f, gdir / f)
    for f in ("hand/gsi-batch-result.json", "slam/gsi-batch-result.json", "slam/trajectory.txt"):
        if (bundle / f).is_file():
            shutil.copy2(bundle / f, gdir / f.replace("/", "_"))
    traj = gdir / "slam_trajectory.txt"
    return rrd, (traj if traj.is_file() else None), tmp


def from_release(data_root: Path, rel: str, out: Path) -> dict:
    """head/hands.npz rebuilt from the released motions/hands_mano.npz, for sessions without a GSI delivery.

    Only the released (usable) frames exist, so registration and relabel see that subset; the camera-frame root
    is recovered as inv(R_world_cam) @ R_world_mano.
    """
    src = Path(data_root) / rel / "motions" / "hands_mano.npz"
    if not src.is_file():
        raise SystemExit(f"no {src}")
    z = np.load(src, allow_pickle=True)
    usable = z["usable"].astype(bool)
    go_w = Rotation.from_rotvec(np.nan_to_num(z["global_orient"].reshape(-1, 3))).as_matrix().reshape(*usable.shape, 3, 3)
    R_wc = z["T_world_cam"][:, :3, :3].astype(float)
    go_c = np.einsum("nji,nsjk->nsik", R_wc, go_w)
    hp = Rotation.from_rotvec(np.nan_to_num(z["hand_pose"].reshape(-1, 3))).as_matrix().reshape(*usable.shape, 15, 3, 3)
    head = out / "head"
    head.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(head / "hands.npz", t=z["t"], frame_index=z["frame_index"], slot_names=z["slot_names"],
                        T_world_cam=z["T_world_cam"], global_orient=go_c[:, :, None].astype(np.float32),
                        hand_pose=hp.astype(np.float32), betas=z["betas"], exists_3d=usable.astype(np.float32),
                        is_detected=z["detected"], is_interpolated=z["interpolated"], joints_cam=z["joints_cam"],
                        joints_world_mano=z["joints_world"], pose_source=np.array("release"),
                        convention=np.array("rebuilt from released motions/hands_mano.npz (usable frames only)"))
    shutil.copy2(src, out / "hands_mano.npz")
    return {"source": f"{rel}/motions/hands_mano.npz", "frames": int(len(z["t"])),
            "usable": {s: int(usable[:, k].sum()) for k, s in enumerate(z["slot_names"])}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="release path or original <date>/<primitive>/<session> (one session)")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--bundle", type=Path, help="GSI delivery dir: hand/hand_v2_outputs.tar (or hand/ tree), slam/trajectory.txt")
    ap.add_argument("--rrd", type=Path, help="hands.rrd (instead of --bundle)")
    ap.add_argument("--slam-traj", type=Path, help="GSI slam/trajectory.txt (the batch rrd has no /slam)")
    ap.add_argument("--stages", default="extract,export,release",
                    help="extract,export,release; or from-release (reuse the released hands_mano.npz, no delivery needed)")
    ap.add_argument("--extrinsics", choices=["ours", "gsi"], default="ours",
                    help="rig extrinsics for hands seen by the eye cameras: our calibration (default) or GSI's as delivered")
    ap.add_argument("--pose", choices=["mocap", "slam"], default="mocap",
                    help="head pose that places the hands in our world: mocap rig solve (default) or GSI SLAM aligned to it")
    args = ap.parse_args()

    rels = discover(args.data.resolve(), [args.session])
    if len(rels) != 1:
        raise SystemExit(f"{args.session!r} matches {len(rels)} sessions; give exactly one")
    session = (args.work.resolve() / rels[0])
    if not (session / "meta.json").is_file():
        raise SystemExit(f"no synced session at {session}")
    out = session / OUT_NAME
    out.mkdir(exist_ok=True)
    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    stages = args.stages.split(",")
    if stages == ["from-release"]:
        meta["from_release"] = from_release(args.data.resolve(), rels[0], out)
        meta_p.write_text(json.dumps(meta, indent=1))
        return
    tmp = None
    try:
        if "extract" in stages:
            rrd, traj = args.rrd, args.slam_traj
            if args.bundle:
                rrd, traj_b, tmp = import_bundle(args.bundle, out)
                traj = traj or traj_b
            if rrd is None:
                raise SystemExit("give --bundle or --rrd")
            meta["extract"] = extract(rrd, out, traj)
            meta_p.write_text(json.dumps(meta, indent=1))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    if "export" in stages:
        ev = export(session, out, args.pose, args.extrinsics, meta.get("extract", {}))
        meta["export"] = {k: ev[k] for k in ("hand_pose_source", "extrinsics", "clock", "slam_vs_mocap", "eye_correction")}
        meta_p.write_text(json.dumps(meta, indent=1))
    if "release" in stages:
        meta["release"] = release(session, out)
        meta_p.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
