"""Fit SMPL-X to a synced, canonicalised session: one body shape per participant, canonical Z-up output.

Uses the marker fit in robomocap/fit/core.py (3 stages: Nokov skeleton -> raw markers with data-driven marker
attachment -> all frames), run in the Nokov frame (mocap.npz), then rotated into meta['canonical'].

Shape: every take of one person shares one body. The participant betas are the median over that person's
per-session shape passes. The medians used for the release ship in robomocap/data/participant_shapes.json and
are used by default; ``shapes`` redoes the shape pass on the sessions in --work and pools them into
<work>/_shapes/participants.json, which then takes precedence. A participant in neither table gets a shape pass
on the session itself (shape_source 'own session shape pass').

Model: gender-specific per participant (manifest participant_gender, else metadata/participants.jsonl);
<ROBOMOCAP_MODELS>/smplx/SMPLX_{MALE,FEMALE,NEUTRAL}.npz (download from smpl-x.is.tue.mpg.de).

Hands: fingers are not observed by body markers, so hand poses are stored flat and flagged unobserved. The
wrist is observed (wrist + ?HandIn/Out markers); its global pose per frame is saved (T_world_wrist) with the
hand-marker offsets in the wrist frame, the anchor for MANO registration (robomocap.hands).

Wrists: after the fit the constant wrist rotation the markers cannot see is removed (correct_wrists). Which of
HandIn/HandOut is on the pinky side: the session's ACE-Ego-Hand output when present (<work>/ace_ego_hand/), else
IN_OUT_SIGN (both HandOut). GSI hands, when present (<work>/gsi_hand/hands_mano.npz, else the release's
motions/hands_mano.npz), arbitrate.

Second person (body1, HH takes): mocap_body1.npz is fitted the same way -> smplx_body1.npz, meta['smplx_body1'].
Body1 is the partner of Body0 in robomocap/data/body1_pairs.json; unknown partners get their own shape pass
(gender --gender, default neutral). No ego cameras, so the wrist In/Out sign comes from the wrist bend when decisive.

    python -m robomocap.fit.smplx run 'actions/*/P01/*' --device cuda
    python -m robomocap.fit.smplx body1 'actions/human_human_locomanipulation/*/*'
    python -m robomocap.fit.smplx shapes                          # re-pool participant shapes from <work>
    python -m robomocap.fit.smplx wrists <patterns> --force       # redo the wrist correction only
    python -m robomocap.fit.smplx legs <patterns>                 # opt-in leg twist correction (not in the release)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .. import paths
import numpy as np

from ..io.session import Session, discover, participants

MODEL_PATH = paths.MODELS
N_BETAS = 16
MIN_MARKERS = 20                 # frames with fewer visible markers are marked invalid
WRISTS = {"left": 20, "right": 21}
HAND_MARKERS = {"left": ("LHandIn", "LHandOut", "LWristIn", "LWristOut"),
                "right": ("RHandIn", "RHandOut", "RWristIn", "RWristOut")}
SOLE_VERTEX_CHECK_STRIDE = 30
SHIPPED_SHAPES = paths.CONFIG / "participant_shapes.json"


# ------------------------------------------------------------------ inputs

def solved_span(valid: np.ndarray) -> tuple[int, int]:
    """Longest run of solved Body0 frames, [a, b).

    Nokov writes one duplicated solved frame 0 and then, in some takes, a lead-in block of unsolved frames with
    every segment at the origin and zero quaternions. Those zeros are finite, so the fitter would take them as data.
    """
    d = np.diff(np.r_[0, valid.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if not len(starts):
        raise ValueError("no solved Body0 frames")
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def load_inputs(proc_dir: Path, body: str = "", max_frames: int | None = None):
    """(mocap, markers, segments, span): the solved span of mocap{body}.npz, as attach expects (mm, Nokov).

    max_frames truncates the span (smoke tests only)."""
    mo = np.load(proc_dir / f"mocap{body}.npz")
    if "markers_mm" not in mo.files:
        raise ValueError("no Body0 markers in mocap.npz")
    n = len(mo["markers_mm"])
    a, b = solved_span(mo["valid"][:n])
    if max_frames:
        b = min(b, a + int(max_frames))
    pos = mo["positions_mm"][a:b].astype(float)
    quat = mo["quaternions_xyzw"][a:b].astype(float)
    inval = ~mo["valid"][a:b]
    pos[inval], quat[inval] = np.nan, np.nan          # isolated gaps inside the span: masked, never zeros
    mk = mo["markers_mm"][a:b].astype(float)
    seg = SimpleNamespace(segment_names=list(mo["segment_names"]), parents=mo["parents"], positions=pos, quaternions=quat,
                          valid=mo["valid"][a:b], n_frames=b - a, n_segments=len(mo["segment_names"]))
    trc = SimpleNamespace(marker_names=list(mo["marker_names"]), positions=mk, n_frames=b - a, n_markers=len(mo["marker_names"]))
    return mo, trc, seg, (a, b, n)


def participant_gender(proc_dir: Path, data_root: Path, forced: str | None) -> tuple[str | None, str | None, str]:
    """(participant, gender, source). The participant (with corrections) is resolved by robomocap.sync.run."""
    meta = json.loads((proc_dir / "meta.json").read_text())
    who = (meta.get("participant") or "").lower() or None
    if forced:
        return who, forced, "--gender"
    s = Session(data_root, meta["session"])
    overridden = meta.get("participant_source") == "override"
    g = s.manifest.get("participant_gender")
    if g and not overridden:  # the manifest gender belongs to the mislabelled subject
        return who, str(g).lower(), "manifest"
    r = participants(data_root).get(who or "")
    if r and r.get("gender"):
        return who, str(r["gender"]).lower(), "participants.jsonl" + (" (participant override)" if overridden else "")
    return who, None, "unresolved"


def body1_participant(proc_dir: Path, data_root: Path, forced: str | None) -> tuple[str | None, str | None, str]:
    """(participant, gender, source) of the second person, from data/body1_pairs.json and participants.jsonl."""
    from ..io.participants import body1_for
    body0, _, _ = participant_gender(proc_dir, data_root, None)
    b1 = body1_for(json.loads((proc_dir / "meta.json").read_text())["source_session"], body0)
    who = b1["participant"] if b1 else None
    if forced:
        return who, forced, "--gender"
    r = participants(data_root).get(who or "")
    if r and r.get("gender"):
        return who, str(r["gender"]).lower(), f"body1_pairs.json (partner of {body0}), participants.jsonl"
    return who, "neutral", "default (second person unknown)"


def gsi_hands_file(data_root: Path, proc_dir: Path) -> Path | None:
    """GSI MANO hands: the session's own import, else the released motions/hands_mano.npz."""
    for p in (proc_dir / "gsi_hand" / "hands_mano.npz",
              data_root / json.loads((proc_dir / "meta.json").read_text())["session"] / "motions" / "hands_mano.npz"):
        if p.is_file():
            return p
    return None


# ------------------------------------------------------------------ passes (run in worker processes)

def shape_session(proc_dir: str, data_root: str, opts: dict) -> dict:
    from .attach import NOKOV_TO_SMPLX_JOINT, quat_to_matrix, solve_attachment
    from .core import FitConfig, fit_session

    proc_dir, data_root = Path(proc_dir), Path(data_root)
    meta = json.loads((proc_dir / "meta.json").read_text())
    res = {"session": meta["session"], "status": "failed"}
    body = opts.get("body", "")
    who, gender, src = participant_gender(proc_dir, data_root, opts.get("gender"))
    if body:
        who, gender, src = None, opts.get("gender") or "neutral", "--gender" if opts.get("gender") else "default (second person unknown)"
    res.update(participant=who, gender=gender, gender_source=src, body=body or "body0")
    if gender not in ("male", "female", "neutral"):
        return res | {"reason": f"gender {gender!r} ({src}); pass --gender"}
    try:
        _, trc, seg, _ = load_inputs(proc_dir, body, opts.get("max_frames"))
    except ValueError as e:
        return res | {"reason": str(e)}
    att = solve_attachment(trc, seg)
    cfg = FitConfig(n_betas=N_BETAS, gender=gender, shape_only=True, surface_weight=opts.get("surface", 0.0))
    t0 = time.time()
    r = fit_session(markers_mm=trc.positions, joints_mm=seg.positions, smplx_joint_of_marker=att.smplx_joint,
                    nokov_to_smplx_joint=np.array([NOKOV_TO_SMPLX_JOINT[n] for n in seg.segment_names]),
                    attach_residual_mm=att.residual_mm, marker_names=att.marker_names, model_path=str(MODEL_PATH),
                    segment_rotations=quat_to_matrix(seg.quaternions), cfg=cfg, device=opts["device"], verbose=False)
    return res | {"status": "ok", "betas": r.betas.tolist(), "seconds": round(time.time() - t0, 1)}


def fit_one(proc_dir: str, raw_root: str, betas: list, gender: str, opts: dict) -> dict:
    import torch
    import smplx
    from .attach import NOKOV_TO_SMPLX_JOINT, quat_to_matrix, solve_attachment
    from .core import FitConfig, fit_session, load_skeleton
    from scipy.spatial.transform import Rotation

    proc_dir = Path(proc_dir)
    meta = json.loads((proc_dir / "meta.json").read_text())
    t0 = time.time()
    res = {"session": meta["session"], "status": "failed"}
    body = opts.get("body", "")
    mo, trc, seg, (a, b, n_all) = load_inputs(proc_dir, body, opts.get("max_frames"))
    att = solve_attachment(trc, seg)
    cfg = FitConfig(n_betas=N_BETAS, gender=gender, betas_init=np.array(betas), freeze_betas=True,
                    surface_weight=opts.get("surface", 0.0))
    fr = fit_session(markers_mm=trc.positions, joints_mm=seg.positions, smplx_joint_of_marker=att.smplx_joint,
                     nokov_to_smplx_joint=np.array([NOKOV_TO_SMPLX_JOINT[n] for n in seg.segment_names]),
                     attach_residual_mm=att.residual_mm, marker_names=att.marker_names, model_path=str(MODEL_PATH),
                     segment_rotations=quat_to_matrix(seg.quaternions), cfg=cfg, device=opts["device"], verbose=False)
    n = len(fr.transl)
    visible = np.isfinite(trc.positions[:n, :, 0]).sum(axis=1)
    valid_span = (visible >= MIN_MARKERS) & seg.valid[:n]

    # Nokov metres -> canonical. transl moves the rest skeleton, so the pelvis is transl + J0(betas).
    can = meta.get("canonical") or {}
    R_c = np.array(can.get("R_canon_nokov", np.eye(3)))
    dev = torch.device(opts["device"])
    skel = load_skeleton(str(MODEL_PATH), gender, N_BETAS, dev)
    b_t = torch.as_tensor(fr.betas, dtype=torch.float32, device=dev)[None]
    J0 = skel.rest_joints(b_t)[0, 0].cpu().numpy()
    pelvis_n = fr.transl + J0
    pelvis_c = pelvis_n @ R_c.T
    transl_c = pelvis_c - J0
    go_c = (Rotation.from_matrix(R_c) * Rotation.from_rotvec(fr.global_orient)).as_rotvec()

    # Wrist global poses (canonical), for MANO registration later.
    T_wrist = np.zeros((n, 2, 4, 4), np.float32)
    with torch.no_grad():
        for s0 in range(0, n, 8192):
            s1 = min(n, s0 + 8192)
            pos, rot = skel.forward_kinematics(
                b_t.expand(s1 - s0, -1), torch.as_tensor(go_c[s0:s1], dtype=torch.float32, device=dev),
                torch.as_tensor(fr.body_pose[s0:s1], dtype=torch.float32, device=dev),
                torch.as_tensor(transl_c[s0:s1], dtype=torch.float32, device=dev))
            for k, j in enumerate(WRISTS.values()):
                T_wrist[s0:s1, k, :3, :3] = rot[:, j].cpu().numpy()
                T_wrist[s0:s1, k, :3, 3] = pos[:, j].cpu().numpy()
                T_wrist[s0:s1, k, 3, 3] = 1.0
    hand_offsets = {side: {m: fr.marker_offsets[att.marker_names.index(m)].tolist() for m in ms if m in att.marker_names
                           and att.smplx_joint[att.marker_names.index(m)] == WRISTS[side]} for side, ms in HAND_MARKERS.items()}

    # Mesh QC on a frame subset: sole height during foot contact (floor is the levelled Nokov origin).
    qc = {}
    idx = np.flatnonzero(valid_span)[:: SOLE_VERTEX_CHECK_STRIDE]
    if len(idx) > 10:
        model = smplx.create(str(MODEL_PATH), model_type="smplx", gender=gender, num_betas=N_BETAS, use_pca=False,
                             flat_hand_mean=True, batch_size=len(idx)).to(dev)
        with torch.no_grad():
            out = model(betas=b_t.expand(len(idx), -1),
                        global_orient=torch.as_tensor(go_c[idx], dtype=torch.float32, device=dev),
                        body_pose=torch.as_tensor(fr.body_pose[idx].reshape(len(idx), -1), dtype=torch.float32, device=dev),
                        transl=torch.as_tensor(transl_c[idx], dtype=torch.float32, device=dev))
        v = out.vertices.cpu().numpy()
        low = v[:, :, 2].min(axis=1)
        qc = {"lowest_vertex_mm": {"median": round(float(np.median(low) * 1000), 1), "p5": round(float(np.percentile(low, 5) * 1000), 1)},
              "frames_checked": int(len(idx))}
        one = smplx.create(str(MODEL_PATH), model_type="smplx", gender=gender, num_betas=N_BETAS, use_pca=False,
                           flat_hand_mean=True, batch_size=1).to(dev)
        with torch.no_grad():
            rest = one(betas=b_t).vertices[0].cpu().numpy()
        qc["stature_mm"] = round(float((rest[:, 1].max() - rest[:, 1].min()) * 1000), 1)

    # Back to the full mocap length: frames outside the solved span are NaN and invalid.
    def pad(x, fill=np.nan):
        out = np.full((n_all,) + x.shape[1:], fill, dtype=np.float32)
        out[a:a + len(x)] = x
        return out
    valid = np.zeros(n_all, bool)
    valid[a:a + n] = valid_span
    go_c, transl_c, pelvis_c, T_wrist = pad(go_c), pad(transl_c), pad(pelvis_c), pad(T_wrist)
    body_pose, rmse_all = pad(fr.body_pose), pad(fr.frame_rmse_mm)
    go_n, tr_n = pad(fr.global_orient), pad(fr.transl)
    rmse = fr.frame_rmse_mm
    np.savez_compressed(
        proc_dir / f"smplx{body}.npz",
        t=mo["t"][:n_all], frame_index=mo["frame_index"][:n_all], valid=valid, solved_span=np.array([a, a + n]),
        gender=gender, betas=fr.betas.astype(np.float32),
        global_orient=go_c, body_pose=body_pose, transl=transl_c, pelvis=pelvis_c,
        left_hand_pose=np.zeros((n_all, 15, 3), np.float32), right_hand_pose=np.zeros((n_all, 15, 3), np.float32),
        hands_observed=False, T_world_wrist=T_wrist, wrist_names=np.array(["left_wrist", "right_wrist"]),
        marker_names=np.array(fr.marker_names), marker_offsets=fr.marker_offsets.astype(np.float32),
        marker_joint=att.smplx_joint, marker_rmse_mm=fr.marker_rmse_mm.astype(np.float32),
        frame_rmse_mm=rmse_all,
        global_orient_nokov=go_n, transl_nokov=tr_n,
        surface_vertex=fr.surface_vertex if fr.surface_vertex is not None else np.full(len(fr.marker_names), -1),
        surface_rmse_mm=fr.surface_rmse_mm if fr.surface_rmse_mm is not None else np.full(len(fr.marker_names), np.nan),
    )
    ok = valid_span & np.isfinite(rmse)
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "generated_by": "robomocap.fit.smplx",
        "file": f"smplx{body}.npz", "gender": gender, "n_betas": N_BETAS, "betas_source": opts.get("betas_source", "participant median (robomocap/data/participant_shapes.json)"),
        "frame": "canonical (meta.canonical): Z-up metres; fitted in Nokov frame, global_orient/transl rotated, *_nokov kept",
        "pelvis": "transl + rest_joints(betas)[0] (transl is NOT the pelvis)",
        "hands": {"observed": False, "hand_pose": "flat (zeros, flat_hand_mean=True)",
                  "wrist_anchor": "T_world_wrist (F,2,4,4) canonical; hand-marker offsets in wrist frame below",
                  "hand_marker_offsets_m": hand_offsets},
        "marker_rmse_mm": {"median_frame": round(float(np.median(rmse[ok])), 2), "p95_frame": round(float(np.percentile(rmse[ok], 95)), 2)},
        "worst_markers": [f"{m} {e:.0f}mm" for m, e in sorted(zip(fr.marker_names, fr.marker_rmse_mm), key=lambda x: -x[1])[:5]],
        "valid_fraction": round(float(valid.mean()), 4), "qc": qc,
        "surface_term": ({"weight": opts.get("surface", 0.0), "marker_height_mm": cfg.marker_height_m * 1000,
                          "markers_on_surface": int((fr.surface_vertex >= 0).sum()),
                          "surface_rmse_mm_median": round(float(np.nanmedian(fr.surface_rmse_mm)), 2)}
                         if fr.surface_vertex is not None else None),
        "shape_source": opts.get("shape_source", "participant median"),
    }
    if body:
        summary["betas"] = fr.betas.round(5).tolist()
    meta["smplx" + body] = summary
    (proc_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    wc = correct_wrists(proc_dir, opts["device"], body, use_gsi=opts.get("use_gsi", True), gsi_file=opts.get("gsi_file"))
    return res | {"status": "ok", "seconds": round(time.time() - t0, 1), "wrists": wc,
                  **{k: summary[k] for k in ("marker_rmse_mm", "valid_fraction", "qc")}}



# ------------------------------------------------------------------ wrist orientation correction



# Which hand marker is on the pinky side. The Nokov names are mirrored between hands, NOT a
# medial/lateral convention: on session62 ACE-Ego-Hand put the pinky MCP next to LHandIn (83-87%
# of frames, all four head cameras) and next to RHandOut (97-100%). With the SMPL-X across-axis
# defined as index1 -> pinky1, (HandOut - HandIn) therefore points -x on the left and +x on the right.
# It is not fixed across sessions (session39: ACE puts the left pinky at LHandOut in 100% of frames), so
# when the session has ACE output its own majority is used (ace_in_out_sign); this table is the fallback.
# 2026-10-27: GSI vision hands put the left pinky at LHandOut on 71 of 72 sessions (right at RHandOut on 72 of 72),
# and the old left -1 gave a 125-170 deg median wrist bend on nearly every date, so both default to HandOut.
IN_OUT_SIGN = {"left": +1, "right": +1}
ACE_SIGN_MIN_FRAMES, ACE_SIGN_MIN_AGREE = 200, 0.8
BEND_DECISIVE_DEG = 45.0          # second person only: min bend gap to pick the In/Out sign by bend


def ace_in_out_sign(proc_dir: Path, side: str) -> dict | None:
    """Pinky-side marker from ACE-Ego-Hand (<session>/ace_ego_hand/<cam>/hands.npz), pooled over cameras.

    Sign of (HandOut - HandIn) . (pinky MCP - index MCP) per frame: +1 means the pinky is at HandOut.
    Returns None without ACE output or without a clear majority."""
    files = sorted((proc_dir / "ace_ego_hand").glob("*/hands.npz"))
    if not files:
        return None
    mz = np.load(proc_dir / "mocap_zup.npz")
    names, tm = list(mz["marker_names"]), mz["t"]
    pre = "L" if side == "left" else "R"
    if f"{pre}HandIn" not in names or f"{pre}HandOut" not in names:
        return None
    d = []
    for f in files:
        a = np.load(f)
        slot = list(a["slot_names"]).index(side)
        ok = a["exists_3d"][:, slot] > 0.5
        idx = np.clip(np.searchsorted(tm, a["t"][ok]), 0, len(tm) - 1)
        v = mz["markers_m"][idx, names.index(f"{pre}HandOut")] - mz["markers_m"][idx, names.index(f"{pre}HandIn")]
        J = a["joints_world_mano"][ok, slot]
        d.append(np.einsum("ij,ij->i", v, J[:, 17] - J[:, 5]))             # OpenPose-21: 5 index MCP, 17 pinky MCP
    d = np.concatenate(d)
    d = d[np.isfinite(d)]
    if len(d) < ACE_SIGN_MIN_FRAMES:
        return None
    frac_out = float((d > 0).mean())
    agree = max(frac_out, 1 - frac_out)
    if agree < ACE_SIGN_MIN_AGREE:
        return None
    return {"sign": 1 if frac_out > 0.5 else -1, "agree": round(agree, 3), "frames": int(len(d)), "cameras": [f.parent.name for f in files]}

GSI_INLIER_DEG = 30.0        # GSI vs SMPL-X wrist: sample agrees with the constant offset
GSI_MIN_FRAMES = 150         # GSI offset usable only with this many inliers ...
GSI_MIN_INLIER_FRAC = 0.4    # ... this inlier fraction ...
GSI_MAX_SPREAD_DEG = 20.0    # ... and this median inlier deviation
GSI_AGREE_DEG = 45.0         # a marker Q within this of the GSI Q is taken as confirmed


def gsi_wrist_offset(f: Path | None, side: str, sm: dict) -> dict | None:
    """Constant rotation Q with R_wrist @ Q ~= R_gsi_hand, from gsi_hand/hands_mano.npz (camera-based, independent
    of the markers; <work>/gsi_hand/hands_mano.npz or the release motions/hands_mano.npz). Robust to marker-swap stretches: best of random hypotheses by inlier count, then chordal mean
    of the inliers. Returns None without GSI output; 'reliable' says whether it may arbitrate."""
    from scipy.spatial.transform import Rotation
    if f is None or not Path(f).is_file():
        return None
    g = np.load(f, allow_pickle=True)
    slot = [i for i, s in enumerate(g["slot_names"]) if side in str(s)]
    if not slot:
        return None
    k = slot[0]
    us = g["usable"][:, k].astype(bool) & np.isfinite(g["global_orient"][:, k]).all(1)
    t, ts = sm["t"], g["t"][us]
    idx = np.clip(np.searchsorted(t, ts), 1, len(t) - 1)
    idx = np.where(np.abs(t[idx - 1] - ts) < np.abs(t[idx] - ts), idx - 1, idx)
    ok = (np.abs(t[idx] - ts) < 0.02) & sm["valid"][idx].astype(bool)
    Rw = sm["T_world_wrist"][idx[ok], 0 if side == "left" else 1, :3, :3].astype(float)
    ok_w = np.isfinite(Rw).all((1, 2))
    Rg = Rotation.from_rotvec(g["global_orient"][us, k][ok][ok_w].astype(float)).as_matrix()
    D = np.einsum("nji,njk->nik", Rw[ok_w], Rg)                                   # R_wrist^T @ R_gsi
    if len(D) < GSI_MIN_FRAMES:
        return {"reliable": False, "frames": int(len(D)), "reason": "too few GSI frames"}
    D = D[np.random.default_rng(0).permutation(len(D))[:3000]]
    best, best_n = None, -1
    for H in D[:64]:
        n = int((_ang(np.einsum("ji,njk->nik", H, D)) < GSI_INLIER_DEG).sum())
        if n > best_n:
            best, best_n = H, n
    Q = best
    for _ in range(3):
        inl = _ang(np.einsum("ji,njk->nik", Q, D)) < GSI_INLIER_DEG
        Q = _chordal(D[inl])
    dev = _ang(np.einsum("ji,njk->nik", Q, D))
    inl = dev < GSI_INLIER_DEG
    frac, spread = float(inl.mean()), float(np.median(dev[inl]))
    reliable = inl.sum() >= GSI_MIN_FRAMES and frac >= GSI_MIN_INLIER_FRAC and spread <= GSI_MAX_SPREAD_DEG
    return {"Q": Q, "reliable": bool(reliable), "frames": int(len(D)), "inlier_frac": round(frac, 3),
            "inlier_spread_deg": round(spread, 2)}


HAND_JOINTS = {"left": {"wrist": 20, "index1": 25, "middle1": 28, "pinky1": 31, "bp": 19, "elbow": 18, "bp_elbow": 17},
               "right": {"wrist": 21, "index1": 40, "middle1": 43, "pinky1": 46, "bp": 20, "elbow": 19, "bp_elbow": 18}}


def _frame(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Right-handed frames (N,3,3), columns [x, y_orth, z], from an across- and an along-axis."""
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y - np.einsum("ni,ni->n", y, x)[:, None] * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _chordal(Rs: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rs.sum(axis=0))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def _ang(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def correct_wrists(proc_dir: Path, device: str = "cpu", body: str = "", sign_table: dict | None = None,
                   use_gsi: bool = True, gsi_file: Path | None = None) -> dict:
    """Remove the per-session constant wrist rotation the marker fit cannot see (gauge freedom).

    A marker on the wrist is m = p + R_wrist @ offset with a constant offset, so R_wrist @ Q with
    Q^T @ offset fits identically for any constant Q: the fit left each hand at an arbitrary fixed
    rotation (75 / 38 deg on session62). Q is recovered from the hand frame the four wrist/hand
    markers span (across: HandIn->HandOut, along: wrist-marker mid -> hand-marker mid) against the
    SMPL-X hand frame (index1->pinky1, wrist->middle1, flat fingers), both in the wrist frame.
    Applied as body_pose_wrist <- body_pose_wrist @ Q, T_world_wrist <- R @ Q, and offsets of markers
    on the wrist joint <- Q^T @ offset, so every predicted marker is unchanged. Which of In/Out is
    on the pinky side comes from the session's ACE-Ego-Hand output when present (ace_in_out_sign), else
    IN_OUT_SIGN; the opposite sign is still evaluated and reported as a diagnostic (a bend-based choice
    picked the wrong left sign on session62). When the GSI hands file (gsi_file) is reliable, GSI arbitrates
    (gsi_wrist_offset): marker Q kept if confirmed, other sign if only that is confirmed, else the GSI Q.
    """
    import torch
    import smplx
    from scipy.spatial.transform import Rotation

    sm = dict(np.load(proc_dir / f"smplx{body}.npz", allow_pickle=True))
    mz = np.load(proc_dir / f"mocap{body}_zup.npz")
    names = list(mz["marker_names"])
    row_of = {int(v): i for i, v in enumerate(mz["markers_frame_index"])}
    valid = sm["valid"].astype(bool)
    sel = np.flatnonzero(valid)[::10][:1500]
    rows = np.array([row_of.get(int(sm["frame_index"][k]), -1) for k in sel])
    sel, rows = sel[rows >= 0], rows[rows >= 0]
    n = len(sel)
    model = smplx.create(str(MODEL_PATH), model_type="smplx", gender=str(sm["gender"]), num_betas=len(sm["betas"]),
                         use_pca=False, flat_hand_mean=True, batch_size=n).to(device)
    with torch.no_grad():
        J = model(betas=torch.as_tensor(sm["betas"], dtype=torch.float32, device=device)[None].expand(n, -1),
                  global_orient=torch.as_tensor(sm["global_orient"][sel], dtype=torch.float32, device=device),
                  body_pose=torch.as_tensor(sm["body_pose"][sel].reshape(n, -1), dtype=torch.float32, device=device),
                  transl=torch.as_tensor(sm["transl"][sel], dtype=torch.float32, device=device)).joints.cpu().numpy()

    with torch.no_grad():
        J0 = smplx.create(str(MODEL_PATH), model_type="smplx", gender=str(sm["gender"]), num_betas=len(sm["betas"]),
                          use_pca=False, flat_hand_mean=True, batch_size=1)(
            betas=torch.as_tensor(sm["betas"], dtype=torch.float32)[None]).joints[0].numpy()
    report = {}
    body_pose = sm["body_pose"].copy()
    T_wrist = sm["T_world_wrist"].copy()
    offsets = sm["marker_offsets"].copy()
    for slot, side in enumerate(("left", "right")):
        hj = HAND_JOINTS[side]
        pre = "L" if side == "left" else "R"
        need = [f"{pre}HandIn", f"{pre}HandOut", f"{pre}WristIn", f"{pre}WristOut"]
        if not all(m in names for m in need):
            report[side] = {"status": "hand/wrist markers missing"}
            continue
        hi, ho, wi, wo = (mz["markers_m"][rows, names.index(m)].astype(float) for m in need)
        ok = np.isfinite(hi).all(1) & np.isfinite(ho).all(1) & np.isfinite(wi).all(1) & np.isfinite(wo).all(1)
        if ok.sum() < 50:
            report[side] = {"status": f"only {int(ok.sum())} frames with all four hand/wrist markers"}
            continue
        Rw = sm["T_world_wrist"][sel[ok], slot, :3, :3].astype(float)
        S = _frame(J[ok, hj["pinky1"]] - J[ok, hj["index1"]], J[ok, hj["middle1"]] - J[ok, hj["wrist"]])
        S_loc = _chordal(np.einsum("nji,njk->nik", Rw, S))                    # constant (flat hand is rigid)
        along = (hi[ok] + ho[ok]) / 2 - (wi[ok] + wo[ok]) / 2
        L_wrist = Rotation.from_rotvec(sm["body_pose"][sel[ok], hj["bp"]]).as_matrix()
        cands = {}
        for sign in (+1, -1):
            Mk = _frame(sign * (ho[ok] - hi[ok]), along)
            Mk_loc = np.einsum("nji,njk->nik", Rw, Mk)
            M = _chordal(Mk_loc)
            spread = float(np.median(_ang(np.einsum("ji,njk->nik", M, Mk_loc))))
            Q = M @ S_loc.T
            bend = float(np.median(_ang(np.einsum("nij,jk->nik", L_wrist, Q))))  # corrected local wrist rotation
            cands[sign] = {"sign": sign, "Q": Q, "spread": spread, "bend": bend}
        ace = None if body else ace_in_out_sign(proc_dir, side)    # ACE sees only the ego subject
        sign_used = ace["sign"] if ace else (sign_table or IN_OUT_SIGN)[side]
        by_bend = False
        if body and abs(cands[-sign_used]["bend"] - cands[sign_used]["bend"]) > BEND_DECISIVE_DEG:
            # No cameras on the second person: take the sign with the plausible wrist bend when the gap is decisive
            # (ACE and bend agreed by ~100 deg on 6 of 8 ego hands).
            sign_used = min(cands, key=lambda k: cands[k]["bend"])
            by_bend = True
        # GSI arbitration: keep the marker Q when GSI confirms it (markers are more precise), take the other
        # sign when only that one is confirmed, and the GSI Q itself when neither marker candidate is.
        gsi = None if body or not use_gsi else gsi_wrist_offset(gsi_file, side, sm)
        q_source, gsi_rep = "markers", None
        if gsi and gsi["reliable"]:
            to_gsi = {s: float(_ang((cands[s]["Q"].T @ gsi["Q"])[None])[0]) for s in cands}
            gsi_rep = {k: v for k, v in gsi.items() if k != "Q"} | {
                "marker_Q_to_gsi_deg": {str(s): round(v, 1) for s, v in to_gsi.items()}}
            if to_gsi[sign_used] <= GSI_AGREE_DEG:
                q_source = "markers (GSI confirms)"
            elif to_gsi[-sign_used] <= GSI_AGREE_DEG:
                sign_used, q_source = -sign_used, "markers (sign flipped by GSI)"
            else:
                Qg = gsi["Q"]
                bend_g = float(np.median(_ang(np.einsum("nij,jk->nik", L_wrist, Qg))))
                cands[0] = {"sign": sign_used, "Q": Qg, "spread": cands[sign_used]["spread"], "bend": bend_g}
                q_source = "gsi (no marker candidate within %.0f deg)" % GSI_AGREE_DEG
        elif gsi:
            gsi_rep = {k: v for k, v in gsi.items() if k != "Q"}
            q_source = "markers (GSI not reliable)"
        best, other = (cands[0] if 0 in cands else cands[sign_used]), cands[-sign_used]
        Q = best["Q"]
        # before / after: angle between SMPL-X and marker hand frames in the world
        Mk_w = _frame(best["sign"] * (ho[ok] - hi[ok]), along)
        before = _ang(np.einsum("nji,njk->nik", S, Mk_w))
        S_after = np.einsum("nij,jk,kl->nil", Rw, Q, S_loc)
        after = _ang(np.einsum("nji,njk->nik", S_after, Mk_w))

        L_all = Rotation.from_rotvec(body_pose[:, hj["bp"]].astype(float)).as_matrix()
        fin = np.isfinite(body_pose[:, hj["bp"]]).all(1)
        body_pose[fin, hj["bp"]] = Rotation.from_matrix(L_all[fin] @ Q).as_rotvec().astype(np.float32)
        T_wrist[fin, slot, :3, :3] = (T_wrist[fin, slot, :3, :3].astype(float) @ Q).astype(np.float32)
        on_wrist = sm["marker_joint"] == hj["wrist"]
        offsets[on_wrist] = (offsets[on_wrist].astype(float) @ Q).astype(np.float32)      # row form of Q^T @ offset

        # Step 2: the forearm twist has the same gauge freedom (twisting about the forearm axis does not
        # move the wrist, and the WristIn/Out markers ride on the forearm). After step 1 that shows up as
        # a constant axial twist in the wrist joint, which real wrists do not have. Move the median twist
        # into the elbow (forearm) and out of the wrist: wrist world orientation and position unchanged,
        # forearm-marker offsets counter-rotated, so every predicted marker is unchanged.
        a_f = J0[hj["wrist"]] - J0[hj["elbow"]]
        a_f /= np.linalg.norm(a_f)
        Lw = Rotation.from_rotvec(body_pose[fin, hj["bp"]].astype(float))
        qw = Lw.as_quat()
        tw = 2 * np.arctan2(qw[:, :3] @ a_f, qw[:, 3])
        tw = (tw + np.pi) % (2 * np.pi) - np.pi
        theta = float(np.median(tw))
        Tf = Rotation.from_rotvec(theta * a_f).as_matrix()
        Le = Rotation.from_rotvec(body_pose[fin, hj["bp_elbow"]].astype(float)).as_matrix()
        body_pose[fin, hj["bp_elbow"]] = Rotation.from_matrix(Le @ Tf).as_rotvec().astype(np.float32)
        body_pose[fin, hj["bp"]] = Rotation.from_matrix(Tf.T @ Lw.as_matrix()).as_rotvec().astype(np.float32)
        on_fore = sm["marker_joint"] == hj["elbow"]
        offsets[on_fore] = (offsets[on_fore].astype(float) @ Tf).astype(np.float32)
        qw2 = Rotation.from_rotvec(body_pose[fin, hj["bp"]].astype(float)).as_quat()
        tw2 = 2 * np.arctan2(qw2[:, :3] @ a_f, qw2[:, 3])
        tw2 = (tw2 + np.pi) % (2 * np.pi) - np.pi
        forearm = {"twist_moved_deg": round(float(np.degrees(theta)), 2),
                   "wrist_twist_deg_after": {"median": round(float(np.degrees(np.median(tw2))), 2),
                                             "iqr": [round(float(np.degrees(v)), 1) for v in np.percentile(tw2, [25, 75])]},
                   "wrist_total_deg_median_after": round(float(np.median(Rotation.from_rotvec(body_pose[fin, hj["bp"]].astype(float)).magnitude()) * 57.2958), 1),
                   "markers_on_forearm": [m for m, w in zip(sm["marker_names"], on_fore) if w]}
        report[side] = {"status": "corrected", "Q_deg": round(float(_ang(Q[None])[0]), 2),
                        "Q_rotvec": np.round(Rotation.from_matrix(Q).as_rotvec(), 5).tolist(),
                        "in_out_sign": best["sign"], "q_source": q_source, "gsi": gsi_rep,
                        "wrist_bend_deg_median": round(best["bend"], 1),
                        "opposite_sign_bend_deg": round(other["bend"], 1),
                        "in_out_convention": "pinky side = " + ("HandIn" if sign_used < 0 else "HandOut")
                                             + (f" (this session's ACE, {ace['agree']:.0%} of {ace['frames']} frames)" if ace
                                                else " (smaller wrist bend, no ACE output)" if by_bend
                                                else " (default IN_OUT_SIGN, no ACE output)"),
                        "marker_frame_spread_deg": round(best["spread"], 2),
                        "hand_vs_marker_frame_deg": {"before": round(float(np.median(before)), 2),
                                                     "after": round(float(np.median(after)), 2)},
                        "markers_on_wrist": [m for m, w in zip(sm["marker_names"], on_wrist) if w],
                        "forearm_twist": forearm, "frames_used": int(ok.sum())}
    sm.update(body_pose=body_pose, T_world_wrist=T_wrist, marker_offsets=offsets)
    np.savez_compressed(proc_dir / f"smplx{body}.npz", **sm)
    meta = json.loads((proc_dir / "meta.json").read_text())
    if "smplx" + body in meta:
        meta["smplx" + body]["wrist_correction"] = report | {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "constant wrist rotation (marker-fit gauge freedom) removed; marker predictions unchanged"}
        (proc_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return report


LEG_JOINTS = {"left": {"hip": 1, "knee": 4, "ankle": 7}, "right": {"hip": 2, "knee": 5, "ankle": 8}}


def _twist(rotvec: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Signed twist angle (rad) of local rotations about a unit axis (swing-twist)."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_rotvec(rotvec.astype(float)).as_quat()
    tw = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
    return (tw + np.pi) % (2 * np.pi) - np.pi


def correct_legs(proc_dir: Path, body: str = "") -> dict:
    """Remove the per-session constant thigh and shank twist the marker fit cannot see (gauge freedom).

    Twisting the thigh by a constant Q_t about its own bone (hip -> knee) does not move the knee, and the
    markers on the thigh (Thigh, Knee) ride on it, so hip <- hip @ Q_t, knee <- Q_t^T @ knee and thigh-marker
    offsets <- Q_t^T @ offset leave every joint and predicted marker unchanged; the same holds for the shank
    (knee -> ankle; KneeIn, Shin) with knee <- knee @ Q_s, ankle <- Q_s^T @ ankle. The fit left an arbitrary
    constant there (median knee axial twist > 30 deg in ~30% of sessions). Q_s sets the median ankle rotation
    about the shank axis to 0 and Q_t the median knee axial twist to 0; the hip keeps the leg's real
    rotation. Frame-to-frame twist is not a gauge freedom and is left alone.
    """
    import torch
    import smplx
    from scipy.spatial.transform import Rotation

    sm = dict(np.load(proc_dir / f"smplx{body}.npz", allow_pickle=True))
    with torch.no_grad():
        mdl = smplx.create(str(MODEL_PATH), model_type="smplx", gender=str(sm["gender"]), num_betas=len(sm["betas"]),
                           use_pca=False, flat_hand_mean=True, batch_size=1)
        J0 = mdl(betas=torch.as_tensor(sm["betas"], dtype=torch.float32)[None]).joints[0].numpy().astype(float)
    parents = mdl.parents.numpy()
    body_pose = sm["body_pose"].copy()
    offsets = sm["marker_offsets"].copy()
    mj = np.asarray(sm["marker_joint"])
    fin = sm["valid"].astype(bool) & np.isfinite(body_pose).all((1, 2))
    sub = np.flatnonzero(fin)[::10]

    def markers(bp, off):
        """World markers on the subsample: joint + R_global @ offset (pelvis frame is unchanged, so it is left out)."""
        n = len(sub)
        aa = np.zeros((n, 22, 3))
        aa[:, 1:22] = bp[sub]
        Rl = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(n, 22, 3, 3)
        Rg, P = np.zeros_like(Rl), np.zeros((n, 22, 3))
        for j in range(22):
            p = parents[j]
            if p < 0:
                Rg[:, j], P[:, j] = Rl[:, j], J0[j]
            else:
                Rg[:, j] = Rg[:, p] @ Rl[:, j]
                P[:, j] = P[:, p] + np.einsum("nij,j->ni", Rg[:, p], J0[j] - J0[p])
        k = mj < 22
        return P[:, mj[k]] + np.einsum("nmij,mj->nmi", Rg[:, mj[k]], off[k].astype(float))

    before = markers(body_pose, offsets)
    report = {}
    for side, lj in LEG_JOINTS.items():
        hip, knee, ankle = lj["hip"], lj["knee"], lj["ankle"]
        a_t = J0[knee] - J0[hip]
        a_t /= np.linalg.norm(a_t)
        a_s = J0[ankle] - J0[knee]
        a_s /= np.linalg.norm(a_s)
        H, K, A = (Rotation.from_rotvec(body_pose[fin, j - 1].astype(float)).as_matrix() for j in (hip, knee, ankle))
        tw0 = {n: float(np.degrees(np.median(_twist(body_pose[fin, j - 1], ax))))
               for n, j, ax in (("hip", hip, a_t), ("knee", knee, a_s), ("ankle", ankle, a_s))}
        s = float(np.median(_twist(body_pose[fin, ankle - 1], a_s)))
        Qs = Rotation.from_rotvec(s * a_s).as_matrix()
        t = 0.0
        for _ in range(6):  # median knee twist about the shank axis -> 0
            Qt = Rotation.from_rotvec(t * a_t).as_matrix()
            Kn = np.einsum("ji,njk,kl->nil", Qt, K, Qs)
            r = float(np.median(_twist(Rotation.from_matrix(Kn).as_rotvec(), a_s)))
            if abs(r) < 1e-4:
                break
            t += r / float(a_t @ a_s)
        Qt = Rotation.from_rotvec(t * a_t).as_matrix()
        body_pose[fin, hip - 1] = Rotation.from_matrix(H @ Qt).as_rotvec().astype(np.float32)
        body_pose[fin, knee - 1] = Rotation.from_matrix(np.einsum("ji,njk,kl->nil", Qt, K, Qs)).as_rotvec().astype(np.float32)
        body_pose[fin, ankle - 1] = Rotation.from_matrix(np.einsum("ji,njk->nik", Qs, A)).as_rotvec().astype(np.float32)
        offsets[mj == hip] = (offsets[mj == hip].astype(float) @ Qt).astype(np.float32)
        offsets[mj == knee] = (offsets[mj == knee].astype(float) @ Qs).astype(np.float32)
        tw1 = {n: float(np.degrees(np.median(_twist(body_pose[fin, j - 1], ax))))
               for n, j, ax in (("hip", hip, a_t), ("knee", knee, a_s), ("ankle", ankle, a_s))}
        report[side] = {"thigh_twist_moved_deg": round(np.degrees(t), 2), "shank_twist_moved_deg": round(np.degrees(s), 2),
                        "median_twist_deg_before": {k: round(v, 1) for k, v in tw0.items()},
                        "median_twist_deg_after": {k: round(v, 1) for k, v in tw1.items()},
                        "markers_on_thigh": [m for m, w in zip(sm["marker_names"], mj == hip) if w],
                        "markers_on_shank": [m for m, w in zip(sm["marker_names"], mj == knee) if w]}
    moved = np.linalg.norm(markers(body_pose, offsets) - before, axis=-1)
    report["marker_change_mm_max"] = round(float(np.nanmax(moved) * 1000), 3)
    sm.update(body_pose=body_pose, marker_offsets=offsets)
    np.savez_compressed(proc_dir / f"smplx{body}.npz", **sm)
    meta = json.loads((proc_dir / "meta.json").read_text())
    if "smplx" + body in meta:
        meta["smplx" + body]["leg_correction"] = report | {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "constant thigh / shank twist (marker-fit gauge freedom) removed; marker predictions unchanged"}
        (proc_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return report

# ------------------------------------------------------------------ driver


# ------------------------------------------------------------------ driver

def run_pool(fn, jobs: int, items: list, label: str) -> list:
    out = []
    with cf.ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(fn, *args): args[0] for args in items}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                r = {"session": str(futs[f]), "status": "failed", "reason": f"{type(e).__name__}: {e}"}
            out.append(r)
            if r["status"] == "ok":
                extra = ""
                if "marker_rmse_mm" in r:
                    q = r.get("qc", {})
                    extra = (f" rmse {r['marker_rmse_mm']['median_frame']:.1f} mm (p95 {r['marker_rmse_mm']['p95_frame']:.1f})"
                             f" valid {r['valid_fraction']:.0%} lowest vertex {q.get('lowest_vertex_mm', {}).get('median')} mm")
                print(f"  {label} [{i}/{len(items)}] {r['session']:52} ok {r.get('seconds')}s{extra}", flush=True)
            else:
                print(f"  {label} [{i}/{len(items)}] {r['session']:52} FAILED: {r.get('reason')}", flush=True)
    return out


def pool_participants(shapes: list[dict], data_root: Path, out: Path) -> dict:
    """Median betas per (participant, gender), SMPL-X stature vs listed height as a check -> out/participants.json."""
    import torch
    import smplx
    table = participants(data_root)
    by = defaultdict(list)
    for s in shapes:
        if s["status"] == "ok":
            by[(s["participant"], s["gender"])].append(s)
    parts = {}
    for (who, gender), ss in sorted(by.items(), key=lambda x: str(x[0])):
        B = np.array([s["betas"] for s in ss])
        med = np.median(B, axis=0)
        model = smplx.create(str(MODEL_PATH), model_type="smplx", gender=gender, num_betas=N_BETAS, use_pca=False,
                             flat_hand_mean=True, batch_size=len(B) + 1)
        with torch.no_grad():
            v = model(betas=torch.as_tensor(np.vstack([med, B]), dtype=torch.float32)).vertices.numpy()
        stature = (v[:, :, 1].max(axis=1) - v[:, :, 1].min(axis=1)) * 1000
        listed = (table.get(who or "") or {}).get("height_cm")
        parts[f"{who}/{gender}"] = {
            "participant": who, "gender": gender, "sessions": len(ss), "betas": med.tolist(),
            "stature_mm": round(float(stature[0]), 1),
            "stature_mm_per_session": {"median": round(float(np.median(stature[1:])), 1), "spread": round(float(np.ptp(stature[1:])), 1)},
            "listed_height_cm": listed,
            "stature_minus_listed_mm": round(float(stature[0] - listed * 10), 1) if listed else None,
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "participants.json").write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                                                       "participants": parts}, indent=2) + "\n")
    print(f"\n{'participant/gender':28} {'n':>3}  stature mm  (per-session spread)  listed cm  diff mm")
    for k, p in parts.items():
        print(f"{k:28} {p['sessions']:>3}  {p['stature_mm']:9.1f}  ({p['stature_mm_per_session']['spread']:6.1f})"
              f"            {p['listed_height_cm']}  {p['stature_minus_listed_mm']}")
    return parts


def participant_table(work: Path) -> tuple[dict, str]:
    """Pooled shapes: <work>/_shapes/participants.json if present, else the released medians."""
    p = work / "_shapes" / "participants.json"
    p = p if p.is_file() else SHIPPED_SHAPES
    src = "participant median (" + ("<work>/_shapes/participants.json" if p != SHIPPED_SHAPES else
                                    "robomocap/data/participant_shapes.json") + ")"
    return json.loads(p.read_text())["participants"], src


def release_betas(data_root: Path, rel: str, body: str = "") -> tuple[list, str] | None:
    """(betas, gender) of the released fit of this session (motions/smplx{body}.npz)."""
    p = data_root / rel / "motions" / f"smplx{body}.npz"
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=True)
    return z["betas"].astype(float).tolist(), str(z["gender"])


def default_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "body1", "shapes", "wrists", "legs"])
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (each holds a model on --device)")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--gender", choices=["male", "female", "neutral"], help="override for every session")
    ap.add_argument("--force", action="store_true", help="refit sessions that already have smplx.npz")
    ap.add_argument("--surface", type=float, default=1.0,
                    help="weight of the MoSh-style surface term (release: 1.0; 0 = offset-only fit)")
    ap.add_argument("--in-out", type=int, nargs=2, metavar=("LEFT", "RIGHT"),
                    help="wrists: In/Out sign per hand when the session has no ACE output (default IN_OUT_SIGN)")
    ap.add_argument("--no-gsi", action="store_true", help="ignore GSI hands when choosing the wrist rotation")
    ap.add_argument("--own-shape", action="store_true", help="shape pass on each session instead of the participant median")
    ap.add_argument("--shape-from-release", action="store_true",
                    help="betas (and gender) from the session's released motions/smplx.npz")
    ap.add_argument("--max-frames", type=int, help="truncate each take (smoke tests only)")
    args = ap.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    device = args.device or default_device()
    rels = [r for r in discover(data, args.patterns) if (work / r / "meta.json").is_file()]
    sessions = {r: work / r for r in rels}
    print(f"{len(rels)} synced session(s), device {device}")
    opts = {"device": device, "gender": args.gender, "surface": args.surface, "use_gsi": not args.no_gsi,
            "max_frames": args.max_frames}

    def with_gsi(o: dict, p: Path) -> dict:
        return o | {"gsi_file": None if args.no_gsi else gsi_hands_file(data, p)}

    if args.cmd == "shapes":
        todo = [p for p in sessions.values() if (p / "mocap_zup.npz").is_file()]
        shape_dir = work / "_shapes" / "sessions"
        print(f"shape pass: {len(todo)} session(s)")
        for r in run_pool(shape_session, args.jobs, [(str(p), str(data), opts) for p in todo], "shape"):
            dst = (shape_dir / r["session"]).with_suffix(".json")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(r, indent=1) + "\n")
        pool_participants([json.loads(q.read_text()) for q in shape_dir.rglob("*.json")], data, work / "_shapes")
        return 0

    if args.cmd in ("wrists", "legs"):
        todo = [(r, p) for r, p in sessions.items() if (p / "smplx.npz").is_file()]
        key = "wrist_correction" if args.cmd == "wrists" else "leg_correction"
        print(f"{args.cmd} correction: {len(todo)} session(s)")

        def one(item):
            r, p = item
            m = json.loads((p / "meta.json").read_text())
            if not args.force and (m.get("smplx") or {}).get(key):
                return r, None
            if args.cmd == "legs":
                return r, correct_legs(p)
            return r, correct_wrists(p, "cpu", sign_table=args.in_out and {"left": args.in_out[0], "right": args.in_out[1]},
                                     use_gsi=not args.no_gsi, gsi_file=None if args.no_gsi else gsi_hands_file(data, p))
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for i, (r, rep_) in enumerate(pool.map(one, todo), 1):
                if rep_ is None:
                    print(f"  [{i}/{len(todo)}] {r}: already corrected (--force to redo)")
                elif args.cmd == "wrists":
                    parts = [f"{k}: {v['Q_deg']:.1f} deg, bend {v['wrist_bend_deg_median']:.0f} [{v['q_source']}]"
                             if v.get("status") == "corrected" else f"{k}: {v.get('status')}" for k, v in rep_.items()]
                    print(f"  [{i}/{len(todo)}] {r:52} " + " | ".join(parts), flush=True)
                else:
                    parts = [f"{k[0].upper()}: thigh {v['thigh_twist_moved_deg']:+.0f} shank {v['shank_twist_moved_deg']:+.0f} deg"
                             for k, v in rep_.items() if k in LEG_JOINTS]
                    print(f"  [{i}/{len(todo)}] {r:52} " + " | ".join(parts)
                          + f" | markers moved {rep_['marker_change_mm_max']:.3f} mm", flush=True)
        return 0

    parts, table_src = participant_table(work)
    if args.cmd == "body1":
        todo = [(r, p) for r, p in sessions.items()
                if (p / "mocap_body1.npz").is_file() and (args.force or not (p / "smplx_body1.npz").exists())]
        print(f"second person: {len(todo)} session(s) with mocap_body1.npz to fit")
        items, unknown = [], []
        for r, p in todo:
            who, gender, src = body1_participant(p, data, args.gender)
            meta = json.loads((p / "meta.json").read_text())
            meta["participant_body1"] = {"participant": who, "gender": gender, "source": src}
            (p / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
            key = f"{who}/{gender}"
            rb = release_betas(data, r, "_body1") if args.shape_from_release else None
            if rb:
                items.append((str(p), str(data), rb[0], rb[1], opts | {"body": "_body1", "shape_source": "released smplx_body1.npz",
                                                                        "betas_source": "release motions/smplx_body1.npz"}))
            elif who and key in parts and not args.own_shape:
                items.append((str(p), str(data), parts[key]["betas"], gender,
                              opts | {"body": "_body1", "shape_source": f"participant median ({who}, Body1 identity)",
                                      "betas_source": table_src}))
            else:
                print(f"  {r}: Body1 {key} ({src}) has no participant shape, own shape pass")
                unknown.append(p)
        o1 = opts | {"body": "_body1", "shape_source": "own session shape pass (second person)", "betas_source": "own session shape pass"}
        shapes = run_pool(shape_session, args.jobs, [(str(p), str(data), o1) for p in unknown], "shape body1")
        items += [(str(work / s["session"]), str(data), s["betas"], s["gender"], o1) for s in shapes if s["status"] == "ok"]
        run_pool(fit_one, args.jobs, items, "fit body1")
        return 0

    # run: fit with the participant's betas (shape pass on the session itself when unknown or --own-shape)
    items, own = [], []
    for r, p in sessions.items():
        if not args.force and (p / "smplx.npz").exists():
            continue
        who, gender, gsrc = participant_gender(p, data, args.gender)
        key = f"{who}/{gender}"
        rb = release_betas(data, r) if args.shape_from_release else None
        if rb:
            items.append((str(p), str(data), rb[0], args.gender or rb[1],
                          with_gsi(opts, p) | {"shape_source": "released smplx.npz", "betas_source": "release motions/smplx.npz"}))
        elif args.own_shape or key not in parts:
            if gender not in ("male", "female", "neutral"):
                print(f"  skip {r}: gender {gender!r} ({gsrc}); pass --gender")
                continue
            print(f"  {r}: {'--own-shape' if args.own_shape else f'no participant shape for {key}'}, own shape pass")
            own.append(p)
        else:
            items.append((str(p), str(data), parts[key]["betas"], gender,
                          with_gsi(opts, p) | {"shape_source": "participant median", "betas_source": table_src}))
    if own:
        for s in run_pool(shape_session, args.jobs, [(str(p), str(data), opts) for p in own], "shape"):
            if s["status"] == "ok":
                p = work / s["session"]
                items.append((str(p), str(data), s["betas"], s["gender"],
                              with_gsi(opts, p) | {"shape_source": "own session shape pass", "betas_source": "own session shape pass"}))
    print(f"\nfit pass: {len(items)} session(s)")
    res = run_pool(fit_one, args.jobs, items, "fit")
    return 1 if any(r["status"] != "ok" for r in res) else 0


if __name__ == "__main__":
    raise SystemExit(main())
