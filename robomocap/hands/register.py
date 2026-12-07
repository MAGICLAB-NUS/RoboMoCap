"""Optional: register hand-tracker finger articulation (GSI or ACE-Ego-Hand) onto the existing SMPL-X body fit.

The body fit (robomocap.fit) owns the wrist: it is fitted to mocap
markers to ~5 mm. ACE-Ego-Hand (scripts/ace_ego_hand_session.py, per head camera) is
good at finger articulation but its wrist is 35-80 mm off (mostly depth). So only
ACE's 15 finger rotations are transferred; the SMPL-X wrist is kept.

Conventions (checked in the ACE code and model files, 2026-09-29):
  * left hand is native left MANO (ACE decodes slot 0 with is_rhand=False): no mirroring
  * ACE hand_pose is relative to MANO's mean hand (flat_hand_mean=False); our SMPL-X uses
    flat_hand_mean=True, so  hand_pose_smplx = axis_angle(hand_pose_ace) + hands_mean
    (smplx adds the mean in axis-angle space; SMPL-X and MANO means are identical to 3e-8)

Checks
  1. wrist orientation: R_off = R_smplx_wrist^T @ R_world_ace_root per sample. MANO's root
     frame may differ from the SMPL-X wrist frame by a constant, so the constant is
     estimated per hand (chordal mean) and each sample's deviation from it is the
     quality score; samples beyond --max-dev-deg are rejected. A wrong convention shows
     up as a large, unsteady offset.
  2. hand markers: mocap palm axis (HandIn -> HandOut) vs the palm axis (index MCP ->
     pinky MCP) of ACE and of the registered SMPL-X hand; and the distance of the hand
     markers to the registered SMPL-X hand mesh, flat vs registered.

Fusion: per 120 Hz SMPL-X frame and hand, the accepted camera sample with the lowest
deviation within half a video frame; otherwise slerp between accepted samples of one
camera across gaps up to --max-gap (default 1 s); otherwise the relaxed MANO mean hand (--unobserved mean,
default; blended over 0.25 s at gap edges) with hand_observed=False. hand_state (F,2): 0 ACE sample, 1 interpolated,
2 mean hand, -1 no body fit.

Safety: a hand whose MANO-root vs SMPL-X-wrist offset exceeds 90 deg means the body fit's wrist is flipped
(wrong HandIn/Out pinky side); nothing is written then unless --allow-wrist-flip.

Writes into the existing smplx.npz (backed up as smplx_body_only.npz on the first run and after every body refit):
  left_hand_pose / right_hand_pose (F,15,3, flat-mean axis-angle), hands_observed=True,
  hand_observed (F,2), hand_source (F,2, index into hand_source_names, -1 none),
  hand_quality_deg (F,2), hand_wrist_offset (2,3,3); summary in meta.json['hands_registration'].

--source gsi registers GSI hands (robomocap.hands.gsi -> gsi_hand/head/hands.npz, native MANO, already absolute
poses so no hands_mean is added); --source ace reads ace_ego_hand/<cam>/hands.npz (robomocap.hands.ace). Every check
and the fusion are the same. The released smplx.npz used --source gsi.

Needs the SMPL-X model files in $ROBOMOCAP_MODELS/smplx/ (torch, smplx).

    python -m robomocap.hands.register 'actions/static_manipulation/SM27/*' --source gsi
    python -m robomocap.hands.register <session> --source ace --cameras left_eye,right_eye --max-dev-deg 30
    python -m robomocap.hands.register <session> --source gsi --dry-run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from .. import paths
import numpy as np
from scipy.spatial.transform import Rotation

from ..io.session import discover

MODEL_PATH = paths.MODELS
ACE_DIR = "ace_ego_hand"
CAMERAS = ("left_eye", "right_eye", "left_front", "right_front")
# hand_pose_absolute: GSI poses already include the hand mean (flat_hand_mean=True); ACE poses are relative to it
SOURCES = {"ace": {"dir": ACE_DIR, "cameras": CAMERAS, "hand_pose_absolute": False, "label": "ACE-Ego-Hand"},
           "gsi": {"dir": "gsi_hand", "cameras": ("head",), "hand_pose_absolute": True, "label": "GSI (robomocap.hands.gsi)"}}
SIDES = ("left", "right")                 # ACE slot 0 = left, 1 = right; SMPL-X T_world_wrist same order
MARKERS = {"left": ("LHandIn", "LHandOut"), "right": ("RHandIn", "RHandOut")}
IDX_MCP, PINKY_MCP = 5, 17                # OpenPose-21
VIDEO_DT = 1 / 30.0
RAMP_S = 0.25                             # blend between the last/next ACE pose and the mean hand at gap edges


def chordal_mean(Rs: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rs.sum(axis=0))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def angle_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between direction vectors (N,3)."""
    c = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


MAX_WRIST_OFFSET_DEG = 90.0   # a MANO-root vs SMPL-X-wrist offset beyond this means the body fit's wrist is flipped


def register(sess: Path, cameras: list[str], max_dev: float, max_gap: float, dry: bool, fallback: tuple = (),
             fallback_max_dev: float | None = None, unobserved: str = "mean", allow_flip: bool = False,
             src: str = "ace") -> dict:
    import torch
    import smplx

    sm_path = sess / "smplx.npz"
    sm = dict(np.load(sm_path, allow_pickle=True))
    meta = json.loads((sess / "meta.json").read_text())
    t_sm = sm["t"]
    F = len(t_sm)
    R_wrist = sm["T_world_wrist"][:, :, :3, :3].astype(float)     # (F,2,3,3), NaN outside the solved span
    p_wrist = sm["T_world_wrist"][:, :, :3, 3].astype(float)
    ok_sm = sm["valid"] & np.isfinite(R_wrist).all(axis=(1, 2, 3))

    # Read the mean hand from the model file: an smplx model created with flat_hand_mean=True
    # replaces left/right_hand_mean with zeros, which silently dropped the mean in the first version.
    mf = np.load(MODEL_PATH / "smplx" / f"SMPLX_{str(sm['gender']).upper()}.npz", allow_pickle=True)
    means = {"left": np.asarray(mf["hands_meanl"], float).reshape(15, 3),
             "right": np.asarray(mf["hands_meanr"], float).reshape(15, 3)}
    assert np.linalg.norm(means["left"]) > 1.0, "hand mean looks zeroed"

    # ---- per camera: ACE samples on the session clock ----
    report = {"cameras": {}, "hands": {}}
    per_cam = {}
    for cam in list(cameras) + [c for c in fallback if c not in cameras]:
        f = sess / SOURCES[src]["dir"] / cam / "hands.npz"
        if not f.is_file():
            continue
        a = np.load(f)
        per_cam[cam] = a
    if not per_cam:
        raise SystemExit(f"no {SOURCES[src]['dir']}/<cam>/hands.npz in {sess}")

    # SMPL-X frame nearest to each ACE sample
    def nearest_sm(t):
        i = np.clip(np.searchsorted(t_sm, t), 1, F - 1)
        return np.where(np.abs(t_sm[i - 1] - t) < np.abs(t_sm[i] - t), i - 1, i)

    samples = {s: [] for s in SIDES}          # (cam, t, R_off, aa15, wrist_err_mm)
    for cam, a in per_cam.items():
        t_a = a["t"]
        k = nearest_sm(t_a)
        near = np.abs(t_sm[k] - t_a) < 0.01
        R_wc = a["T_world_cam"][:, :3, :3].astype(float)                  # virtual camera -> world
        for slot, side in enumerate(SIDES):
            go = a["global_orient"][:, slot, 0].astype(float)             # (N,3,3) in the virtual camera
            use = (a["exists_3d"][:, slot] > 0.5) & near & ok_sm[k] & np.isfinite(go).all(axis=(1, 2))
            if not use.any():
                continue
            R_ace = np.einsum("nij,njk->nik", R_wc[use], go[use])
            R_s = R_wrist[k[use], slot]
            R_off = np.einsum("nji,njk->nik", R_s, R_ace)                  # R_smplx^T R_ace
            aa = Rotation.from_matrix(a["hand_pose"][use, slot].reshape(-1, 3, 3)).as_rotvec().reshape(-1, 15, 3)
            werr = np.linalg.norm(a["joints_world_mano"][use, slot, 0] - p_wrist[k[use], slot], axis=1) * 1000
            samples[side].append({"cam": cam, "t": t_a[use], "k": k[use], "R_off": R_off, "aa": aa, "werr": werr,
                                  "j": a["joints_world_mano"][use, slot].astype(float)})

    # ---- check 1: constant MANO-root vs SMPL-X-wrist offset, per hand ----
    offsets, out_pose, observed, source, quality = {}, {}, np.zeros((F, 2), bool), np.full((F, 2), -1, np.int8), np.full((F, 2), np.nan, np.float32)
    state = np.full((F, 2), -1, np.int8)
    cam_names = list(per_cam)
    for slot, side in enumerate(SIDES):
        ss = samples[side]
        if not ss:
            report["hands"][side] = {"status": "no ACE samples"}
            out_pose[side] = np.zeros((F, 15, 3), np.float32)
            continue
        # One MANO-root offset per camera and hand: each camera has its own orientation bias
        # (front ~10-17 deg, eye ~35 deg on session62), and a pooled offset gates them unfairly.
        allW = np.concatenate([s["werr"] for s in ss])
        for s in ss:
            good = s["werr"] < 100                               # trust the offset where ACE is near the wrist
            s["M"] = chordal_mean(s["R_off"][good] if good.sum() > 20 else s["R_off"])
            s["dev"] = angle_deg(np.einsum("ji,njk->nik", s["M"], s["R_off"]))
        M = chordal_mean(np.stack([s["M"] for s in ss]))
        offsets[side] = M
        dev_all = np.concatenate([s["dev"] for s in ss])
        rep = {"offset_deg": round(float(angle_deg(M[None])[0]), 2),
               "offset_rotvec": np.round(Rotation.from_matrix(M).as_rotvec(), 4).tolist(),
               "dev_deg": {"median": round(float(np.median(dev_all)), 2), "p90": round(float(np.percentile(dev_all, 90)), 2)},
               "samples": int(len(dev_all)), "accepted": int((dev_all < max_dev).sum()),
               "wrist_pos_err_mm_median": round(float(np.median(allW)), 1), "per_camera": {}}
        for s in ss:
            gate = fallback_max_dev if (s["cam"] in fallback and fallback_max_dev is not None) else max_dev
            rep["per_camera"][s["cam"]] = {"samples": int(len(s["dev"])), "accepted": int((s["dev"] < gate).sum()), "gate_deg": gate,
                                           "offset_deg": round(float(angle_deg(s["M"][None])[0]), 2),
                                           "tier": "fallback" if s["cam"] in fallback else "primary",
                                           "dev_deg_median": round(float(np.median(s["dev"])), 2),
                                           "wrist_pos_err_mm_median": round(float(np.median(s["werr"])), 1)}

        # ---- fusion onto the SMPL-X frames ----
        best = np.full(F, np.inf)
        pose = np.zeros((F, 15, 3))
        dt_sample = np.full(F, np.inf)                           # time to the nearest real ACE sample used
        primary_done = None
        for ci, s in enumerate(sorted(ss, key=lambda s: s["cam"] in fallback)):
            if s["cam"] in fallback and primary_done is None:
                primary_done = np.isfinite(best)                 # fallback cameras only fill frames primaries left empty
            gate = fallback_max_dev if (s["cam"] in fallback and fallback_max_dev is not None) else max_dev
            acc = s["dev"] < gate
            if acc.sum() < 2:
                continue
            ta, aa, dv = s["t"][acc], s["aa"][acc], s["dev"][acc]
            order = np.argsort(ta)
            ta, aa, dv = ta[order], aa[order], dv[order]
            j = np.clip(np.searchsorted(ta, t_sm), 1, len(ta) - 1)
            t0, t1 = ta[j - 1], ta[j]
            inside = (t_sm >= t0 - VIDEO_DT / 2) & (t_sm <= t1 + VIDEO_DT / 2) & (t1 - t0 <= max_gap)
            w = np.clip((t_sm - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)
            q = np.maximum(dv[j - 1], dv[j])
            take = inside & ok_sm & (q < best)
            if s["cam"] in fallback:
                take &= ~primary_done
            if not take.any():
                continue
            idx = np.flatnonzero(take)
            R0 = Rotation.from_rotvec(aa[j[idx] - 1].reshape(-1, 3))
            R1 = Rotation.from_rotvec(aa[j[idx]].reshape(-1, 3))
            ww = np.repeat(w[idx], 15)
            Rm = R0 * Rotation.from_rotvec((R0.inv() * R1).as_rotvec() * ww[:, None])
            pose[idx] = Rm.as_rotvec().reshape(-1, 15, 3)
            best[idx] = q[idx]
            dt_sample[idx] = np.minimum(np.abs(t_sm[idx] - t0[idx]), np.abs(t1[idx] - t_sm[idx]))
            source[idx, slot] = cam_names.index(s["cam"])
        obs = np.isfinite(best)
        observed[:, slot] = obs
        if primary_done is not None:
            rep["observed_fraction_primary_only"] = round(float(primary_done[ok_sm].mean()), 4)
            fb = obs & ~primary_done
            if fb.any():
                rep["fallback_frames_quality_deg"] = {"median": round(float(np.median(best[fb])), 1),
                                                      "p90": round(float(np.percentile(best[fb], 90)), 1)}
        quality[obs, slot] = best[obs]
        full = np.zeros((F, 15, 3), np.float32)
        full[obs] = (pose[obs] + (0 if SOURCES[src]["hand_pose_absolute"] else means[side])).astype(np.float32)  # flat-mean SMPL-X

        # States: 0 ACE sample, 1 interpolated across a gap <= max_gap, 2 relaxed mean hand (placeholder), -1 no body fit.
        st = np.full(F, -1, np.int8)
        st[obs] = np.where(dt_sample[obs] <= VIDEO_DT * 0.75, 0, 1)
        fill = ok_sm & ~obs
        if unobserved == "mean":
            # Relaxed MANO mean hand; the first / last RAMP_S of each filled gap slerps from / to the neighbouring ACE pose.
            full[fill] = means[side].astype(np.float32)
            d = np.diff(np.r_[0, fill.astype(int), 0])
            Rmean = Rotation.from_rotvec(means[side].reshape(-1, 3))
            slerp = lambda A, B, w: A * Rotation.from_rotvec((A.inv() * B).as_rotvec() * w)
            for a0, a1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                L = Rotation.from_rotvec(full[a0 - 1].reshape(-1, 3).astype(float)) if a0 > 0 and obs[a0 - 1] else None
                Rr = Rotation.from_rotvec(full[a1].reshape(-1, 3).astype(float)) if a1 < F and obs[a1] else None
                for f in range(a0, a1):
                    wl = (t_sm[f] - t_sm[a0 - 1]) / RAMP_S if L is not None else np.inf
                    wr = (t_sm[a1] - t_sm[f]) / RAMP_S if Rr is not None else np.inf
                    if wl >= 1 and wr >= 1:
                        continue                                            # deep inside the gap: mean hand
                    pl = slerp(L, Rmean, min(wl, 1.0)) if wl < 1 else Rmean
                    pr = slerp(Rr, Rmean, min(wr, 1.0)) if wr < 1 else Rmean
                    # both ramps reach this frame only in short gaps: blend them by distance to each edge
                    b = 0.0 if wr >= 1 else (1.0 if wl >= 1 else wl / (wl + wr))
                    full[f] = slerp(pl, pr, b).as_rotvec().reshape(15, 3).astype(np.float32)
            st[fill] = 2
        state[:, slot] = st
        rep["frames_by_state"] = {"ace_sample": int((st == 0).sum()), "interpolated": int((st == 1).sum()),
                                  "mean_hand": int((st == 2).sum()), "no_body_fit": int((st == -1).sum())}
        out_pose[side] = full
        rep["observed_fraction"] = round(float(obs.mean()), 4)
        rep["observed_fraction_of_valid"] = round(float(obs[ok_sm].mean()), 4)
        report["hands"][side] = rep

    # ---- check 2: hand markers ----
    mz = np.load(sess / "mocap_zup.npz")
    names = list(mz["marker_names"])
    mfi = mz["markers_frame_index"]
    fi_to_row = {int(v): i for i, v in enumerate(mfi)}
    rows = np.array([fi_to_row.get(int(v), -1) for v in sm["frame_index"]])
    for slot, side in enumerate(SIDES):
        mi, mo = (names.index(n) if n in names else -1 for n in MARKERS[side])
        if mi < 0 or mo < 0 or side not in offsets:
            continue
        rep = report["hands"][side]
        # mocap palm axis vs ACE palm axis, on ACE samples
        vm_all, va_all = [], []
        for s in samples[side]:
            r = rows[s["k"]]
            okr = r >= 0
            vm = mz["markers_m"][r[okr], mo] - mz["markers_m"][r[okr], mi]
            va = s["j"][okr, PINKY_MCP] - s["j"][okr, IDX_MCP]
            fin = np.isfinite(vm).all(1) & np.isfinite(va).all(1)
            vm_all.append(vm[fin]); va_all.append(va[fin])
        vm_all, va_all = np.concatenate(vm_all), np.concatenate(va_all)
        sign = np.sign(np.median(np.einsum("ij,ij->i", vm_all, va_all))) or 1.0
        rep["palm_axis_vs_markers_deg"] = {src: round(float(np.median(line_angle_deg(vm_all, sign * va_all))), 2)}

        # registered SMPL-X hand: palm axis and marker-to-mesh distance, flat vs registered, on a subset
        sel = np.flatnonzero(observed[:, slot] & (rows >= 0))[::60][:200]
        if len(sel) < 5:
            continue
        mk = mz["markers_m"][rows[sel]][:, [mi, mo]].astype(float)
        dist, palm = {}, None
        for label, hp in (("flat", np.zeros_like(out_pose[side][sel])), ("registered", out_pose[side][sel])):
            mdl = smplx.create(str(MODEL_PATH), model_type="smplx", gender=str(sm["gender"]), num_betas=len(sm["betas"]),
                               use_pca=False, flat_hand_mean=True, batch_size=len(sel))
            kw = {f"{side}_hand_pose": torch.as_tensor(hp.reshape(len(sel), -1), dtype=torch.float32)}
            other = "right" if side == "left" else "left"
            kw[f"{other}_hand_pose"] = torch.as_tensor(out_pose[other][sel].reshape(len(sel), -1), dtype=torch.float32)
            with torch.no_grad():
                o = mdl(betas=torch.as_tensor(sm["betas"], dtype=torch.float32)[None].expand(len(sel), -1),
                        global_orient=torch.as_tensor(sm["global_orient"][sel], dtype=torch.float32),
                        body_pose=torch.as_tensor(sm["body_pose"][sel].reshape(len(sel), -1), dtype=torch.float32),
                        transl=torch.as_tensor(sm["transl"][sel], dtype=torch.float32), **kw)
            V = o.vertices.numpy()
            J = o.joints.numpy()
            # SMPL-X joints: left index1 = 25, left pinky1 = 31; right index1 = 40, right pinky1 = 46
            ji, jp = (25, 31) if side == "left" else (40, 46)
            wr = p_wrist[sel, slot]
            near = np.linalg.norm(V - wr[:, None], axis=2) < 0.15               # hand region around the wrist
            d = [np.min(np.linalg.norm(V[n][near[n]][None] - mk[n][:, None], axis=2), axis=1) for n in range(len(sel))]
            dist[label] = np.array(d) * 1000                                    # (S,2) mm
            if label == "registered":
                palm = J[:, jp] - J[:, ji]
        vm = mk[:, 1] - mk[:, 0]
        rep["palm_axis_vs_markers_deg"]["smplx"] = round(float(np.median(line_angle_deg(vm, sign * palm))), 2)
        rep["hand_marker_to_mesh_mm"] = {k: {"median": round(float(np.median(v)), 1), "p90": round(float(np.percentile(v, 90)), 1)}
                                         for k, v in dist.items()}

    report.update(source=src, max_dev_deg=max_dev, max_gap_s=max_gap, cameras_used=cam_names,
                  generated_at_utc=datetime.now(timezone.utc).isoformat(), generated_by="robomocap.hands.register",
                  conventions=("left hand native left MANO (no mirroring); " + (
                      "hand_pose = axis_angle(GSI hand_pose), already absolute (flat_hand_mean=True)" if SOURCES[src]["hand_pose_absolute"] else
                      "hand_pose = axis_angle(ACE hand_pose) + hands_mean (ACE flat_hand_mean=False -> SMPL-X flat_hand_mean=True)")
                      + "; SMPL-X wrist kept, tracker wrist only for checks"))
    # The fingers are applied relative to the SMPL-X wrist, so a wrist flipped by the body fit (wrong HandIn/Out
    # pinky side in fit_smplx_dataset.correct_wrists) turns the whole hand; refuse to write it.
    flipped = [sd for sd, h in report["hands"].items() if h.get("offset_deg", 0) > MAX_WRIST_OFFSET_DEG]
    report["wrist_flip_suspect"] = flipped
    if dry:
        return report
    if flipped and not allow_flip:
        report["skipped"] = (f"MANO-root vs SMPL-X-wrist offset > {MAX_WRIST_OFFSET_DEG:g} deg on {', '.join(flipped)}: the body fit's "
                             "wrist looks flipped; refit the body or pass --allow-wrist-flip")
        return report

    # Back up the body-only fit; refresh it when smplx.npz is a new body fit (no registered hands yet),
    # otherwise a refit would leave a stale backup.
    backup = sess / "smplx_body_only.npz"
    if not backup.exists() or not bool(sm.get("hands_observed", False)):
        shutil.copy2(sm_path, backup)
    sm.update(left_hand_pose=out_pose["left"], right_hand_pose=out_pose["right"], hands_observed=True,
              hand_observed=observed, hand_source=source, hand_source_names=np.array(cam_names), hand_quality_deg=quality,
              hand_state=state, hand_state_names=np.array(["ace_sample", "interpolated", "mean_hand"]),
              hand_wrist_offset=np.stack([offsets.get(s, np.eye(3)) for s in SIDES]).astype(np.float32))
    np.savez_compressed(sm_path, **sm)
    meta["hands_registration"] = report
    if "smplx" in meta:
        meta["smplx"]["hands"]["observed"] = True
        meta["smplx"]["hands"]["hand_pose"] = f"{SOURCES[src]['label']} fingers registered (robomocap.hands.register); flat where hand_observed is False"
    (sess / "meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--source", choices=list(SOURCES), default="ace", help="hand tracker output to register")
    ap.add_argument("--cameras", default=None, help="default: all cameras of --source")
    ap.add_argument("--fallback-cameras", default="", help="used only for frames the --cameras leave empty, e.g. left_eye,right_eye")
    ap.add_argument("--fallback-max-dev-deg", type=float, default=None,
                    help="orientation gate for the fallback cameras only (default: same as --max-dev-deg)")
    ap.add_argument("--max-dev-deg", type=float, default=30.0, help="reject samples whose wrist orientation deviates more")
    ap.add_argument("--max-gap", type=float, default=1.0, help="longest gap (s) bridged by interpolation between ACE samples")
    ap.add_argument("--unobserved", choices=["mean", "flat"], default="mean",
                    help="fingers where nothing is observed: relaxed MANO mean hand (default) or flat")
    ap.add_argument("--dry-run", action="store_true", help="checks only, do not write")
    ap.add_argument("--allow-wrist-flip", action="store_true",
                    help=f"write even if a hand's MANO-root vs SMPL-X-wrist offset exceeds {MAX_WRIST_OFFSET_DEG:g} deg")
    args = ap.parse_args()
    proc = args.work.resolve()
    src_dir = SOURCES[args.source]["dir"]
    cameras = args.cameras.split(",") if args.cameras else list(SOURCES[args.source]["cameras"])
    sessions = [proc / r for r in discover(args.data.resolve(), args.patterns)]
    sessions = [p for p in sessions if (p / "smplx.npz").is_file() and (p / src_dir).is_dir()]
    if not sessions:
        sys.exit(f"no session with both smplx.npz and {src_dir}/ matches")
    for p in sessions:
        fb = tuple(c for c in args.fallback_cameras.split(",") if c)
        r = register(p, cameras, args.max_dev_deg, args.max_gap, args.dry_run, fb, args.fallback_max_dev_deg,
                     args.unobserved, args.allow_wrist_flip, args.source)
        print(f"\n== {p.relative_to(proc)}  (cameras {', '.join(r['cameras_used'])})")
        for side, h in r["hands"].items():
            if "offset_deg" not in h:
                print(f"  {side}: {h.get('status')}")
                continue
            print(f"  {side}: MANO-root vs SMPL-X-wrist offset {h['offset_deg']:.1f} deg, deviation median {h['dev_deg']['median']:.1f}"
                  f" / p90 {h['dev_deg']['p90']:.1f} deg; accepted {h['accepted']}/{h['samples']};"
                  f" observed {h.get('observed_fraction_of_valid', 0):.1%} of valid frames"
                  + (f" (primary only {h['observed_fraction_primary_only']:.1%})" if 'observed_fraction_primary_only' in h else "")
                  + (f", fallback frames dev median {h['fallback_frames_quality_deg']['median']} / p90 {h['fallback_frames_quality_deg']['p90']} deg"
                     if 'fallback_frames_quality_deg' in h else "")
                  + f"; {r['source'].upper()} wrist pos err {h['wrist_pos_err_mm_median']} mm")
            for cam, c in h["per_camera"].items():
                print(f"      {cam:12} [{c['tier'][:4]}] offset {c['offset_deg']:5.1f}  dev {c['dev_deg_median']:5.1f} deg  accepted {c['accepted']:5}/{c['samples']:5}  wrist err {c['wrist_pos_err_mm_median']} mm")
            if "palm_axis_vs_markers_deg" in h:
                print(f"      palm axis vs HandIn->HandOut: {r['source'].upper()} {h['palm_axis_vs_markers_deg'].get(r['source'])} deg, "
                      f"SMPL-X {h['palm_axis_vs_markers_deg'].get('smplx')} deg")
            if "hand_marker_to_mesh_mm" in h:
                d = h["hand_marker_to_mesh_mm"]
                print(f"      hand markers to mesh: flat {d['flat']['median']} mm, registered {d['registered']['median']} mm (median)")
        if r.get("wrist_flip_suspect"):
            print(f"  WARNING wrist offset > {MAX_WRIST_OFFSET_DEG:g} deg on {', '.join(r['wrist_flip_suspect'])}: body-fit wrist likely flipped")
        print("  " + ("dry run, nothing written" if args.dry_run else
                      f"NOT written: {r['skipped']}" if "skipped" in r else
                      "written: smplx.npz (backup smplx_body_only.npz), meta.json['hands_registration']"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
