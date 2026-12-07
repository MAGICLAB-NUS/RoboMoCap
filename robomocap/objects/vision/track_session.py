"""Track a scanned object with WAPR on a RoboCap stereo pair and express it in the Nokov frame.

Chain per frame k:
    depth            FoundationStereo on the rectified pair (rectified left = "rect")
    T_rect_obj(k)    WAPR (init: SAM2 click mask; then 6-hypothesis tracking + DINOv2 recovery, as WAPR example 08)
    T_cam_obj        = T_cam_rect @ T_rect_obj
    T_world_obj      = T_world_tracker0(t_k) @ T_tracker0_cam @ T_cam_obj      (Nokov raw frame, Y-up, metres)

Usage:
    python track_session.py <processed_session_dir> --mesh meshes/strongbox/strongbox.ply \
        --init-frame 1200 --click 640 230 [--end-frame 1500] [--stride 1] --out out/session187
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from stereo_depth import StereoDepth
from stereo_rectify import StereoRig

DATA = Path(os.environ.get("ROBOMOCAP_DATA", Path(__file__).resolve().parents[3] / "data" / "dataset"))

import wapr  # noqa: E402
from wapr import WAPREstimator, recipe  # noqa: E402
from wapr.estimator import center_from_mesh, prepare_mesh  # noqa: E402
from wapr.region_tracking import (  # noqa: E402
    dino_tokens, load_tracker_dino, one_instance_mask_to_patches,
    propagate_one_instance_region, translation_from_one_instance)
from wapr.sam2 import predict_mask  # noqa: E402
from wapr.tracking import track_many_categories_many_instances  # noqa: E402

# Reuse the reference tracking loop helpers from WAPR example 08.
_spec = importlib.util.spec_from_file_location(
    "wapr_ex08", Path(wapr.__file__).parent / "runtime_examples/08_ycbineoat_one_instance.py")
ex08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex08)


class PtsVideo:
    """Forward-only decoder that indexes frames by packet PTS, matching video_<cam>.npz.

    sync_dataset.py timestamps every packet in PTS order. Decoders drop undecodable packets
    (HEVC refs at stream start), so counting decoded frames drifts; the frame's own PTS does not.
    """

    SEEK_AHEAD = 90  # frames; longer forward jumps seek to the keyframe before the target

    def __init__(self, path: Path):
        self.c = av.open(str(path))
        self.s = self.c.streams.video[0]
        self.s.thread_type = "AUTO"  # frame + slice threaded decode
        self.pts = np.sort([p.pts for p in self.c.demux(self.s) if p.pts is not None])
        self.c.seek(0)
        self.it = self.c.decode(self.s)
        self.cur, self.img = -1, None

    def get(self, k):
        if k < self.cur:
            raise ValueError("forward only")
        if k - self.cur > self.SEEK_AHEAD:
            self.c.seek(int(self.pts[k]), stream=self.s, backward=True, any_frame=False)
            self.it = self.c.decode(self.s)
            self.cur = -1
        while self.cur < k:
            f = next(self.it)
            idx = int(np.searchsorted(self.pts, f.pts))
            if idx > k:
                return None  # requested packet was not decodable
            self.cur, self.img = idx, f
        return self.img.to_ndarray(format="bgr24")


class PairReader:
    """Left/right frames paired by synced timestamp (packet index into video_<cam>.npz)."""

    def __init__(self, sess: Path, left: str, right: str, tol_s=0.008):
        self.tl = np.load(sess / f"video_{left}.npz")["t"]
        tr = np.load(sess / f"video_{right}.npz")["t"]
        j = np.clip(np.searchsorted(tr, self.tl), 1, len(tr) - 1)
        j = np.where(np.abs(tr[j - 1] - self.tl) < np.abs(tr[j] - self.tl), j - 1, j)
        self.r_of_l = np.where(np.abs(tr[j] - self.tl) < tol_s, j, -1)
        self.vl = PtsVideo(video_path(sess, left))
        self.vr = PtsVideo(video_path(sess, right))
        assert len(self.vl.pts) == len(self.tl) and len(self.vr.pts) == len(tr), "packet count != npz frames"

    def get(self, i):
        """Returns (left_bgr, right_bgr) or None if unpaired/undecodable. Forward only."""
        j = int(self.r_of_l[i])
        if j < 0:
            return None
        l, r = self.vl.get(i), self.vr.get(j)
        return None if l is None or r is None else (l, r)


def tracker_interp(sess: Path):
    tk = np.load(sess / "tracker0.npz")
    q = tk["quaternion_xyzw"].astype(float)
    ok = tk["valid"] & np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.5) & np.isfinite(tk["position_mm"]).all(1)
    t, R, p = tk["t"][ok], Rotation.from_quat(q[ok]), tk["position_mm"][ok].astype(float) / 1000.0
    slerp = Slerp(t, R)

    def T_world_tracker(tq):
        if tq < t[0] or tq > t[-1]:
            return None
        k = np.searchsorted(t, tq)
        if k > 0 and t[k] - t[k - 1] > 0.05:  # tracking gap
            return None
        T = np.eye(4)
        T[:3, :3] = slerp([tq]).as_matrix()[0]
        T[:3, 3] = [np.interp(tq, t, p[:, a]) for a in range(3)]
        return T
    return T_world_tracker


def video_path(sess: Path, cam: str) -> Path:
    """Head-camera video of a work session: the input release keeps it at <data>/<session>/videos/head_<cam>.mp4."""
    rel = json.loads((sess / "meta.json").read_text())["session"]
    return DATA / rel / "videos" / f"head_{cam}.mp4"


def session_device(sess: Path) -> str:
    """Headset id of the session; selects its camera calibration."""
    return json.loads((sess / "meta.json").read_text())["device_ids"]["main"]


def stereo_calib_path(sess: Path, pair) -> Path:
    """Per-pair disparity offset from stereo_offset.py (the eye pair keeps the original file name)."""
    left = pair[0] if not isinstance(pair, str) else pair.split(",")[0]
    return sess / "objects" / ("stereo_calib.json" if left == "left_eye" else f"stereo_calib_{left}.json")


def rig_T_tracker0_cam(sess: Path, cam: str):
    d = json.loads((sess / "rig_tracker.json").read_text())  # robomocap.calib.rig, per session
    if cam in d.get("T_tracker0_cam", {}):
        return np.array(d["T_tracker0_cam"][cam], float), d["definition"]
    # video_solve / gyro_rotation rigs: compose like canonicalise_dataset (T_tracker0_imu0 @ inv(T_cam_imu))
    from stereo_rectify import load_cam
    T_ti = np.eye(4)
    T_ti[:3, :3], T_ti[:3, 3] = d["R_tracker0_imu0"], d["p_tracker0_imu0_m"]
    return T_ti @ np.linalg.inv(load_cam(session_device(sess), cam)[2]), d["definition"]


def overlay(img, T, K, pts, box, color=(0, 255, 0)):
    def proj(X):
        Xc = X @ T[:3, :3].T + T[:3, 3]
        uv = Xc[:, :2] / np.clip(Xc[:, 2:3], 1e-3, None)
        return (uv * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int), Xc[:, 2] > 0
    uv, ok = proj(pts)
    for (u, v), o in zip(uv, ok):
        if o and 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
            img[v, u] = color
    c, _ = proj(box)
    for a, b in [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        cv2.line(img, tuple(c[a]), tuple(c[b]), (0, 0, 255), 1, cv2.LINE_AA)
    return img


class Tracker:
    """Models and session state loaded once; run() tracks one segment (forward only across calls)."""

    def __init__(self, session: Path, mesh_path: Path, pair=("left_eye", "right_eye"), scale=0.5, dev="cuda:0"):
        self.session, self.mesh_path, self.pair, self.dev = session, mesh_path, pair, dev
        self.rig = StereoRig(device=session_device(session), left=pair[0], right=pair[1], scale=scale)
        self.K = self.rig.K_rect.astype(np.float32)
        self.T_cam_rect = self.rig.T_left_rect()
        self.T_tc, self.definition = rig_T_tracker0_cam(session, pair[0])
        self.T_world_tracker = tracker_interp(session)
        self.reader = PairReader(session, *pair)
        self.stereo = StereoDepth()
        cal = stereo_calib_path(session, pair)
        if cal.is_file() and json.loads(cal.read_text()).get("pair") == ",".join(pair):
            self.stereo.disp_offset = float(json.loads(cal.read_text())["disp_offset_px"])
            print(f"STEREO disparity offset {self.stereo.disp_offset:+.2f} px from {cal}", flush=True)

        raw = trimesh.load(mesh_path, force="mesh", process=False)
        self.vertices = np.asarray(raw.vertices, float).copy()
        self.diameter_m = float(np.linalg.norm(raw.bounds[1] - raw.bounds[0]))
        lo, hi = raw.bounds
        self.box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.vis_pts = self.vertices[np.random.default_rng(0).choice(len(self.vertices), min(3000, len(self.vertices)), replace=False)]
        self.est = WAPREstimator(device=dev)
        self.mesh = self.est.prepare_meshes([prepare_mesh(raw)])[0]
        self.center = center_from_mesh(self.mesh)
        self.dino = load_tracker_dino(dev, dino_name=ex08.dino_name)

    def frame(self, i):
        pr = self.reader.get(i)
        if pr is None:
            return None
        l, r = self.rig.rectify(*pr)
        l, r = cv2.cvtColor(l, cv2.COLOR_BGR2RGB), cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
        z, _ = self.stereo.depth(self.rig, l, r)
        return l, z.astype(np.float32)

    def T_world_rect(self, i):
        Twt = self.T_world_tracker(float(self.reader.tl[i]))
        return None if Twt is None else Twt @ self.T_tc @ self.T_cam_rect

    def run(self, i0, end, out: Path, click=None, box_xyxy=None, mask_fn=None, gate=None, stride=1, video=False):
        """Track frames i0..end. mask_fn(i, rgb, depth) -> init mask (bool) overrides click/box.
        gate(i, T_world_obj) -> replacement T_world_obj (4x4) or None to keep WAPR's pose."""
        out.mkdir(parents=True, exist_ok=True)
        K, dev, vertices, diameter_m, est, mesh = self.K, self.dev, self.vertices, self.diameter_m, self.est, self.mesh
        fr = None
        while fr is None and i0 <= end:
            fr = self.frame(i0)
            i0 += fr is None
        rgb, depth_m = fr
        cv2.imwrite(str(out / "init_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(out / "init_depth.npy", depth_m)
        if mask_fn is not None:
            mask0 = mask_fn(i0, rgb, depth_m)
        else:
            mask0 = predict_mask(rgb, device=dev, **(dict(box_xyxy=box_xyxy) if box_xyxy else dict(point_uv=click)))
        mask0 = (np.asarray(mask0) > 0).astype(np.uint8) * 255
        cv2.imwrite(str(out / "init_mask.png"), mask0)

        init = est.estimate_one_category_one_instance(rgb, depth_m, K, mesh, diameter_m, mask=mask0)
        pose = np.asarray(init["pose_4x4"], np.float32)
        print("INIT", {"frame": i0, "t_m": pose[:3, 3].round(3).tolist(), "score_6d": init.get("score_6d"),
                       "mask_px": int(np.count_nonzero(mask0))}, flush=True)

        tokens, grid = dino_tokens(self.dino, rgb, dev, dino_short_side=ex08.dino_short_side, dino_patch=ex08.dino_patch)
        patch = one_instance_mask_to_patches(mask0 > 0, grid, patch_cover=ex08.patch_cover, dino_patch=ex08.dino_patch)
        template_features = F.normalize(tokens[torch.as_tensor(patch, device=tokens.device)].float(), dim=-1)
        template_tokens, template_patch, prev_tokens, prev_patch = tokens, patch, tokens, patch
        ok0 = (mask0 > 0) & (depth_m > 0)
        previous_area = float(np.count_nonzero(patch)) * float(np.median(depth_m[ok0])) ** 2

        rows, vw = [], None

        def record(i, pose, kind, score, reasons):
            nonlocal vw
            T_cam_obj = self.T_cam_rect @ pose.astype(float)
            Twr = self.T_world_rect(i)
            T_world_obj = Twr @ pose.astype(float) if Twr is not None else np.full((4, 4), np.nan)
            rows.append(dict(frame=i, t=float(self.reader.tl[i]), T_rect_obj=pose.astype(float), T_cam_obj=T_cam_obj,
                             T_world_obj=T_world_obj, kind=kind, between_group=score, reasons=",".join(reasons)))
            if video:
                img = overlay(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), pose, K, self.vis_pts, self.box,
                              color=(0, 165, 255) if kind == "hand_prop" else (0, 255, 0))
                cv2.putText(img, f"{i} {kind} bg={score:.1f}", (10, 25), 0, 0.7, (0, 255, 255), 2)
                if vw is None:
                    vw = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         30 / stride, (img.shape[1], img.shape[0]))
                vw.write(img)

        record(i0, pose, "init", float("nan"), [])
        end = min(end, len(self.reader.tl) - 1)
        pending_loss = False
        for i in range(i0 + stride, end + 1, stride):
            fr = self.frame(i)
            if fr is None:
                continue
            rgb, depth_m = fr
            tokens, grid = dino_tokens(self.dino, rgb, dev, dino_short_side=ex08.dino_short_side, dino_patch=ex08.dino_patch)
            diameter_px = diameter_m * float(K[0, 0]) / max(float(pose[2, 3]), 0.05)
            prop = propagate_one_instance_region(prev_tokens, prev_patch, template_tokens, template_patch, tokens, grid,
                                                 diameter_px, cosine_min=ex08.cosine_min, min_matches=ex08.min_matches,
                                                 dino_patch=ex08.dino_patch)
            translation = area = None
            reasons = []
            if prop is None:
                pending_loss = True
            else:
                region, center_uv, _ = prop
                prev_tokens = tokens
                prev_patch = one_instance_mask_to_patches(region, grid, patch_cover=ex08.patch_cover, dino_patch=ex08.dino_patch)
                translation = translation_from_one_instance(region, center_uv, depth_m, K, pose[:3, :3], vertices,
                                                            min_region_px=ex08.min_region_px,
                                                            front_percentile=ex08.front_percentile)
                vd = region & (depth_m > 0)
                if np.any(vd):
                    oz = float(np.median(depth_m[vd]))
                    fz = float(pose[2, 3]) + float(np.percentile((vertices @ pose[:3, :3].T)[:, 2], ex08.front_percentile))
                    if abs(oz - fz) > ex08.depth_gate_m:
                        reasons.append("depth_disagreement")
                    area = float(np.count_nonzero(prev_patch)) * oz ** 2
                    if area / previous_area < ex08.region_area_drop_ratio:
                        reasons.append("region_collapse")
            if pending_loss or translation is None:
                reasons.append("region_missing")
            prev_pose = pose.copy()
            center_pose = pose.copy()
            if translation is not None:
                center_pose[:3, 3] = translation
            if not (np.isfinite(prev_pose).all() and prev_pose[2, 3] > 0.05):
                # Prior is behind the camera (object left the view under hand propagation): no image evidence.
                pose, kind, score = prev_pose, "out_of_view", float("nan")
                reasons.append("out_of_view")
            else:
                if not (np.isfinite(center_pose).all() and center_pose[2, 3] > 0.05):
                    center_pose = prev_pose.copy()
                tr = track_many_categories_many_instances(est, rgb, depth_m, K, [
                    {"track_id": 0, "mesh": mesh, "diameter_m": diameter_m, "pose_4x4": prev_pose, "center_pose_4x4": center_pose}])[0]
                pose = np.asarray(tr["pose_4x4"], np.float32)
                kind, score = ex08.HYPOTHESES[int(tr["hypothesis_index"])], float(tr["between_group"])
                if score > ex08.recover_between_group:
                    reasons.append("wbps_quality")
            if reasons and kind != "out_of_view":
                cands = ex08.patch_candidates(template_features, tokens, grid, depth_m, prev_pose, vertices, K, diameter_m)
                if cands:
                    seeds = np.stack([ex08.front_point_seed(prev_pose, c, vertices, K) for c in cands])
                    try:
                        pose, sel, score = ex08.refine_search_group(est, pose, seeds, rgb, depth_m, K, mesh, self.center, diameter_m)
                        kind = "dino_recover" if sel > 0 else "search_keep"
                    except RuntimeError:
                        pass
                pending_loss = prop is None
            if translation is not None and area is not None:
                previous_area = area
            if gate is not None:
                Twr = self.T_world_rect(i)
                if Twr is not None:
                    rep = gate(i, Twr @ pose.astype(float))
                    if rep is not None:
                        pose = (np.linalg.inv(Twr) @ rep).astype(np.float32)
                        kind = "hand_prop"
            record(i, pose, kind, score, reasons)
            if i % 30 == 0:
                print({"frame": i, "kind": kind, "between_group": round(score, 2), "reasons": reasons,
                       "t_world_m": np.round(rows[-1]["T_world_obj"][:3, 3], 3).tolist()}, flush=True)

        if vw is not None:
            vw.release()
        res = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        np.savez_compressed(out / "object_track.npz", **res, K_rect=K, T_cam_rect=self.T_cam_rect, T_tracker0_cam=self.T_tc,
                            mesh=str(self.mesh_path), camera=self.pair[0], rig_definition=self.definition,
                            frame_note="T_world_obj: object (mesh frame, metres) -> Nokov raw world (Y-up, metres)")
        print("WROTE", out / "object_track.npz", len(rows), "frames")
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--init-frame", type=int, required=True, help="left-camera video frame index")
    ap.add_argument("--click", type=int, nargs=2, help="u v on the rectified left image (for SAM2)")
    ap.add_argument("--box", type=int, nargs=4, help="x0 y0 x1 y1 on the rectified left image (for SAM2)")
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--pair", nargs=2, default=["left_eye", "right_eye"])
    ap.add_argument("--scale", type=float, default=0.5, help="rectified image scale vs 1920x1080")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video", action="store_true", help="write an overlay video")
    a = ap.parse_args()
    tk = Tracker(a.session, a.mesh, tuple(a.pair), a.scale)
    end = a.end_frame if a.end_frame is not None else len(tk.reader.tl) - 1
    tk.run(a.init_frame, end, a.out, click=a.click, box_xyxy=a.box, stride=a.stride, video=a.video)


if __name__ == "__main__":
    main()
