"""Optional: run ACE-Ego-Hand on the head eye cameras of one session (reproducible alternative to GSI hands).

ACE-Ego-Hand only accepts pinhole video, and the head cameras are Kalibr `equidistant`
(Kannala-Brandt) fisheyes, so each camera is first rectified with cv2.fisheye using the
session's own device calibration (calibration/<main device id> in the release), then run
through the K-given checkpoint with the rectified K.

Virtual pinhole camera (--size, --hfov, --pitch):
    f = (W/2) / tan(hfov), principal point centred.
    R_rect rotates the physical camera frame into the virtual one (p_virt = R_rect @ p_cam);
    --pitch > 0 tilts the view toward the top of the image. World pose of the virtual camera:
        T_world_virt = T_world_cam @ [R_rect^T | 0]
    Frames are resized to --encode_w before the VAE, so W:H must land exactly on the 32 px
    VAE grid there (square pixels). The Wan attention is quadratic in encoded tokens per
    22-latent window; on the 48 GB RTX 8000, 832x640 runs out of memory, 832x416 and 640x480 fit.

Stages (default: all), outputs in <session>/<out_name>/<cam>/:
    rectify   rect_<cam>.mp4, cam.json
    infer     pred/rect_<cam>.pkl                      (ACE-Ego-Hand infer_video.py)
    export    hands.npz  (MANO + direct joints in camera and Z-up world frames, mocap wrists)
              eval.json  (wrist error against the mocap WristIn/WristOut midpoint)
    render    <cam>_vs_mocap.mp4 (MANO skeleton vs mocap wrist, per-frame error)

Run in the ACE-Ego-Hand environment with robomocap importable (see robomocap/hands/README.md):
    ROBOMOCAP_ACE_DIR     ACE-Ego-Hand checkout (patched, with checkpoints); default <repo>/third_party/ACE-Ego-Hand
    ROBOMOCAP_ACE_PYTHON  interpreter for infer_video.py; default this interpreter

    python -m robomocap.hands.ace <session> --cams left_eye,right_eye --stages rectify,infer,export
    python -m robomocap.hands.ace <session> --cams left_eye --max_frames 161 --out_name ace_test
    python -m robomocap.hands.register <session> --source ace
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

from .. import paths
import cv2
import numpy as np

from ..io.calibration import server_cameras
from ..io.session import Session, discover

ACE = Path(os.environ.get("ROBOMOCAP_ACE_DIR", paths.ROOT / "third_party" / "ACE-Ego-Hand"))
ACE_PYTHON = os.environ.get("ROBOMOCAP_ACE_PYTHON", sys.executable)
ENCODE_W, GRID = 640, 32  # defaults = config B2 (knowledge_base/ACE_Ego_Hand_EgoMotionActions_session62.md)
EXISTS_THR = 0.5


def load_calibration(data: Path, session: Path) -> tuple[str, dict]:
    dev = json.loads((session / "meta.json").read_text())["device_ids"]["main"]
    return dev, server_cameras(data / "calibration", dev)


def virtual_camera(size: tuple[int, int], hfov: float, pitch: float,
                   encode_w: int = ENCODE_W) -> tuple[np.ndarray, np.ndarray]:
    w, h = size
    if encode_w % GRID or (h * encode_w / w) % GRID:
        raise SystemExit(f"--size {w}x{h}: does not land on the {GRID}px grid at {encode_w} wide")
    f = w / 2 / np.tan(np.deg2rad(hfov))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    # rotation about camera x: positive pitch moves the optical axis toward image top (-y)
    R = cv2.Rodrigues(np.array([-np.deg2rad(pitch), 0.0, 0.0]))[0]
    return K, R


def rectify(src: Path, cam: str, cal: dict, out: Path, max_frames: int,
            K_v: np.ndarray, R_v: np.ndarray, size: tuple[int, int]) -> dict:
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    i, D = cal[cam]["intrinsics"], np.array(cal[cam]["distortion_coeffs"], float)
    assert cal[cam]["distortion_model"] == "equidistant", cal[cam]["distortion_model"]
    s = w / i["width"]  # intrinsics scale with resolution, equidistant coeffs do not
    assert abs(h / i["height"] - s) < 1e-6, "non-uniform resize between calibration and video"
    K = np.array([[i["fx"] * s, 0, i["cx"] * s], [0, i["fy"] * s, i["cy"] * s], [0, 0, 1.0]])
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, R_v, K_v, size, cv2.CV_32FC1)
    filled = float(((m1 >= 0) & (m1 <= w - 1) & (m2 >= 0) & (m2 <= h - 1)).mean())

    video = out / f"rect_{cam}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{size[0]}x{size[1]}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264",
                           "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", str(video)],
                          stdin=subprocess.PIPE)
    n = 0
    while not max_frames or n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        ff.stdin.write(cv2.remap(fr, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).tobytes())
        n += 1
    cap.release()
    ff.stdin.close()
    ff.wait()

    cam_json = {"image_width": size[0], "image_height": size[1], "model": "pinhole",
                "frames": [{"intrinsics": {"fx": K_v[0, 0], "fy": K_v[1, 1], "cx": K_v[0, 2], "cy": K_v[1, 2]}}]}
    (out / "cam.json").write_text(json.dumps(cam_json, indent=1))
    info = {"source_video": str(src), "source_size": [w, h], "fps": fps, "frames_written": n,
            "source_K": K.tolist(), "distortion_equidistant": D.tolist(), "rect_K": K_v.tolist(),
            "rect_R": R_v.tolist(), "rect_size": list(size),
            "rect_half_fov_deg": [float(np.rad2deg(np.arctan(size[0] / 2 / K_v[0, 0]))),
                                  float(np.rad2deg(np.arctan(size[1] / 2 / K_v[1, 1])))],
            "filled_fraction": filled}
    print(f"[rectify] {cam}: {n} frames {w}x{h} -> {size[0]}x{size[1]}, filled {100 * filled:.2f}%")
    return info


def infer(cam: str, out: Path, max_frames: int, model: str, encode_w: int) -> None:
    cmd = [ACE_PYTHON, "infer_video.py", "--video", str(out / f"rect_{cam}.mp4"),
           "--opt", f"options/ace_ego_hand_{model}.yml", "--ckpt", f"checkpoints/ace_ego_hand_{model}.pt",
           "--out", str(out / "pred"), "--encode_w", str(encode_w)]
    if model == "k":
        cmd += ["--camera", str(out / "cam.json")]
    if max_frames:
        cmd += ["--max_frames", str(max_frames)]
    print("[infer]", " ".join(cmd))
    subprocess.run(cmd, cwd=ACE, check=True)


def mano_joints(pred: dict) -> np.ndarray:
    sys.path[:0] = [str(ACE), str(ACE / "scripts")]
    import torch
    from ace_ego_hand.mano_utils import init_mano_and_renderer
    from viz_preds import mano_cam_joints
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, _ = init_mano_and_renderer(device=dev)
    return mano_cam_joints(pred, models, dev)[0]


def to_world(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """T (F,4,4), p (F,...,3) -> world points."""
    R, t = T[:, :3, :3], T[:, :3, 3]
    flat = p.reshape(len(p), -1, 3)
    return (np.einsum("fij,fnj->fni", R, flat) + t[:, None]).reshape(p.shape)


def wrist_stats(pred_c: np.ndarray, gt_c: np.ndarray, other_c: np.ndarray, K: np.ndarray,
                size: tuple[int, int], mask: np.ndarray) -> dict:
    """Wrist error on frames in `mask`, split along / across the true viewing ray."""
    if mask.sum() == 0:
        return {"frames": 0}
    p, g, o = pred_c[mask], gt_c[mask], other_c[mask]
    e = p - g
    ray = g / np.linalg.norm(g, axis=1, keepdims=True)
    along = np.abs((e * ray).sum(1))
    lateral = np.linalg.norm(e - (e * ray).sum(1, keepdims=True) * ray, axis=1)
    proj = lambda x: (K @ x.T).T[:, :2] / x[:, 2:3]
    gap = np.linalg.norm(proj(p) - proj(g), axis=1) if (p[:, 2] > 0).all() else np.full(len(p), np.nan)
    err, err_other = np.linalg.norm(e, axis=1), np.linalg.norm(p - o, axis=1)
    med = lambda x: round(float(np.nanmedian(x)), 1)
    return {"frames": int(mask.sum()), "err3d_mm": med(err * 1e3), "along_ray_mm": med(along * 1e3),
            "lateral_mm": med(lateral * 1e3), "gap2d_px": med(gap), "err3d_mm_mean": round(float(err.mean() * 1e3), 1),
            "pct_under_100mm": round(float((err < 0.1).mean() * 100), 1),
            "err_vs_other_hand_mm": med(err_other * 1e3),
            "pred_depth_m": round(float(np.median(p[:, 2])), 3), "gt_depth_m": round(float(np.median(g[:, 2])), 3)}


def export(session: Path, cam: str, out: Path, meta: dict) -> dict:
    pred = pickle.load(open(out / "pred" / f"rect_{cam}.pkl", "rb"))
    F = len(pred["cam_trans"])
    rect = meta["rectify"]
    K, R_v, size = np.array(rect["rect_K"]), np.array(rect["rect_R"]), tuple(rect["rect_size"])

    t = np.load(session / f"video_{cam}.npz")["t"][:F]
    cz = np.load(session / "cameras_zup.npz")
    T_wc = cz[f"T_world_{cam}"][:F].astype(float)
    T_cv = np.eye(4)
    T_cv[:3, :3] = R_v.T
    T_wv = T_wc @ T_cv  # world <- virtual camera

    j_mano = mano_joints(pred)                    # (F, 2, 21, 3) virtual-camera frame
    j_direct = pred["joints_cam_direct"]

    # mocap wrists: WristIn/WristOut midpoint, interpolated onto the video frame times
    m = np.load(session / "mocap_zup.npz", allow_pickle=True)
    names = list(m["marker_names"])
    mk = m["markers_m"]
    gt_w = np.zeros((F, 2, 3))
    for slot, side in enumerate("LR"):
        mid = 0.5 * (mk[:, names.index(f"{side}WristIn")] + mk[:, names.index(f"{side}WristOut")])
        gt_w[:, slot] = np.stack([np.interp(t, m["t"], mid[:, a]) for a in range(3)], 1)
    T_vw = np.linalg.inv(T_wv)
    gt_c = to_world(T_vw, gt_w)

    uv = np.einsum("ij,fhj->fhi", K, gt_c)
    uv = uv[..., :2] / uv[..., 2:3]
    in_img = (gt_c[..., 2] > 0.05) & (uv[..., 0] >= 0) & (uv[..., 0] < size[0]) & (uv[..., 1] >= 0) & (uv[..., 1] < size[1])
    exists = pred["exists_3d"] > EXISTS_THR

    ev = {"frames": F, "exists_threshold": EXISTS_THR, "gt": "mocap ?WristIn/?WristOut midpoint", "hands": {}}
    for slot, hand in enumerate(["left", "right"]):
        sel = in_img[:, slot] & exists[:, slot]
        ev["hands"][hand] = {
            "gt_in_image_pct": round(float(in_img[:, slot].mean() * 100), 1),
            "pred_exists_pct": round(float(exists[:, slot].mean() * 100), 1),
            "recall_pct": round(float(sel.sum() / max(1, in_img[:, slot].sum()) * 100), 1),
            "mano": wrist_stats(j_mano[:, slot, 0], gt_c[:, slot], gt_c[:, 1 - slot], K, size, sel),
            "direct": wrist_stats(j_direct[:, slot, 0], gt_c[:, slot], gt_c[:, 1 - slot], K, size, sel)}
    (out / "eval.json").write_text(json.dumps(ev, indent=1))

    np.savez_compressed(
        out / "hands.npz", t=t, frame_index=np.arange(F), slot_names=np.array(["left", "right"]),
        joints_cam_mano=j_mano, joints_world_mano=to_world(T_wv, j_mano),
        joints_cam_direct=j_direct, joints_world_direct=to_world(T_wv, j_direct),
        joints_2d_px=pred["joints_2d"] * np.array(size, np.float32),
        global_orient=pred["go"], hand_pose=pred["hp"], betas=pred["betas"], cam_trans=pred["cam_trans"],
        exists_2d=pred["exists_2d"], exists_3d=pred["exists_3d"],
        gt_wrist_world=gt_w, gt_wrist_cam=gt_c, gt_wrist_in_image=in_img,
        T_world_cam=T_wv.astype(np.float32), K=K, image_size=np.array(size))
    for hand, h in ev["hands"].items():
        mm, dd = h["mano"], h["direct"]
        print(f"[eval] {cam} {hand}: in-image {h['gt_in_image_pct']}%, exists {h['pred_exists_pct']}%, "
              f"recall {h['recall_pct']}% | MANO {mm.get('err3d_mm')} mm (ray {mm.get('along_ray_mm')}, "
              f"lat {mm.get('lateral_mm')}, 2D {mm.get('gap2d_px')} px) | direct {dd.get('err3d_mm')} mm")
    return {"files": ["hands.npz", "eval.json"], "summary": ev["hands"]}


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def render(cam: str, out: Path) -> None:
    """Rectified frame + projected MANO skeleton, mocap wrist as white cross, red error line."""
    d = np.load(out / "hands.npz")
    K, j, gt, vis = d["K"], d["joints_cam_mano"], d["gt_wrist_cam"], d["gt_wrist_in_image"]
    cap = cv2.VideoCapture(str(out / f"rect_{cam}.mp4"))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w // 2}x{h // 2}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "23",
                           "-pix_fmt", "yuv420p", str(out / f"{cam}_vs_mocap.mp4")], stdin=subprocess.PIPE)
    proj = lambda p: (K @ p)[:2] / p[2]
    cols = [(255, 160, 0), (255, 0, 255)]  # left blue, right magenta (BGR)
    for k in range(len(j)):
        ok, fr = cap.read()
        if not ok:
            break
        txt = []
        for s in range(2):
            if (j[k, s, :, 2] > 0.05).all():
                uv = np.array([proj(p) for p in j[k, s]]).astype(int)
                for a, b in BONES:
                    cv2.line(fr, tuple(uv[a]), tuple(uv[b]), cols[s], 3, cv2.LINE_AA)
            if vis[k, s]:
                g = proj(gt[k, s]).astype(int)
                cv2.drawMarker(fr, tuple(g), (255, 255, 255), cv2.MARKER_CROSS, 36, 4)
                if j[k, s, 0, 2] > 0.05:
                    cv2.line(fr, tuple(g), tuple(proj(j[k, s, 0]).astype(int)), (0, 0, 255), 2)
                txt.append(f"{'LR'[s]} {np.linalg.norm(j[k, s, 0] - gt[k, s]) * 1e3:4.0f} mm")
            else:
                txt.append(f"{'LR'[s]}  out of view")
        cv2.putText(fr, f"{cam} f{k}  " + "  ".join(txt), (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
        cv2.putText(fr, f"{cam} f{k}  " + "  ".join(txt), (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
        ff.stdin.write(cv2.resize(fr, (w // 2, h // 2), interpolation=cv2.INTER_AREA).tobytes())
    cap.release()
    ff.stdin.close()
    ff.wait()
    print(f"[render] {out / f'{cam}_vs_mocap.mp4'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="release path or original <date>/<primitive>/<session> (one session)")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--work", type=Path, default=paths.WORK)
    ap.add_argument("--cams", default="left_eye,right_eye")
    ap.add_argument("--stages", default="rectify,infer,export,render")
    ap.add_argument("--model", choices=["k", "kfree"], default="k")
    ap.add_argument("--size", default="1280x960", help="virtual pinhole WxH")
    ap.add_argument("--hfov", type=float, default=45.0, help="virtual camera horizontal half-FOV, deg")
    ap.add_argument("--pitch", type=float, default=10.0, help="tilt virtual camera toward image top, deg")
    ap.add_argument("--encode_w", type=int, default=ENCODE_W,
                    help="VAE encode width; attention memory grows with (encoded pixels)^2 per window")
    ap.add_argument("--max_frames", type=int, default=0, help="0 = whole video (for quick tests)")
    ap.add_argument("--out_name", default="ace_ego_hand")
    args = ap.parse_args()

    data = args.data.resolve()
    rels = discover(data, [args.session])
    if len(rels) != 1:
        raise SystemExit(f"{args.session!r} matches {len(rels)} sessions; give exactly one")
    session = (args.work.resolve() / rels[0])
    if not (session / "meta.json").is_file():
        raise SystemExit(f"no synced session at {session}")
    src = Session(data, rels[0])
    dev, cal = load_calibration(data, session)
    size = tuple(int(v) for v in args.size.split("x"))
    K_v, R_v = virtual_camera(size, args.hfov, args.pitch, args.encode_w)
    stages = set(args.stages.split(","))
    for cam in args.cams.split(","):
        out = session / args.out_name / cam
        out.mkdir(parents=True, exist_ok=True)
        meta_p = out / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        meta.update({"session": str(session), "camera": cam, "calibration_device": dev, "model": args.model,
                     "virtual_camera": {"size": list(size), "hfov_half_deg": args.hfov, "pitch_deg": args.pitch},
                     "encode_w": args.encode_w})
        if "rectify" in stages:
            meta["rectify"] = rectify(src.video(f"head_{cam}"), cam, cal, out, args.max_frames, K_v, R_v, size)
        meta_p.write_text(json.dumps(meta, indent=1))
        if "infer" in stages:
            infer(cam, out, args.max_frames, args.model, args.encode_w)
        if "export" in stages:
            meta["export"] = export(session, cam, out, meta)
            meta_p.write_text(json.dumps(meta, indent=1))
        if "render" in stages:
            render(cam, out)


if __name__ == "__main__":
    main()
