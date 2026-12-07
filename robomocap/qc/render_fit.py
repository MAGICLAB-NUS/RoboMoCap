"""Render a fitted SMPL-X body against the observed markers for visual QC.

A low marker RMSE does not by itself prove the body is right: a mirrored or limb-swapped fit can still score
well. This renders the posed mesh (front view, canonical Z-up) with the observed markers overlaid.

Reads a session folder holding smplx.npz and markers.npz on the same frames: <work>/<session> (or a release
session's motions/ folder).

    python -m robomocap.qc.render_fit $ROBOMOCAP_WORK/actions/locomotion_primitives/P01/session_001 --out qc.mp4
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from .. import paths
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="folder with smplx.npz and markers.npz")
    p.add_argument("--model-path", type=Path, default=paths.MODELS, help="folder holding smplx/SMPLX_*.npz")
    p.add_argument("--out", default="qc.mp4")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--stride", type=int, default=4, help="120 Hz / 4 gives 30 fps")
    p.add_argument("--start-s", type=float, default=0.0)
    p.add_argument("--max-frames", type=int, default=900)
    p.add_argument("--size", type=int, default=720)
    p.add_argument("--fixed-camera", action="store_true",
                   help="frame the whole capture volume instead of following the body")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import smplx
    import torch

    sd = args.session
    d = np.load(sd / "smplx.npz", allow_pickle=True)
    mk = np.load(sd / "markers.npz", allow_pickle=True)
    if len(mk["t"]) != len(d["t"]):
        raise SystemExit(f"smplx.npz ({len(d['t'])}) and markers.npz ({len(mk['t'])}) are on different frames")
    k0 = int(np.searchsorted(d["t"], d["t"][0] + args.start_s))
    idx = np.arange(k0, len(d["t"]), args.stride)
    idx = idx[d["valid"][idx]][: args.max_frames]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = smplx.create(
        str(args.model_path), model_type="smplx", gender=str(d["gender"]),
        num_betas=len(d["betas"]), use_pca=False, flat_hand_mean=True, batch_size=len(idx),
    ).to(device)
    f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
    with torch.no_grad():
        out = model(
            betas=f32(d["betas"])[None].expand(len(idx), -1),
            global_orient=f32(d["global_orient"][idx]),
            body_pose=f32(d["body_pose"][idx].reshape(len(idx), -1)),
            left_hand_pose=f32(d["left_hand_pose"][idx].reshape(len(idx), -1)) if "left_hand_pose" in d.files else None,
            right_hand_pose=f32(d["right_hand_pose"][idx].reshape(len(idx), -1)) if "right_hand_pose" in d.files else None,
            transl=f32(d["transl"][idx]),
        )
    # Front view in the canonical frame: x right, z up, y depth (mm).
    view = lambda P: P[..., [0, 2, 1]] * 1000.0  # noqa: E731
    verts = view(out.vertices.cpu().numpy())
    markers = view(mk["markers_m"][idx].astype(float))
    rmse = d["frame_rmse_mm"][idx]

    # Frame on the bounding box of body and markers (vertex centroid is dragged up by face and hands).
    pts = np.concatenate([verts[:, :, :2], np.where(np.isfinite(markers[:, :, :1]), markers[:, :, :2], np.nan)], axis=1)
    bb_lo, bb_hi = np.nanmin(pts, axis=1), np.nanmax(pts, axis=1)
    centres = (bb_lo + bb_hi) / 2
    span = float(np.max(bb_hi - bb_lo)) * 0.5 * 1.12  # one scale, so the zoom never jitters
    if args.fixed_camera:
        allpts = np.concatenate([verts.reshape(-1, 3), markers.reshape(-1, 3)])
        allpts = allpts[np.isfinite(allpts[:, 0])]
        lo, hi = allpts.min(0), allpts.max(0)
        centres = np.repeat(((lo + hi) / 2)[None], len(idx), axis=0)
        span = float((hi - lo).max()) * 0.55

    tmp = Path(args.out).with_suffix("")
    tmp.mkdir(parents=True, exist_ok=True)
    dpi = 100
    fig = plt.figure(figsize=(args.size / dpi, args.size / dpi), dpi=dpi)
    for k in range(len(idx)):
        fig.clf()
        ax = fig.add_subplot(111)
        v = verts[k]
        order = np.argsort(-v[:, 2])  # depth-sorted scatter reads as a solid body without a GL context
        vs = v[order]
        shade = (vs[:, 2] - vs[:, 2].min()) / max(1e-6, np.ptp(vs[:, 2]))
        ax.scatter(vs[:, 0], vs[:, 1], s=1.5, c=plt.cm.Blues(0.35 + 0.5 * shade), linewidths=0)
        m = markers[k]
        ok = np.isfinite(m[:, 0])
        ax.scatter(m[ok, 0], m[ok, 1], s=26, facecolors="none", edgecolors="crimson", linewidths=1.2)
        c = centres[k]
        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"frame {idx[k]}  t={d['t'][idx[k]]:.2f}s  marker RMSE {rmse[k]:.1f} mm  "
                     f"({int(ok.sum())}/{len(ok)} visible)", fontsize=10)
        fig.savefig(tmp / f"{k:05d}.png", facecolor="white")
    plt.close(fig)

    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(args.fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", args.out], check=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    print(f"wrote {args.out} ({len(idx)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
