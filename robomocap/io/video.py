"""Video probing: device start tag, PTS, and optical-flow motion for camera-to-IMU timing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

VIDEO_SYNC_WINDOW_S = 60.0


def ffprobe_json(path: Path, *args: str) -> dict | None:
    p = subprocess.run(["ffprobe", "-v", "error", "-of", "json", *args, str(path)],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        return {"_error": (p.stderr.strip() or f"exit {p.returncode}").splitlines()[0]}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"_error": "unparseable ffprobe output"}


def video_pts(p: Path) -> np.ndarray | None:
    info = ffprobe_json(p, "-select_streams", "v:0", "-show_entries", "packet=pts_time")
    if not info or "_error" in info:
        return None
    pts = [float(k["pts_time"]) for k in info.get("packets", []) if k.get("pts_time") not in (None, "N/A")]
    return np.sort(np.array(pts)) if pts else None


_PASSTHROUGH: list[str] | None = None


def _ffmpeg_passthrough() -> list[str]:
    """No frame duplication/dropping: `-fps_mode` on ffmpeg >= 5.1, `-vsync` before."""
    global _PASSTHROUGH
    if _PASSTHROUGH is None:
        v = subprocess.run(["ffmpeg", "-hide_banner", "-h", "long"], capture_output=True, text=True).stdout
        _PASSTHROUGH = ["-fps_mode", "passthrough"] if "-fps_mode" in v else ["-vsync", "passthrough"]
    return _PASSTHROUGH


def video_motion(path: Path, pts: np.ndarray, start_s: float, ss: float = 0.0,
                 dur: float = VIDEO_SYNC_WINDOW_S, times: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """(device time, median optical-flow magnitude) between consecutive frames in [ss, ss + dur).

    Decodes to 160x90 grayscale; Farneback flow magnitude follows head angular speed. Output-side -ss is
    frame exact, so frame k maps to the k-th pts >= ss. ``times`` (same length as pts) timestamps those
    frames under another timing model; frames are always selected by their real pts.
    """
    import cv2
    w, h = 160, 90
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-skip_loop_filter", "all", "-flags2", "fast",
           "-i", str(path), "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", *_ffmpeg_passthrough(),
           "-vf", f"scale={w}:{h}:flags=fast_bilinear,format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    n = len(proc.stdout) // (w * h)
    if proc.returncode != 0 or n < 100:
        return None
    frames = np.frombuffer(proc.stdout[: n * w * h], np.uint8).reshape(n, h, w)
    mags = np.empty(n - 1)
    for k in range(n - 1):
        flow = cv2.calcOpticalFlowFarneback(frames[k], frames[k + 1], None, 0.5, 2, 9, 2, 5, 1.1, 0)
        mags[k] = np.median(np.linalg.norm(flow, axis=2))
    sel = np.flatnonzero(pts >= ss - 1e-6)[:n]
    p = (pts if times is None else times)[sel]
    m = len(p)
    return start_s + (p[:-1] + p[1:]) / 2, mags[: m - 1]
