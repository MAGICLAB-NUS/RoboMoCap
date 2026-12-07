"""Head-camera video I/O on the global 15 Hz appearance grid, camera poses and patch geometry.

No feature cache: frames are decoded and passed through the frozen backbone every time.
"""
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from fmf.reconstruction.data.cameras import PAIRS, load_calib, patch_rays
from fmf.reconstruction.data import session_io as ds
from fmf.reconstruction.common import DATA

IN_HW = (288, 512)           # 16:9 full frame, 18x32 patches at /16
GRID = (18, 32)
APP_HZ = 15.0
WIN_FRAMES = 60              # 4 s window
ALIGN = 20                   # window starts (100 Hz) are multiples of this, so windows share the global 15 Hz grid
K_RES = 8                    # frames per interval for the visual residual
LATE_SWING = 30              # 100 Hz frames before touchdown included in the residual
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@lru_cache(None)
def video_times(session, cam):
    z = ds.video_times(DATA / session, cam)
    if z is None or not ds.video_path(DATA / session, cam).exists():
        return np.zeros(0), np.zeros(0, np.int64)
    return z["t"], z["frame_index"]


def prefetch_times(sessions, pair="eye", threads=32):
    """Warm the timestamp cache in the parent process so forked data workers inherit it."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda sc: video_times(*sc), [(s, c) for s in sessions for c in PAIRS[pair]]))


def plan(session, cam, times):
    """Nearest video frame for each requested time; valid if within half a source frame."""
    t, fi = video_times(session, cam)
    if len(t) == 0:
        return np.zeros(len(times), int), np.zeros(len(times), bool)
    j = np.clip(np.searchsorted(t, times), 1, max(len(t) - 1, 1))
    j = np.where((j > 0) & (np.abs(t[j - 1] - times) < np.abs(t[j] - times)), j - 1, j)
    j = np.clip(j, 0, len(t) - 1)
    return fi[j], np.abs(t[j] - times) < 0.02


def grid_times(k0, n):
    return (k0 + np.arange(n)) / APP_HZ


def frame_request(session, k0, n, pair="eye"):
    """mp4 frame numbers (n, V) for the global 15 Hz grid indices [k0, k0+n) and their validity."""
    times = grid_times(k0, n)
    ids = np.zeros((n, len(PAIRS[pair])), np.int64)
    ok = np.zeros((n, len(PAIRS[pair])), bool)
    for v, cam in enumerate(PAIRS[pair]):
        ids[:, v], ok[:, v] = plan(session, cam, times)
    return ids, ok


@lru_cache(8)
def camera_geometry(device, pair="eye"):
    """Per view: patch-centre rays in the camera frame (P, 3), fisheye patch mask (P,), R_imu_cam, t_imu_cam."""
    cal = load_calib(device)
    rays, mask, R, t = [], [], [], []
    for cam in PAIRS[pair]:
        r = patch_rays(cal[cam], GRID).reshape(-1, 3)
        rays.append(r)
        mask.append(np.arccos(np.clip(r[:, 2], -1, 1)) < np.deg2rad(95))
        T_imu_cam = np.linalg.inv(cal[cam]["T_cam_imu"])
        R.append(T_imu_cam[:3, :3])
        t.append(T_imu_cam[:3, 3])
    return (np.stack(rays).astype(np.float32), np.stack(mask), np.stack(R).astype(np.float32),
            np.stack(t).astype(np.float32))


def camera_poses(s, k0, n, pair="eye"):
    """World camera rotations (n, 2, 3, 3), centres (n, 2, 3) and validity at grid frames, from the head pose source."""
    _, _, R_ic, t_ic = camera_geometry(s.device, pair)
    j = np.clip(np.round(grid_times(k0, n) * 100).astype(int), 0, s.T - 1)
    ok = s.pose_valid[j] & (grid_times(k0, n) * 100 < s.T)
    R_wi = Rotation.from_quat(s.head_quat[j]).as_matrix().astype(np.float32)
    R_wc = np.einsum("nij,vjk->nvik", R_wi, R_ic)
    c = s.head_pos[j][:, None] + np.einsum("nij,vj->nvi", R_wi, t_ic)
    return R_wc, c.astype(np.float32), ok


def residual_frames(a, b, valid, k=K_RES):
    """Up to k grid frames (window-relative 0..59) spanning late swing through support [a-30, b) in 100 Hz window frames."""
    lo = max(a - LATE_SWING, 0) * APP_HZ / 100
    hi = b * APP_HZ / 100
    cand = [f for f in range(int(np.ceil(lo)), min(int(np.ceil(hi)), WIN_FRAMES)) if valid[f]]
    out = np.zeros(k, np.int64)
    m = np.zeros(k, bool)
    if cand:
        pick = np.array(cand)[np.unique(np.linspace(0, len(cand) - 1, min(k, len(cand))).round().astype(int))]
        out[:len(pick)], m[:len(pick)] = pick, True
    return out, m


def to_input(frames, augment=False):
    """uint8 CUDA (B, F, V, 3, H, W) -> normalised bf16 (B*F*V, 3, H, W). Photometric jitter is drawn once per
    (window, view) and shared over time."""
    B, F, V = frames.shape[:3]
    dev = frames.device
    x = frames.reshape(-1, 3, *IN_HW).float() / 255
    if augment:
        def draw(lo, hi):
            return (torch.rand(B, 1, V, device=dev) * (hi - lo) + lo).expand(B, F, V).reshape(-1, 1, 1, 1)
        br, ct, ga = draw(0.75, 1.25), draw(0.75, 1.25), draw(0.8, 1.25)
        m = x.mean((1, 2, 3), keepdim=True)
        x = (((x - m) * ct + m) * br).clamp(1e-4, 1) ** ga
    return ((x - MEAN.to(dev)) / STD.to(dev)).to(torch.bfloat16)


@lru_cache(None)
def session_device(session):
    return ds.meta(DATA / session)["calibration"]["device"]
