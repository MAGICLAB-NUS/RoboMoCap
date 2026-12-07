"""Per-session file access for both dataset layouts. A session is a directory, DATA / session.

processed: <session>/{imu_head_*,rig_zup,mocap_zup,video_<cam>,cameras_zup}.npz, robocap_segment1_video_<cam>.mp4
release (HF BitRobot/robocap-body): <session>/{sensors,motions,videos,cameras}/, session = actions/<family>/<prim>/session_NNN
Readers return Arrays (dicts) with the processed-layout keys, or None when the stream is absent.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(None)
def is_release(sdir):
    sdir = Path(sdir)
    return (sdir / "motions").is_dir() or (sdir / "sensors").is_dir()


def sessions(root):
    """Session ids (paths relative to root) of every usable session."""
    root = Path(root)
    if (root / "index.json").exists():
        return [s["session"] for s in json.loads((root / "index.json").read_text())["sessions"]
                if s["status"] == "processed"]
    return [str(p.parent.relative_to(root)) for p in sorted(root.glob("actions/*/*/session_*/meta.json"))]


class Arrays(dict):
    """dict of arrays usable like an NpzFile in a with block."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def meta(sdir):
    return json.loads((Path(sdir) / "meta.json").read_text())


VIDEO_FIELDS = ("t", "frame_index", "t_device")


def _prefixed(path, prefix, fields=None):
    """Keys <prefix>_<field> of a merged release npz, with the prefix stripped (fields limits them)."""
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        d = Arrays({k[len(prefix) + 1:]: z[k] for k in z.files if k.startswith(prefix + "_")})
    if fields is not None:
        d = Arrays({k: v for k, v in d.items() if k in fields})
    return d or None


def _npz(path):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return Arrays({k: z[k] for k in z.files})


def imu(sdir, name):
    """name: imu_head_right | imu_head_left -> t_acc, acc_m_s2, t_gyro, gyro_rad_s."""
    sdir = Path(sdir)
    if is_release(sdir):
        return _prefixed(sdir / "sensors" / "head_imu.npz", name.removeprefix("imu_head_"))
    return _npz(sdir / f"{name}.npz")


def rig_path(sdir):
    sdir = Path(sdir)
    return sdir / "motions" / "head_rig.npz" if is_release(sdir) else sdir / "rig_zup.npz"


def rig(sdir):
    """Oracle IMU0 pose: t, T_world_imu0, valid."""
    sdir = Path(sdir)
    return _prefixed(rig_path(sdir), "rig") if is_release(sdir) else _npz(rig_path(sdir))


def mocap(sdir):
    """t, valid, marker_names, markers_m (+ skeleton fields), as in processed mocap_zup.npz."""
    sdir = Path(sdir)
    if not is_release(sdir):
        return _npz(sdir / "mocap_zup.npz")
    m, s = _npz(sdir / "motions" / "markers.npz"), _npz(sdir / "motions" / "skeleton.npz")
    if m is None or s is None:
        return None
    return Arrays(t=s["t"], frame_index=s["frame_index"], segment_names=s["joint_names"], parents=s["parents"],
                positions_m=s["positions_m"], quaternions_xyzw=s["quaternions_xyzw"], valid=s["valid"],
                marker_names=m["marker_names"], markers_m=m["markers_m"], markers_frame_index=m["frame_index"])


def video_path(sdir, cam):
    """cam: processed camera name, e.g. left_eye."""
    sdir = Path(sdir)
    return sdir / "videos" / f"head_{cam}.mp4" if is_release(sdir) else sdir / f"robocap_segment1_video_{cam}.mp4"


def video_times(sdir, cam):
    """t, frame_index (and t_device) of one head camera."""
    sdir = Path(sdir)
    if is_release(sdir):
        return _prefixed(sdir / "videos" / "frame_timestamps.npz", f"head_{cam}", VIDEO_FIELDS)
    return _npz(sdir / f"video_{cam}.npz")


def third_person(sdir):
    """(mp4 path, timestamps dict) of the third-person video, or None."""
    sdir = Path(sdir)
    if is_release(sdir):
        mp4 = sdir / "videos" / "third_person.mp4"
        times = _prefixed(sdir / "videos" / "frame_timestamps.npz", "third_person", VIDEO_FIELDS)
    else:
        vids = sorted((sdir / "mocap").glob("*.mp4"))
        mp4, times = (vids[0] if vids else None), _npz(sdir / "video_third_person.npz")
    return (mp4, times) if mp4 is not None and mp4.is_file() and times is not None else None


def cameras_path(sdir):
    sdir = Path(sdir)
    return sdir / "cameras" / "poses.npz" if is_release(sdir) else sdir / "cameras_zup.npz"


def cameras(sdir):
    """Camera poses: t_<cam>, T_world_<cam>, valid_<cam>."""
    return _npz(cameras_path(sdir))
