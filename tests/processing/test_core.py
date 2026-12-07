import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from robomocap.io.session import Session, discover
from robomocap.sync.align import estimate_alignment


def _fake_release(root):
    s = root / "actions/locomotion_primitives/P01/session_001"
    (s / "raw/mocap").mkdir(parents=True)
    (s / "raw/sensors").mkdir(parents=True)
    (s / "videos").mkdir()
    (s / "raw/manifest.json").write_text(json.dumps({
        "dataset_path": "EgoMotionActions/20260908/P01/20260908_123019_session169",
        "device_ids": {"main": "dev0"}, "mocap_capture": {"participant": "Alice"}}))
    for f in ("raw/mocap/Body0.csv", "raw/mocap/Tracker0.csv", "raw/mocap/Box.csv",
              "raw/sensors/robocap_imu_right.db", "videos/head_left_eye.mp4"):
        (s / f).write_bytes(b"x" * 2048)
    (root / "metadata").mkdir()
    (root / "metadata/session_map.csv").write_text(
        "release_path,source_session\nactions/locomotion_primitives/P01/session_001,20260908/P01/20260908_123019_session169\n")
    return s


def test_session_layout(tmp_path):
    _fake_release(tmp_path)
    rels = discover(tmp_path, ["20260908/P01/*"])
    assert rels == ["actions/locomotion_primitives/P01/session_001"]
    assert discover(tmp_path, ["actions/*/P02/*"]) == []
    s = Session(tmp_path, rels[0])
    assert s.source == "20260908/P01/20260908_123019_session169"
    assert s.batch == "20260908" and s.primitive == "P01" and s.device() == "dev0"
    assert s.main_body() == "Body0"
    req = s.required_files()
    assert req["mocap_body_csv"].name == "Body0.csv"
    assert req["imu_head_right"].name == "robocap_imu_right.db"
    assert req["video_left_eye"].name == "head_left_eye.mp4"
    assert req["imu_head_left"] is None
    assert [p.stem for p in s.object_files()] == ["Box"]
    assert s.participant() == ("alice", "manifest")


def test_alignment_recovers_offset():
    rng = np.random.default_rng(0)
    rate, dur, lag = 120.0, 50.0, 1.25
    t = np.arange(0, dur, 1 / rate)
    w = np.cumsum(rng.normal(size=(len(t), 3)), axis=0) * 0.02
    w = np.stack([np.convolve(w[:, k], np.ones(25) / 25, mode="same") for k in range(3)], 1)
    rot = Rotation.identity()
    q = [rot.as_quat()]
    for k in range(1, len(t)):
        rot = rot * Rotation.from_rotvec(w[k] / rate)
        q.append(rot.as_quat())
    tk = SimpleNamespace(quaternions=np.array(q)[:, None], valid=np.ones(len(t), bool), rate=rate)
    # IMU on its own clock: mocap = rig + lag.
    t_imu = np.arange(0, dur - 2, 1 / 200.0)
    speed = np.interp(t_imu + lag, t, np.linalg.norm(w, axis=1))
    al = estimate_alignment(t_imu, speed, tk)
    assert al["peak_corr"] > 0.6
    assert abs(al["offset_s"] - lag) < 0.01
