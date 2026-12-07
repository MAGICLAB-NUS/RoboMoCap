from types import SimpleNamespace

import numpy as np
import pytest

from fmf.reconstruction.data import provenance


def test_absent_camera_is_recorded_and_restoration_changes_identity(tmp_path, monkeypatch):
    root = tmp_path / 'cache'
    data = tmp_path / 'data'
    for name in ('observations', 'labels', 'targets'):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / 'key.npz').write_bytes(b'required')
    videos = data / 'session/videos'
    videos.mkdir(parents=True)
    (videos / 'head_left_eye.mp4').write_bytes(b'left')
    (videos / 'frame_timestamps.npz').write_bytes(b'timestamps')
    monkeypatch.setattr(provenance, 'cache_dir', lambda: root)
    monkeypatch.setattr(provenance, 'DATA', data)
    monkeypatch.setattr(provenance.streams, 'is_release', lambda _: True)
    sessions = [SimpleNamespace(rec=dict(session='session', key='key'))]
    config = dict(data=dict(observations='observations', pair='eye', dense_targets='targets'))
    first = provenance.data_signature(sessions, config, training=True)
    assert first == provenance.data_signature(sessions, config, training=True)
    (videos / 'head_right_eye.mp4').write_bytes(b'right')
    assert first != provenance.data_signature(sessions, config, training=True)
    (root / 'observations/key.npz').unlink()
    with pytest.raises(FileNotFoundError):
        provenance.data_signature(sessions, config, training=True)


def test_missing_video_remains_invalid_even_when_timestamps_exist(tmp_path, monkeypatch):
    from fmf.reconstruction.video import frames as video
    from fmf.reconstruction.data import session_io as dataset
    videos = tmp_path / 'session/videos'
    videos.mkdir(parents=True)
    (videos / 'head_left_eye.mp4').write_bytes(b'left')
    t = np.arange(3) / 15
    np.savez(videos / 'frame_timestamps.npz', head_left_eye_t=t,
             head_left_eye_frame_index=np.arange(3), head_right_eye_t=t,
             head_right_eye_frame_index=np.arange(3))
    monkeypatch.setattr(video, 'DATA', tmp_path)
    monkeypatch.setattr(dataset, 'is_release', lambda _: True)
    video.video_times.cache_clear()
    try:
        _, valid = video.frame_request('session', 0, 3, 'eye')
        assert valid[:, 0].all() and not valid[:, 1].any()
    finally:
        video.video_times.cache_clear()
