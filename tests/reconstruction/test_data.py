from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from fmf.reconstruction.data.sessions import window_inputs as original_inputs
from fmf.reconstruction.config.fmf import BASE, METHOD_ID, load_config, resume_config, validate
from fmf.reconstruction.data.windows import (TrainWindows, dense_window, select_contact_frames, window_inputs,
                                             window_intervals)
from fmf.reconstruction.data.targets import (TARGET_VERSION, fingerprint, interpolate_markers, load_targets,
                                             make_targets, to_head)


def test_recording_selection_accepts_keys_and_paths_without_crossing_split():
    from fmf.reconstruction.data.windows import select_recordings
    records = [dict(key='locomanipulation__LM11__session_014', session='actions/locomanipulation/LM11/session_014', actor='train', family='LM'),
               dict(key='held_out', session='actions/P/P01/session_001', actor='test', family='P')]
    for key in ('locomanipulation__LM11__session_014', 'actions/locomanipulation/LM11/session_014',
                ' locomanipulation/LM11/session_014/ '):
        assert select_recordings(records, [records[0]['key']], keys=[key]) == records[:1]
    with pytest.raises(ValueError, match='held_out'):
        select_recordings(records, [records[0]['key']], keys=['held_out'])
    with pytest.raises(ValueError, match='my-cache/manifest.json'):
        select_recordings(records, [records[0]['key']], keys=['typo'], source='my-cache/manifest.json')
    assert select_recordings(records, [records[0]['key']]) == records[:1]
    with pytest.raises(ValueError, match='missing'):
        select_recordings(records, ['absent'])


def session(n=1400):
    iv = np.asarray([[0, 100, 200, 0, 0, .1, .2, .3, 80, 0],
                     [1, 650, 750, 0, 0, .4, .1, -.2, 80, 0],
                     [0, 1050, 1150, 0, 0, .5, .3, .2, 80, 0]], float)
    return SimpleNamespace(T=n, rec=dict(key='fake', session='fake', primitive='P01', actor='train'),
        iv=iv, imu=np.zeros((2 * n, 12), np.float32), imu_valid=np.ones((2 * n, 2), bool),
        geom=np.zeros((n, 13), np.float32), pose_valid=np.ones(n, bool), plane_valid=np.ones(n, bool),
        head_pos=np.zeros((n, 3), np.float32), head_yaw=np.linspace(-1, 1, n, dtype=np.float32),
        head_quat=np.tile([0, 0, 0, 1], (n, 1)), support=np.zeros((n, 2)),
        stable=np.ones((n, 2), bool), lvalid=np.ones((n, 2), bool), device='fake')


def stats():
    return dict(imu_mean=np.zeros(12), imu_std=np.ones(12), geom_mean=np.zeros(13), geom_std=np.ones(13))


def test_long_window_shapes_common_yaw_origin_and_original_unchanged():
    s = session()
    before, _ = original_inputs(s, 0, stats(), 'app_res')
    d, pv = window_inputs(s, 0, stats())
    assert d['imu'].shape == (2400, 14) and d['geom'].shape == (600, 20)
    assert len(pv) == 1200 and not d['pad50'].any()
    np.testing.assert_allclose(d['geom'][:, 12], np.sin(s.head_yaw[:1200:2] - s.head_yaw[600]), atol=1e-7)
    after, _ = original_inputs(s, 0, stats(), 'app_res')
    for k in before:
        np.testing.assert_array_equal(before[k], after[k])


def test_boundary_padding_and_pose_dropout_mask_dense_targets():
    s = session(1400)
    d, pv = window_inputs(s, -200, stats(), pose_drop=(300, 400))
    assert d['pad50'][:100].all() and d['pad50'][150:200].all()
    target = dict(t=np.arange(700) / 50, markers=np.ones((700, 2, 4, 3)),
                  marker_valid=np.ones((700, 2, 4), bool), plant_id=np.zeros((700, 2), int))
    dense = dense_window(target, -200, 1200, d['pad50'])
    assert not dense['marker_valid'][:100].any()
    assert not dense['marker_valid'][150:200].any()
    assert dense['marker_valid'][200:].all()


def test_tracking_gap_between_50hz_samples_still_resets_memory():
    s = session()
    s.pose_valid[501] = False
    d, _ = window_inputs(s, 0, stats())
    assert d['pad50'][250]


def test_contacts_and_visual_keys_extend_past_four_seconds_and_preserve_predecessor():
    s = session()
    s.iv[0, 2] = 600
    s.iv[1, 2] = 1000
    d = window_intervals(s, 0, 1200, frame_ok=np.ones(180, bool))
    assert d['iv_mask'].sum() == 3
    assert d['iv_prev'][1] == 0 and d['iv_prev'][2] == 1
    assert d['iv_frames'][2].max() > 60
    s.pose_valid[500] = False
    d = window_intervals(s, 0, 1200, pv=s.pose_valid[:1200])
    assert d['iv_prev'][1] == -1


def test_interpolation_never_skips_invalid_samples_or_large_gaps():
    t = np.array([0., .01, .02, .2])
    points = np.zeros((4, 2, 4, 3))
    points[:, :, :, 0] = t[:, None, None]
    positions, ok = interpolate_markers(t, points, np.array([1, 0, 1, 1]), np.array([0., .005, .015, .02, .1, .2]))
    assert ok[:, 0, 0].tolist() == [True, False, False, True, False, True]
    assert np.isfinite(positions).all()


def test_dense_targets_frame_convention_quality_and_no_stable_fallback():
    n = 20
    t = np.arange(n) / 100
    marker_names = [side + name for side in ('L', 'R') for name in ('Heel', 'MT1', 'MT5', 'Toe')]
    points = np.arange(24).reshape(1, 8, 3).repeat(n, 0) * .01
    mocap = dict(t=t, marker_names=marker_names, markers_m=points, valid=np.ones(n, bool))
    obs = dict(t=t, pose_valid=np.ones(n, bool), head_pos=np.tile([.2, .3, 1.], (n, 1)),
               head_yaw=np.full(n, np.pi / 2))
    labels = dict(intervals=np.array([[0, 0, 20, 0, 0, 0, 0, 0, 10, 0],
                                       [1, 0, 20, 0, 0, 0, 0, 0, 10, 1]], float),
                  stable=np.ones((n, 2), bool))
    result = make_targets(mocap, obs, labels)
    assert result['markers'].shape == (10, 2, 4, 3)
    np.testing.assert_allclose(result['markers'][0, 0, 0], [-.29, .2, -.98], atol=1e-6)
    assert (result['plant_id'][:, 0] == 0).all() and (result['plant_id'][:, 1] == -1).all()
    assert result['marker_valid'].all()


def test_target_provenance_rejects_changed_sources(tmp_path):
    source = tmp_path / 'source'
    source.write_text('old')
    path = tmp_path / 'targets.npz'
    np.savez(path, t=np.arange(3), markers=np.zeros((3, 2, 4, 3)), marker_valid=np.ones((3, 2, 4), bool),
             plant_id=np.zeros((3, 2)), identity=json.dumps(dict(version=TARGET_VERSION, sources=[fingerprint(source)])))
    assert len(load_targets(str(path))['t']) == 3
    load_targets.cache_clear()
    source.write_text('changed')
    with pytest.raises(ValueError, match='Stale'):
        load_targets(str(path))


def test_strict_config_and_resume_preserve_science():
    c = load_config(BASE)
    requested = deepcopy(c)
    requested['data']['window_seconds'] = 16
    requested['trainer']['backbone_chunk'] = 8
    restored = resume_config(requested, dict(cfg=dict(method_id=METHOD_ID), config=c))
    assert restored['data']['window_seconds'] == 12 and restored['trainer']['backbone_chunk'] == 8
    with pytest.raises(ValueError, match='different method'):
        resume_config(c, dict(cfg=dict(method_id='other_method'), config=c))
    c['data']['window_second'] = 12
    with pytest.raises(ValueError, match='unknown'):
        validate(c)


@pytest.mark.parametrize('field,value', [('window_seconds', 10), ('stride_seconds', 20),
                                        ('blackout_probability', float('nan')), ('dense_targets', '../targets')])
def test_invalid_data_configuration_is_rejected(field, value):
    c = load_config(BASE)
    c['data'][field] = value
    with pytest.raises(ValueError):
        validate(c)


def test_epoch_resume_replays_identical_long_windows(monkeypatch):
    from fmf.reconstruction.data import sessions as base_data
    monkeypatch.setattr(base_data, 'prefetch_times', lambda *a, **k: None)
    c = load_config(BASE)
    c['data']['yaw_sampling_fraction'] = 0
    ds = TrainWindows([session()], stats(), 'app_res', config=c, epochs=2, multiple=2)
    # Exercise the real epoch planner and sampler while avoiding video I/O.
    ds.chunk = lambda si, a, rng: (si, a, int(rng.integers(100000)))
    all_items = [ds[i] for i in range(len(ds))]
    resumed = TrainWindows([session()], stats(), 'app_res', config=c, epochs=2, multiple=2)
    resumed.chunk = ds.chunk
    assert [resumed[i] for i in range(1, len(ds))] == all_items[1:]
    assert all(a % 20 == 0 for _, a, _ in all_items)
