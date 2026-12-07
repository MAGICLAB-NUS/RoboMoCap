from copy import deepcopy
import json
from types import SimpleNamespace
import time

import numpy as np
import pytest
import torch

from fmf.reconstruction.common import to_world, wrap
from fmf.reconstruction.config.fmf import BASE, load_config
from fmf.reconstruction.data.windows import window_inputs, window_intervals
from fmf.reconstruction.inference.runner import EvaluationBudgetReached, Runner, evaluate, window_starts
from fmf.reconstruction.smoke import synthetic_batch


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def recording(n=1400):
    iv = np.array([[0, 100, 600, 0, 0, .1, .2, .3, 80, 0],
                   [1, 550, 1000, 0, 0, .4, .1, -.2, 80, 0]], float)
    support = np.zeros((n, 2), bool)
    for row in iv:
        support[int(row[1]):int(row[2]), int(row[0])] = 1
    return SimpleNamespace(T=n, rec=dict(key='fake', session='fake', primitive='P01', actor='train'),
        iv=iv, imu=np.zeros((2 * n, 12), np.float32), imu_valid=np.ones((2 * n, 2), bool),
        geom=np.zeros((n, 13), np.float32), pose_valid=np.ones(n, bool), plane_valid=np.ones(n, bool),
        head_pos=np.zeros((n, 3), np.float32), head_yaw=np.zeros(n, np.float32),
        head_quat=np.tile([0, 0, 0, 1], (n, 1)), support=support,
        stable=support.astype(bool), lvalid=np.ones((n, 2), bool), device='fake')


def config():
    c = load_config(BASE)
    c['model'].update(d=32, layers=1, ff=64, dropout=0., mamba_state=4,
                      mamba_headdim=16, mamba_backend='torch')
    c['memory']['layers'] = 1
    return c


def test_long_window_recording_runner_matches_direct_head_and_ignores_reference_coordinates():
    from fmf.reconstruction.models.fmf import build_model
    from fmf.reconstruction.train import inference_config
    s = recording(1200)
    c = config()
    stats = dict(imu_mean=np.zeros(12), imu_std=np.ones(12), geom_mean=np.zeros(13), geom_std=np.ones(13))
    cfg = inference_config(c, stats)
    m = build_model('app_res', c['model'], c['memory']).eval()
    runner = Runner(m, None, cfg, device='cpu')
    probability, outputs = runner.run(s, sets={'O1': s.iv})
    assert probability.shape == (1200, 2, 4) and np.isfinite(probability).all()
    assert np.isfinite(outputs['O1'][:, 5:8]).all()
    d, _ = window_inputs(s, 0, stats)
    d.update(window_intervals(s, 0, 1200))
    batch = {k: torch.from_numpy(v[None]) for k, v in d.items()}
    direct = m(batch)['fp'][0].detach().numpy()
    for i in range(2):
        xy = to_world(direct[i, :2], d['iv_ayaw'][i], d['iv_axy'][i, :2])
        yaw = wrap(np.arctan2(direct[i, 3], direct[i, 2]) + d['iv_ayaw'][i])
        np.testing.assert_allclose(outputs['O1'][i, 5:8], [*xy, yaw], atol=1e-6)
    rows = s.iv.copy()
    rows[:, 5:8] = 1000
    np.testing.assert_allclose(runner.run(s, sets={'O1': rows})[1]['O1'][:, 5:8], outputs['O1'][:, 5:8])


def test_long_recording_windows_cover_tail_and_short_recording():
    assert window_starts(100, 1200, 600) == [0]
    starts = window_starts(2501, 1200, 600)
    assert starts[-1] + 1200 >= 2501
    covered = np.zeros(2501, bool)
    for a in starts:
        covered[a:min(a + 1200, 2501)] = True
    assert covered.all() and all(a % 20 == 0 for a in starts)


def test_chunked_backbone_augmentation_is_coherent_over_whole_window():
    from fmf.reconstruction.train import step_forward
    class Backbone:
        def __call__(self, images, chunk):
            assert len(images) <= chunk
            return images.float().mean((1, 2, 3))[:, None, None].expand(-1, 4, 768)
    batch = dict(imu=torch.zeros(1, 4, 14), frames=torch.full((1, 6, 2, 3, 288, 512), 128, dtype=torch.uint8))
    features = step_forward(lambda b, f: f, Backbone(), batch, augment=True, backbone_chunk=2)
    assert features.shape == (1, 6, 2, 4, 768)
    for frame in range(1, 6):
        torch.testing.assert_close(features[:, frame], features[:, 0], atol=0, rtol=0)


class FakeRunner:
    video = False
    cfg = dict(mode='fake')

    def __init__(self):
        self.calls = 0

    def run(self, s, frames=None, img_valid=None, dec=None, sets=None):
        self.calls += 1
        probability = np.zeros((s.T, 2, 4))
        probability[:, :, 0] = s.support * .9
        outputs = {}
        if dec is not None:
            outputs['pred'] = np.concatenate([s.iv[:, :9], np.zeros((len(s.iv), 1))], 1)
        if sets:
            outputs['O1'] = np.concatenate([s.iv[:, :9], np.zeros((len(s.iv), 1))], 1)
        return probability, outputs


def test_evaluation_resume_reuses_completed_recordings_and_frozen_decode(tmp_path):
    sessions = [recording(), recording()]
    sessions[1].rec = dict(sessions[1].rec, key='second')
    runner = FakeRunner()
    stop_calls = 0

    def stop():
        nonlocal stop_calls
        stop_calls += 1
        return stop_calls == 5  # two probabilities, tuning, one final recording

    with pytest.raises(EvaluationBudgetReached):
        evaluate(runner, sessions, out_dir=tmp_path, identity='checkpoint', tune=True, should_stop=stop)
    calls = runner.calls
    assert (tmp_path / 'selected_decode.json').exists()
    assert (tmp_path / 'fake.npz').exists() and not (tmp_path / 'second.npz').exists()
    result = evaluate(runner, sessions, out_dir=tmp_path, identity='checkpoint', tune=True)
    assert runner.calls == calls + 1
    again = evaluate(runner, sessions, out_dir=tmp_path, identity='checkpoint', tune=True)
    assert runner.calls == calls + 1 and result == again
    with pytest.raises(ValueError, match='identity'):
        evaluate(runner, sessions, out_dir=tmp_path, identity='different', tune=True)


def test_real_training_loop_resumes_exact_optimizer_and_rng_state(tmp_path, monkeypatch):
    from fmf.reconstruction import train
    from fmf.reconstruction.models.fmf import build_model
    c = config()
    c['model']['dropout'] = .1
    c['trainer'].update(epochs=0, max_steps=2, batch_size=1, accumulate_grad_batches=1,
                         val_windows=1, eval_every=1, ckpt_every=1)
    c['run']['name'] = 'resume_test'
    fixed, _ = synthetic_batch()

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, sessions, stats, mode, n_items, **kwargs):
            self.n = n_items
        def __len__(self):
            return self.n
        def __getitem__(self, i):
            return dict(deepcopy(fixed), sess_idx=torch.zeros(1, dtype=torch.long))

    class Backbone(torch.nn.Module):
        pass

    monkeypatch.setattr(train, 'TrainWindows', Dataset)
    monkeypatch.setattr(train, 'Backbone', Backbone)
    monkeypatch.setattr(train, 'BatchDecoder', lambda: None)
    monkeypatch.setattr(train, 'load_split', lambda *_: dict(train=['train'], val=['val'], test=['test']))
    monkeypatch.setattr(train, 'load_sessions', lambda *a, **k: [recording()])
    monkeypatch.setattr(train, 'compute_stats', lambda _: {})
    monkeypatch.setattr(train, 'data_signature', lambda *a, **k: 'fixed-inputs')
    monkeypatch.setattr(train.wandb, 'init', lambda **kw: SimpleNamespace(finish=lambda: None))
    monkeypatch.setattr(train.wandb, 'log', lambda *a, **kw: None)
    uninterrupted = tmp_path / 'uninterrupted'
    resumed = tmp_path / 'resumed'
    uninterrupted.mkdir()
    resumed.mkdir()
    args = SimpleNamespace(phase='train')
    train._run(args, c, uninterrupted, time.monotonic(), device='cpu')
    full = torch.load(uninterrupted / 'resume.pt', weights_only=False)
    assert full['step'] == 2 and full['phase'] == 'eval'

    def interrupt(values, **kw):
        if 'val/loss' in values and values['optimizer_step'] == 1:
            train.Stop.flag = True
    monkeypatch.setattr(train.wandb, 'log', interrupt)
    train._run(args, c, resumed, time.monotonic(), device='cpu')
    partial = torch.load(resumed / 'resume.pt', weights_only=False)
    assert partial['step'] == 1
    monkeypatch.setattr(train.wandb, 'log', lambda *a, **kw: None)
    train._run(args, c, resumed, time.monotonic(), device='cpu')
    final = torch.load(resumed / 'resume.pt', weights_only=False)
    assert final['step'] == 2 and final['phase'] == 'eval'
    for key in full['model']:
        torch.testing.assert_close(final['model'][key], full['model'][key], atol=0, rtol=0)
    torch.testing.assert_close(final['rng_cpu'], full['rng_cpu'], atol=0, rtol=0)
    assert final['sched'] == full['sched'] and final['best'] == full['best']
    for pid, values in full['opt']['state'].items():
        for key, expected in values.items():
            torch.testing.assert_close(final['opt']['state'][pid][key], expected, atol=0, rtol=0)


def test_checkpoint_frequency_uses_updates_or_elapsed_time():
    from fmf.reconstruction.train import checkpoint_due
    assert not checkpoint_due(9, 10, 100, 180, 279)
    assert checkpoint_due(10, 10, 100, 180, 101)
    assert checkpoint_due(9, 10, 100, 180, 280)
    assert not checkpoint_due(9, 10, 100, 0, 1000)


def test_replayed_optimizer_step_does_not_force_wandb_history_backward(monkeypatch):
    from fmf.reconstruction import train
    history = []
    monkeypatch.setattr(train.wandb, 'log', lambda values, **kw: history.append((values, kw)))
    train.log_metrics({'train/loss': 3.}, 2)
    train.log_metrics({'train/loss': 2.}, 1)
    assert [v['optimizer_step'] for v, _ in history] == [2, 1]
    assert all('step' not in kw for _, kw in history)


def test_interrupted_checkpoint_write_preserves_previous_state(tmp_path, monkeypatch):
    from fmf.reconstruction import train
    path = tmp_path / 'resume.pt'
    train.save_atomic(dict(step=10), path)
    def interrupted(obj, f):
        f.write(b'incomplete checkpoint')
        raise OSError('simulated interruption')
    monkeypatch.setattr(train.torch, 'save', interrupted)
    with pytest.raises(OSError, match='interruption'):
        train.save_atomic(dict(step=20), path)
    assert torch.load(path, weights_only=False)['step'] == 10
