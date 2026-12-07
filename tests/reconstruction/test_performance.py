import numpy as np
import torch

from fmf.reconstruction.video.frames import IN_HW
from fmf.reconstruction.video.recovery_cache import RecoveryCache
from fmf.reconstruction.training.timing import PerformanceMeter


def test_recovery_cache_is_lossless_preserves_missing_and_invalidates_source(tmp_path):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'original')
    cache = RecoveryCache(tmp_path / 'cache')
    frames = torch.randint(0, 256, (2, 3, *IN_HW), dtype=torch.uint8)
    cache.write(source, [3, 4], frames, np.array([True, False]))
    values = cache.read(source, [3, 4, 5])
    assert set(values) == {3, 4}
    torch.testing.assert_close(values[3][0], frames[0], atol=0, rtol=0)
    assert values[3][1] and not values[4][1] and not values[4][0].any()
    source.write_bytes(b'new content')
    assert cache.read(source, [3, 4]) == {}


def test_repeated_cpu_recovery_is_read_from_disk_without_redecoding(tmp_path, monkeypatch):
    from fmf.reconstruction.video import inputs as video
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'source')
    monkeypatch.setattr(video.streams, 'video_path', lambda *a: source)
    monkeypatch.setattr(video, 'RECOVERY_CACHE', RecoveryCache(tmp_path / 'cache'))
    calls = []
    def read(path, indices):
        calls.append(indices)
        frames = torch.stack([torch.full((3, 2, 2), i, dtype=torch.uint8) for i in indices])
        return frames, np.array([i != 2 for i in indices])
    monkeypatch.setattr(video, 'read_frames', read)
    ids = np.array([1, 2, 3])
    first, valid = video.decode('session', 'left_eye', ids, np.ones(3, bool), device='cpu')
    assert calls == [[1, 2, 3]]
    # A new cache instance simulates restarting the training process.
    monkeypatch.setattr(video, 'RECOVERY_CACHE', RecoveryCache(tmp_path / 'cache'))
    second, valid2 = video.decode('session', 'left_eye', ids, np.ones(3, bool), device='cpu')
    torch.testing.assert_close(first[valid], second[valid], atol=0, rtol=0)
    np.testing.assert_array_equal(valid, valid2)
    assert calls == [[1, 2, 3]]


def test_corrupt_recovery_entry_is_ignored(tmp_path):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'source')
    cache = RecoveryCache(tmp_path / 'cache')
    directory = cache.directory(source)
    directory.mkdir(parents=True)
    (directory / '1.npz').write_bytes(b'incomplete')
    assert cache.read(source, [1]) == {}


def test_performance_meter_aggregates_microbatches_per_optimizer_update(monkeypatch):
    from fmf.reconstruction.training import timing
    clock = [100.]
    monkeypatch.setattr(timing.time, 'perf_counter', lambda: clock[0])
    meter = PerformanceMeter('cpu')
    for _ in range(2):
        with meter.measure('backbone'):
            clock[0] += 2
    meter.input_wait = 1.
    meter.updates = 1
    clock[0] += 1
    with meter.exclude():
        clock[0] += 20  # Validation is not attributed to training throughput.
    result = meter.report()
    assert result['seconds_per_update'] == 5
    assert result['backbone_s_per_update'] == 4
    assert result['input_wait_s_per_update'] == 1
    assert meter.updates == 0 and not meter.events


def test_backbone_skips_unavailable_images_and_preserves_valid_features():
    from fmf.reconstruction.train import step_forward
    class Backbone:
        def __init__(self):
            self.count = 0
        def __call__(self, images, chunk):
            self.count += len(images)
            return images.float().mean((1, 2, 3))[:, None, None].expand(-1, 576, 768)
    frames = torch.randint(0, 256, (1, 3, 2, 3, 288, 512), dtype=torch.uint8)
    valid = torch.tensor([[[True, False], [False, True], [True, False]]])
    full = Backbone()
    expected = step_forward(lambda b, f: f, full, dict(imu=torch.zeros(1, 4, 14), frames=frames.clone()), backbone_chunk=2)
    sparse = Backbone()
    actual = step_forward(lambda b, f: f, sparse,
        dict(imu=torch.zeros(1, 4, 14), frames=frames.clone(), img_valid=valid), backbone_chunk=2)
    assert full.count == 6 and sparse.count == 3
    torch.testing.assert_close(actual[valid], expected[valid], atol=1e-7, rtol=1e-6)
    assert not actual[~valid].any()


def test_all_missing_images_do_not_call_backbone():
    from fmf.reconstruction.train import step_forward
    def forbidden(*args, **kwargs):
        raise AssertionError('Unavailable images must not run DINO')
    batch = dict(imu=torch.zeros(1, 4, 14), frames=torch.zeros(1, 2, 2, 3, 288, 512, dtype=torch.uint8),
                 img_valid=torch.zeros(1, 2, 2, dtype=torch.bool))
    features = step_forward(lambda b, f: f, forbidden, batch, backbone_chunk=2)
    assert features.shape == (1, 2, 2, 576, 768) and not features.any()
