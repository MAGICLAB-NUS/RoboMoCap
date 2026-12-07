import numpy as np
import pytest
import torch

from fmf.reconstruction.video import inputs as video


def test_missing_pyav_is_reported_before_video_training(monkeypatch):
    monkeypatch.setattr(video, 'find_spec', lambda _: None)
    with pytest.raises(RuntimeError, match='pip install'):
        video.require_video_dependencies()


def test_missing_video_samples_preserve_requested_indices(monkeypatch):
    monkeypatch.setattr(video.streams, 'video_path', lambda *a: 'fake.mp4')
    requested = []
    def read(path, indices):
        requested.extend(indices)
        frames = torch.stack([torch.full((3, 2, 2), i, dtype=torch.uint8) for i in indices])
        return frames, np.array([i != 2 for i in indices])
    monkeypatch.setattr(video, 'read_frames', read)
    frames, valid = video.decode('fake', 'left_eye', np.array([0, 2, 2, 3]), np.ones(4, bool), device='cpu')
    assert requested == [0, 2, 3]
    assert valid.tolist() == [True, False, False, True]
    assert int(frames[-1, 0, 0, 0]) == 3


def test_nvdec_failure_uses_exact_pts_fallback(monkeypatch):
    def unavailable(*args, **kwargs):
        raise IndexError('missing samples')
    monkeypatch.setattr(video, '_decoder', unavailable)
    expected = (torch.zeros(2, 3, 2, 2, dtype=torch.uint8), np.array([False, True]))
    calls = []
    def fallback(path, indices):
        calls.append((path, indices))
        return expected
    monkeypatch.setattr(video, 'exact_fallback', fallback)
    actual = video.read_frames('fake.mp4', [2, 3])
    assert actual is expected and calls == [('fake.mp4', [2, 3])]


def test_pts_fallback_keeps_holes_and_converts_bgr(monkeypatch):
    pytest.importorskip('av', reason='PTS recovery needs PyAV')
    from fmf.reconstruction.video import pts_decode as exact
    monkeypatch.setattr(video, 'probe_video', lambda _: dict(available=True))
    monkeypatch.setattr(exact, 'sample_index', lambda _: ({10: 0, 20: 1, 30: 2}, (2, 2)))
    bgr = np.zeros((2, 2, 3), np.uint8)
    bgr[..., 2] = 120
    monkeypatch.setattr(exact, 'iter_native', lambda *a: iter([(2, bgr)]))
    frames, valid = video.exact_fallback('fake.mp4', [1, 2])
    assert valid.tolist() == [False, True] and not frames[0].any()
    assert (frames[1, 0] == 120).all() and not frames[1, 2].any()


@pytest.mark.parametrize('stage', ['open', 'decode'])
def test_nvdec_codec_exception_at_open_or_decode_uses_recovery(monkeypatch, stage):
    nvc = pytest.importorskip('PyNvVideoCodec')
    resets = []
    def fail():
        raise nvc.PyNvVCException('CreateFormatContext: Invalid data found when processing input')
    class Decoder:
        def get_batch_frames_by_index(self, indices):
            fail()
    def decoder(path, reset=False):
        resets.append(reset)
        if stage == 'open':
            fail()
        return Decoder()
    expected = (torch.zeros(1, 3, 2, 2, dtype=torch.uint8), np.ones(1, bool))
    monkeypatch.setattr(video, '_decoder', decoder)
    monkeypatch.setattr(video, 'exact_fallback', lambda *a: expected)
    assert video.read_frames('bad-for-nvdec.mp4', [1]) is expected
    assert resets == [False, True]


def test_cuda_runtime_errors_are_not_silently_sent_to_video_recovery(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('CUDA illegal memory access')
    monkeypatch.setattr(video, '_decoder', fail)
    monkeypatch.setattr(video, 'exact_fallback', lambda *a: pytest.fail('Unexpected recovery'))
    with pytest.raises(RuntimeError, match='CUDA illegal'):
        video.read_frames('video.mp4', [1])


def test_unreadable_pts_fallback_reports_exact_video_path(monkeypatch):
    av = pytest.importorskip('av')
    from fmf.reconstruction.video import pts_decode as exact
    monkeypatch.setattr(video, 'probe_video', lambda _: dict(available=True))
    def fail(path):
        raise av.error.OSError(5, 'Input/output error')
    monkeypatch.setattr(exact, 'sample_index', fail)
    with pytest.raises(video.VideoDecodeError, match='broken-file.mp4'):
        video.exact_fallback('/data/broken-file.mp4', [1])


def test_invalid_container_is_masked_and_persisted_without_repeated_decoding(tmp_path, monkeypatch):
    pytest.importorskip('av')
    from fmf.reconstruction.video.recovery_cache import RecoveryCache
    source = tmp_path / 'broken.mp4'
    source.write_bytes(b'not a valid mp4')
    cache = RecoveryCache(tmp_path / 'cache')
    monkeypatch.setattr(video, 'RECOVERY_CACHE', cache)
    frames, ok = video.exact_fallback(source, [1, 2])
    assert not frames.any() and not ok.any()
    status = cache.header_status(source)
    assert status['reason'] == 'invalid_container' and not status['available']
    monkeypatch.setattr(video.streams, 'video_path', lambda *a: source)
    monkeypatch.setattr(video, 'read_frames', lambda *a: pytest.fail('Cached corrupt stream must not decode again'))
    _, valid = video.decode('session', 'left_eye', np.array([3, 4]), np.ones(2, bool), device='cpu')
    assert not valid.any()
    source.write_bytes(b'a changed source has a different identity')
    assert cache.header_status(source) is None


def test_probe_does_not_hide_transient_io_failure(tmp_path, monkeypatch):
    av = pytest.importorskip('av')
    from fmf.reconstruction.video.recovery_cache import RecoveryCache
    source = tmp_path / 'video.mp4'
    source.write_bytes(b'source')
    cache = RecoveryCache(tmp_path / 'cache')
    monkeypatch.setattr(video, 'RECOVERY_CACHE', cache)
    def fail(*a, **k):
        raise av.error.OSError(5, 'Input/output error')
    monkeypatch.setattr(av, 'open', fail)
    with pytest.raises(av.FFmpegError):
        video.probe_video(source)
    assert cache.header_status(source) is None


def test_timestamp_requests_beyond_video_sample_table_are_masked(monkeypatch):
    pytest.importorskip('av')
    from fmf.reconstruction.video import pts_decode as exact
    monkeypatch.setattr(video, 'probe_video', lambda _: dict(available=True))
    monkeypatch.setattr(exact, 'sample_index', lambda _: ({10: 0, 20: 1}, (2, 2)))
    calls = []
    def samples(path, indices):
        calls.append(indices)
        return iter([(1, np.ones((2, 2, 3), np.uint8))])
    monkeypatch.setattr(exact, 'iter_native', samples)
    _, valid = video.exact_fallback('video.mp4', [1, 2, 3])
    assert calls == [[1]] and valid.tolist() == [True, False, False]
