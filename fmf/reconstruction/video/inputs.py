"""NVDEC inputs with a PTS-aware fallback; missing samples never shift later frames."""
import logging
from functools import lru_cache
from importlib.util import find_spec

import numpy as np
import torch

from fmf.reconstruction.data import session_io as streams
from fmf.reconstruction.common import DATA
from fmf.reconstruction.video.nvdec import BatchDecoder as BaseDecoder, VideoDecodeError, _decoder, _resize
from fmf.reconstruction.video.frames import IN_HW
from fmf.reconstruction.video.recovery_cache import RecoveryCache

DECODER_VERSION = 'foot_memory_nvdec_pts_fallback_v1'
LOG = logging.getLogger(__name__)
RECOVERY_CACHE = RecoveryCache()


def probe_video(path):
    """Check container/video stream once; do not classify transient I/O errors as corruption."""
    import av
    from pathlib import Path
    if not Path(path).is_file():
        return dict(available=False, reason='missing', path=str(path))
    saved = RECOVERY_CACHE.header_status(path)
    if saved is not None:
        return saved
    try:
        with av.open(str(path)) as container:
            videos = container.streams.video
            ok = bool(videos) and videos[0].codec_context.width > 0 and videos[0].codec_context.height > 0
            status = dict(available=ok, reason='readable' if ok else 'no_video_stream', path=str(path))
    except av.error.InvalidDataError as exc:
        status = dict(available=False, reason='invalid_container', path=str(path), error=str(exc))
    RECOVERY_CACHE.write_header_status(path, status)
    if not status['available']:
        LOG.warning('Camera stream unavailable; recording retained: %s (%s)', path, status['reason'])
    return status


def require_video_dependencies():
    if find_spec('av') is None:
        raise RuntimeError('PyAV is required for exact video recovery. In the ego2motion environment run: '
                           'python -m pip install "av>=14,<17"')


def exact_fallback(path, indices):
    # Lazy import: PyAV is needed for this recovery path, not config inspection.
    import av
    from fmf.reconstruction.video.pts_decode import iter_native, sample_index
    if not probe_video(path)['available']:
        return torch.zeros(len(indices), 3, *IN_HW, dtype=torch.uint8), np.zeros(len(indices), bool)
    try:
        mapping, (width, height) = sample_index(path)
        output = torch.zeros(len(indices), 3, height, width, dtype=torch.uint8)
        available = np.zeros(len(indices), bool)
        destinations = {int(index): i for i, index in enumerate(indices)}
        if any(index < 0 for index in indices):
            raise ValueError('Negative video sample index')
        usable = [index for index in indices if index < len(mapping)]
        for index, bgr in iter_native(path, usable):
            i = destinations[index]
            output[i] = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))
            available[i] = True
    except av.FFmpegError as exc:
        raise VideoDecodeError(f'PTS-aware recovery cannot decode video {path}: {exc}') from exc
    return output, available


@lru_cache(1)
def nvdec_error_types():
    # Codec exceptions inherit directly from Exception, not RuntimeError.
    try:
        from PyNvVideoCodec import PyNvVCException
    except ImportError:
        return (IndexError, VideoDecodeError)
    return (IndexError, VideoDecodeError, PyNvVCException)


def read_frames(path, indices):
    for attempt in range(2):
        try:
            decoder = _decoder(str(path), reset=bool(attempt))
            frames = decoder.get_batch_frames_by_index(indices)
            if len(frames) != len(indices):
                raise VideoDecodeError('Incomplete NVDEC batch')
            return torch.stack([torch.from_dlpack(f) for f in frames]), np.ones(len(indices), bool)
        except nvdec_error_types() as exc:
            LOG.warning('NVDEC retry %d/2 for %s: %s', attempt + 1, path, exc)
    return exact_fallback(path, indices)


def decode(session, cam, ids, valid, device='cuda', reader=None):
    available = np.asarray(valid, bool).copy()
    output = torch.zeros(len(ids), 3, *IN_HW, dtype=torch.uint8, device=device)
    destinations = np.flatnonzero(available)
    if not len(destinations):
        return output, available
    requested = np.asarray(ids)[destinations]
    if (requested < 0).any():
        raise VideoDecodeError('Negative valid sample index')
    unique, inverse = np.unique(requested, return_inverse=True)
    path = streams.video_path(DATA / session, cam)
    status = RECOVERY_CACHE.header_status(path)
    if status is not None and not status['available']:
        available[:] = False
        return output, available
    for start in range(0, len(unique), 64):
        indices = unique[start:start + 64].tolist()
        cached = RECOVERY_CACHE.read(path, indices)
        resized = torch.zeros(len(indices), 3, *IN_HW, dtype=torch.uint8, device=device)
        ok = np.zeros(len(indices), bool)
        cached_positions = [i for i, index in enumerate(indices) if index in cached]
        if cached_positions:
            values = torch.stack([cached[indices[i]][0] for i in cached_positions]).to(device)
            resized[torch.as_tensor(cached_positions, device=device)] = values
            ok[cached_positions] = [cached[indices[i]][1] for i in cached_positions]
        missing_positions = [i for i, index in enumerate(indices) if index not in cached]
        if missing_positions:
            requested_indices = [indices[i] for i in missing_positions]
            frames, recovered_ok = (reader or read_frames)(path, requested_indices)
            live = _resize(frames.to(device))
            resized[torch.as_tensor(missing_positions, device=device)] = live
            ok[missing_positions] = recovered_ok
            # NVDEC returns CUDA tensors; only cache actual CPU recovery results.
            if frames.device.type == 'cpu':
                RECOVERY_CACHE.write(path, requested_indices, live, recovered_ok)
        selected = (inverse >= start) & (inverse < start + 64)
        target = destinations[selected]
        output[torch.as_tensor(target, device=device)] = resized[torch.as_tensor(inverse[selected] - start, device=device)]
        available[target] = ok[inverse[selected] - start]
    return output, available


class BatchDecoder(BaseDecoder):
    @staticmethod
    def _one(session, cam, ids, ok, device=None):
        if device is None:
            return decode(session, cam, ids, ok, device='cpu', reader=exact_fallback)
        if device is not None:
            torch.cuda.set_device(device)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            output = decode(session, cam, ids, ok)
        stream.synchronize()
        return output
