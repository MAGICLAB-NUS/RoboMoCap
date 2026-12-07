"""NVDEC (PyNvVideoCodec) decoding straight to CUDA tensors, resized to the model input size.

Decoders are not thread-safe: each thread keeps its own small LRU of open decoders.
"""
import itertools
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from fmf.reconstruction.data.cameras import PAIRS
from fmf.reconstruction.data import session_io as ds
from fmf.reconstruction.common import DATA
from fmf.reconstruction.video.frames import IN_HW

_local = threading.local()
LOG = logging.getLogger(__name__)


class VideoDecodeError(RuntimeError):
    """A requested frame could not be decoded without substituting another frame."""


def _decoder(path, reset=False):
    """One persistent decoder per thread, re-pointed at new files (destroying decoders costs ~0.25 s each)."""
    import PyNvVideoCodec as nvc
    if reset:
        # Old frame buffers may still be in use by resize kernels on this thread's stream.
        torch.cuda.current_stream().synchronize()
        _local.dec = None
        _local.path = None
    d = getattr(_local, "dec", None)
    if d is None:
        d = _local.dec = nvc.SimpleDecoder(path, gpu_id=torch.cuda.current_device(), use_device_memory=True,
                                           output_color_type=nvc.OutputColorType.RGBP)
        _local.path = path
    elif _local.path != path:
        d.reconfigure_decoder(path)
        _local.path = path
    return d


def _cpu_frames(path, indices, return_valid=False):
    """Rare recovery path: sequential decode guarantees the requested MP4 frame indices.

    OpenCV's RGB conversion differs slightly from NVDEC. Log every fallback and retain
    the usual GPU resize; never substitute neighboring frames or silently skip data.
    """
    import cv2
    cap = cv2.VideoCapture(path)
    wanted, frames = set(indices), {}
    height, width = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    try:
        if not cap.isOpened():
            raise VideoDecodeError(f"cannot open video: {path}")
        for index in range(max(indices) + 1):
            if not cap.grab():
                break
            if index in wanted:
                ok, bgr = cap.retrieve()
                if ok:
                    frames[index] = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))
    finally:
        cap.release()
    missing = sorted(wanted - frames.keys())
    if missing and not return_valid:
        raise VideoDecodeError(f"sequential fallback could not decode {path}; missing frame indices {missing}")
    if return_valid:
        if height <= 0 or width <= 0:
            raise VideoDecodeError(f"cannot determine video dimensions: {path}")
        valid = np.array([i in frames for i in indices], bool)
        output = torch.zeros(len(indices), 3, height, width, dtype=torch.uint8)
        for k, index in enumerate(indices):
            if index in frames:
                output[k] = frames[index]
        if missing:
            LOG.warning("Unavailable video frames masked invalid: %s frames=%s", path, missing)
        return output, valid
    return torch.stack([frames[i] for i in indices])


def _read_frames(path, indices, return_valid=False):
    """Retry an incomplete NVDEC request once with a fresh decoder, then decode exact frames on CPU."""
    errors = []
    for attempt in range(2):
        decoder = _decoder(path, reset=bool(attempt))
        try:
            frames = decoder.get_batch_frames_by_index(indices)
            if len(frames) != len(indices):
                raise VideoDecodeError(f"returned {len(frames)} of {len(indices)} requested frames")
            output = torch.stack([torch.from_dlpack(frame) for frame in frames])
            return (output, np.ones(len(indices), bool)) if return_valid else output
        except (IndexError, VideoDecodeError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            LOG.warning("NVDEC recovery attempt %d/2: %s frames=%s: %s", attempt + 1, path, indices, error)
    LOG.warning("NVDEC failed twice; using sequential OpenCV fallback: %s frames=%s", path, indices)
    try:
        return _cpu_frames(path, indices, return_valid=True) if return_valid else _cpu_frames(path, indices)
    except VideoDecodeError as error:
        raise VideoDecodeError(f"{error}; NVDEC failures: {'; '.join(errors)}") from error


def _resize(x):
    """uint8 (N, 3, 1080, 1920) -> uint8 (N, 3, 288, 512) with antialiasing."""
    y = F.interpolate(x.float(), size=IN_HW, mode="bilinear", antialias=True, align_corners=False)
    return y.round_().clamp_(0, 255).to(torch.uint8)


def decode_session(session, n, pair="eye"):
    """The first n frames of the global 15 Hz grid for both views -> uint8 (n, V, 3, H, W) on GPU, valid (n, V)."""
    from fmf.reconstruction.video.frames import grid_times, plan
    times = grid_times(0, n)
    outs, vals = [], []
    for cam in PAIRS[pair]:
        ids, ok = plan(session, cam, times)
        frames, available = decode(session, cam, ids, ok, return_valid=True)
        outs.append(frames)
        vals.append(available)
    torch.cuda.current_stream().synchronize()
    return torch.stack(outs, 1), np.stack(vals, 1)


def decode(session, cam, frame_ids, valid, out=None, return_valid=False):
    """Frames by mp4 index -> uint8 (N, 3, H, W); return_valid also reports unavailable frames.

    Without return_valid, missing requested frames raise rather than returning unmarked zeros.
    """
    n = len(frame_ids)
    available = np.array(valid, dtype=bool, copy=True)
    if out is None:
        out = torch.zeros(n, 3, *IN_HW, dtype=torch.uint8, device="cuda")
    k = np.flatnonzero(valid)
    if not len(k):
        return (out, available) if return_valid else out
    path = str(ds.video_path(DATA / session, cam))
    ids = np.asarray(frame_ids)[k]
    if (ids < 0).any():
        raise VideoDecodeError(f"negative valid frame index requested: {path}")
    uniq, inv = np.unique(ids, return_inverse=True)
    for c in range(0, len(uniq), 64):
        requested = uniq[c:c + 64].tolist()
        if return_valid:
            frames, frame_valid = _read_frames(path, requested, return_valid=True)
        else:
            frames = _read_frames(path, requested)
            frame_valid = np.ones(len(requested), bool)
        x = _resize(frames.to(device=out.device))
        sel = (inv >= c) & (inv < c + 64)
        out[torch.from_numpy(k[sel]).to(out.device)] = x[torch.from_numpy(inv[sel] - c).to(out.device)]
        available[k[sel]] = frame_valid[inv[sel] - c]
    return (out, available) if return_valid else out


class BatchDecoder:
    """Parallel decode -> GPU frames (B,N,V,3,H,W) and actual validity (B,N,V)."""

    def __init__(self, threads=8):
        self.device = torch.cuda.current_device() if torch.cuda.is_available() else None
        self.ex = ThreadPoolExecutor(threads)
        self.bg = ThreadPoolExecutor(1)

    def __call__(self, sessions, frame_ids, valid, pair="eye"):
        if self.device is not None:
            torch.cuda.set_device(self.device)
        B, N, V = frame_ids.shape
        jobs = [self.ex.submit(self._one, sessions[b], PAIRS[pair][v], frame_ids[b, :, v], valid[b, :, v], self.device)
                for b in range(B) for v in range(V)]
        res = [f.result() for f in jobs]
        frames = torch.stack([r[0] for r in res]).view(B, V, N, 3, *IN_HW).transpose(1, 2).contiguous()
        available = np.stack([r[1] for r in res]).reshape(B, V, N).transpose(0, 2, 1).copy()
        return frames, available

    @staticmethod
    def _one(session, cam, ids, ok, device=None):
        if device is not None:
            torch.cuda.set_device(device)
        st = getattr(_local, "stream", None)
        if st is None:
            st = _local.stream = torch.cuda.Stream()
        with torch.cuda.stream(st):  # keep decode-side kernels off the training stream
            x = decode(session, cam, ids, ok, return_valid=True)
        st.synchronize()
        return x

    def submit(self, *a, **k):
        """Asynchronous variant, to overlap decoding of the next batch with the current step."""
        return self.bg.submit(self, *a, **k)


def _service_loop(in_q, out_q):
    """Decode worker process: (req_id, session, cam, ids, ok) -> (req_id, uint8 CPU tensor in shared memory).
    CPU hand-off is cheaper than opening a CUDA IPC handle per tensor."""
    torch.cuda.set_device(0)
    while True:
        req = in_q.get()
        if req is None:
            break
        rid, session, cam, ids, ok = req
        x = decode(session, cam, ids, ok).cpu()
        out_q.put((rid, x))


class DecodeService:
    """Decoding in separate processes so it overlaps with training (decode threads were serialised by the GIL)."""

    def __init__(self, procs=8):
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.in_q, self.out_q = ctx.Queue(), ctx.Queue()
        self.procs = [ctx.Process(target=_service_loop, args=(self.in_q, self.out_q), daemon=True) for _ in range(procs)]
        for p in self.procs:
            p.start()
        self.ids = itertools.count()
        self.done = {}

    def submit(self, sessions, frame_ids, valid, pair="eye"):
        B, N, V = frame_ids.shape
        rids = []
        for b in range(B):
            for v in range(V):
                rid = next(self.ids)
                rids.append(rid)
                self.in_q.put((rid, sessions[b], PAIRS[pair][v], frame_ids[b, :, v], valid[b, :, v]))
        return _Pending(self, rids, B, V, N)

    def __call__(self, *a, **k):
        return self.submit(*a, **k).result()

    def _get(self, rid):
        while rid not in self.done:
            r, x = self.out_q.get()
            self.done[r] = x.cuda(non_blocking=True)
        return self.done.pop(rid)

    def close(self):
        for _ in self.procs:
            self.in_q.put(None)


class _Pending:
    def __init__(self, svc, rids, B, V, N):
        self.svc, self.rids, self.B, self.V, self.N = svc, rids, B, V, N

    def result(self):
        res = [self.svc._get(r) for r in self.rids]
        return torch.stack(res).view(self.B, self.V, self.N, 3, *IN_HW).transpose(1, 2).contiguous()
