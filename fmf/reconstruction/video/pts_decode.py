"""Decode by MP4 sample PTS, preserving holes left by undecodable HEVC frames."""
from functools import lru_cache
import logging
from pathlib import Path

import av
import numpy as np
import torch
from torch.nn import functional as F

from fmf.reconstruction.data import session_io as ds
from fmf.reconstruction.data.cameras import PAIRS
from fmf.reconstruction.common import DATA
from fmf.reconstruction.inference.recording import window_starts
from fmf.reconstruction.video.frames import IN_HW, WIN_FRAMES, grid_times, plan

LOG = logging.getLogger(__name__)
DECODER_VERSION = 'mp4_sample_pts_v2'


@lru_cache(maxsize=16)
def _sample_index(path, size, mtime):
    with av.open(path) as container:
        stream = container.streams.video[0]
        pts = [p.pts for p in container.demux(stream) if p.size]
        dimensions = (stream.codec_context.width, stream.codec_context.height)
    if not pts or any(p is None for p in pts) or len(set(pts)) != len(pts):
        raise ValueError(f'Missing/duplicate packet timestamps: {path}')
    # MP4 video samples are indexed in presentation order, not successful decode order.
    return {p:i for i,p in enumerate(sorted(pts))}, dimensions


def sample_index(path):
    path = Path(path)
    stat = path.stat()
    return _sample_index(str(path),stat.st_size,stat.st_mtime_ns)


def iter_native(path, indices, expected_size=None):
    """Yield exact (sample_index, BGR image); unavailable samples are never substituted."""
    wanted = set(int(i) for i in indices)
    if not wanted:
        return
    mapping,dimensions = sample_index(path)
    if expected_size is not None and tuple(expected_size) != dimensions:
        raise ValueError(f'Calibration/video resolution mismatch: {expected_size} vs {dimensions}: {path}')
    if any(i<0 or i>=len(mapping) for i in wanted):
        raise ValueError(f'Requested sample outside MP4 sample table: {path}')
    found = set()
    errors = 0
    last_index = -1
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.FFmpegError:
                errors += 1
                continue
            for frame in frames:
                if frame.pts not in mapping:
                    raise ValueError(f'Decoded frame has unknown presentation timestamp: {path}')
                index = mapping[frame.pts]
                if index < last_index:
                    raise ValueError(f'Decoder returned non-presentation-order frames: {path}')
                last_index = index
                if index in wanted and index not in found and not frame.is_corrupt:
                    found.add(index)
                    yield index,frame.to_ndarray(format='bgr24')
            if found == wanted or last_index >= max(wanted):
                break
    missing = sorted(wanted-found)
    if missing:
        LOG.warning('Unavailable MP4 samples masked invalid: %s; missing=%s; decode_errors=%d',path,missing,errors)


def session_frames(s, pair='eye', device='cuda'):
    """Frozen-base inputs use the same exact reader as native crops, including missing masks."""
    starts = window_starts(s.T)
    n = starts[-1]*3//20+WIN_FRAMES
    frames = torch.zeros((n,2,3,*IN_HW),dtype=torch.uint8,device=device)
    valid = np.zeros((n,2),bool)
    for view,cam in enumerate(PAIRS[pair]):
        ids,ok = plan(s.rec['session'],cam,grid_times(0,n))
        ok &= grid_times(0,n)*100 < s.T
        destinations = {}
        for k in np.flatnonzero(ok):
            destinations.setdefault(int(ids[k]),[]).append(int(k))
        path = ds.video_path(DATA/s.rec['session'],cam)
        pending,positions = [],[]
        def flush():
            if not pending:
                return
            x = torch.from_numpy(np.stack(pending)).to(device)
            x = F.interpolate(x.float(),size=IN_HW,mode='bilinear',antialias=True,align_corners=False)
            x = x.round_().clamp_(0,255).to(torch.uint8)
            for image,target in zip(x,positions):
                frames[target,view] = image
                valid[target,view] = True
            pending.clear();positions.clear()
        for index,bgr in iter_native(path,destinations):
            pending.append(np.ascontiguousarray(bgr[:,:,::-1].transpose(2,0,1)))
            positions.append(destinations[index])
            if len(pending)==16:
                flush()
        flush()
    return frames,valid
