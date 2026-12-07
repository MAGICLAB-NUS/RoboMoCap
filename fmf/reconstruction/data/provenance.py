"""Bind resumable runs to their observation, label, target and video sources."""
import hashlib
import json
import logging
from pathlib import Path

from fmf.reconstruction.data import session_io as streams
from fmf.reconstruction.data.cameras import PAIRS
from fmf.reconstruction.common import DATA, cache_dir
from fmf.reconstruction.data.targets import fingerprint

LOG = logging.getLogger(__name__)


def optional_fingerprint(path):
    """Record absent camera sources explicitly so adding them changes run identity."""
    try:
        return fingerprint(path)
    except FileNotFoundError:
        LOG.warning('Missing camera source; affected visual inputs will be unavailable: %s', path)
        return dict(path=str(Path(path).resolve()), missing=True)


def data_signature(sessions, config, *, training=False):
    root = cache_dir()
    sources = []
    for s in sessions:
        paths = [root / config['data']['observations'] / f"{s.rec['key']}.npz",
                 root / 'labels' / f"{s.rec['key']}.npz"]
        optional = [streams.video_path(DATA / s.rec['session'], cam) for cam in PAIRS[config['data']['pair']]]
        sdir = DATA / s.rec['session']
        if streams.is_release(sdir):
            optional.append(sdir / 'videos/frame_timestamps.npz')
        else:
            optional.extend(sdir / f'video_{cam}.npz' for cam in PAIRS[config['data']['pair']])
        if training:
            paths.append(root / config['data']['dense_targets'] / f"{s.rec['key']}.npz")
        # Preserve the original ordering/signatures for fully present recordings.
        sources.extend(fingerprint(p) for p in paths[:2])
        sources.extend(optional_fingerprint(p) for p in optional)
        sources.extend(fingerprint(p) for p in paths[2:])
    payload = dict(keys=[s.rec['key'] for s in sessions], sources=sources)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
