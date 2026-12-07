"""Lossless, source-bound cache of resized frames recovered by the CPU decoder."""
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
from zipfile import BadZipFile

import numpy as np
import torch

from fmf.reconstruction.common import cache_dir
from fmf.reconstruction.video.frames import IN_HW

LOG = logging.getLogger(__name__)


class RecoveryCache:
    def __init__(self, root=None):
        self.root = Path(root or os.environ.get('FMF_RECOVERY_CACHE', cache_dir() / 'video_recovery_v1'))

    def directory(self, source):
        source = Path(source).resolve()
        try:
            st = source.stat()
        except FileNotFoundError:
            return None
        identity = (str(source), st.st_size, st.st_mtime_ns, IN_HW, 'rgb_pts_resize_v1')
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        return self.root / key

    def read(self, source, indices):
        directory = self.directory(source)
        if directory is None or not directory.is_dir():
            return {}
        found = {}
        for index in indices:
            path = directory / f'{index}.npz'
            try:
                with np.load(path, allow_pickle=False) as z:
                    valid = bool(z['available'].item())
                    frame = z['rgb'] if valid else np.zeros((3, *IN_HW), np.uint8)
                    if frame.shape != (3, *IN_HW) or frame.dtype != np.uint8:
                        raise ValueError('Invalid cached frame shape/dtype')
                    found[int(index)] = (torch.from_numpy(frame.copy()), valid)
            except FileNotFoundError:
                continue
            except (OSError, ValueError, EOFError, BadZipFile) as exc:
                LOG.warning('Ignoring invalid recovery cache %s: %s', path, exc)
        return found

    def header_status(self, source):
        directory = self.directory(source)
        if directory is None:
            return None
        try:
            return json.loads((directory / 'header_status.json').read_text())
        except (FileNotFoundError, ValueError, OSError):
            return None

    def write_header_status(self, source, status):
        directory = self.directory(source)
        if directory is None:
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / 'header_status.json'
            temp = path.with_name(f'header_status.{os.getpid()}.{threading.get_ident()}.tmp')
            temp.write_text(json.dumps(status, indent=2) + '\n')
            temp.replace(path)
        except OSError as exc:
            LOG.warning('Cannot persist video header status for %s: %s', source, exc)

    def write(self, source, indices, frames, available):
        directory = self.directory(source)
        if directory is None:
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            frames = frames.detach().cpu().numpy()
            for i, index in enumerate(indices):
                target = directory / f'{index}.npz'
                temporary = target.with_name(f'{index}.{os.getpid()}.{threading.get_ident()}.tmp.npz')
                values = dict(available=np.asarray(bool(available[i])))
                if available[i]:
                    values['rgb'] = frames[i]
                np.savez(temporary, **values)
                temporary.replace(target)
        except OSError as exc:
            # Cache capacity/permissions must not make otherwise valid decoding fail.
            LOG.warning('Recovery cache write failed; continuing uncached: %s', exc)
