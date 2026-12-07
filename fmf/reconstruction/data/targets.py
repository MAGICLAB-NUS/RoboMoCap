"""Versioned, training-only dense sole-marker targets; no marker reader in inference."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np

from fmf.reconstruction.data import session_io as streams
from fmf.reconstruction.common import DATA, FEET, SOLE_MARKERS, cache_dir
from fmf.reconstruction.data.sessions import BAD_FP, F
from fmf.reconstruction.data.splits import load_split
from fmf.reconstruction.config.fmf import METHOD_ID, load_config

TARGET_VERSION = 'sole_markers_head_yaw_50hz_v1'


def fingerprint(path):
    path = Path(path).resolve()
    st = path.stat()
    return dict(path=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns)


def sources(rec, root, observations):
    sdir = DATA / rec['session']
    mocap = ([sdir / 'motions/markers.npz', sdir / 'motions/skeleton.npz']
             if streams.is_release(sdir) else [sdir / 'mocap_zup.npz'])
    return [root / observations / f"{rec['key']}.npz", root / 'labels' / f"{rec['key']}.npz", *mocap]


def interpolate_markers(t, points, valid, query, max_gap=.05):
    """Interpolate adjacent ORIGINAL samples only, never skipping an invalid sample."""
    t, query = np.asarray(t), np.asarray(query)
    if len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Marker timestamps must be finite, strictly increasing and contain >=2 samples')
    hi = np.clip(np.searchsorted(t, query), 0, len(t) - 1)
    exact = np.isclose(t[hi], query, atol=1e-9, rtol=0)
    lo = np.where(exact, hi, np.maximum(hi - 1, 0))
    finite = np.isfinite(points).all(-1) & np.asarray(valid, bool)[:, None, None]
    ok = finite[lo] & finite[hi]
    ok &= ((query >= t[0]) & (query <= t[-1]) & (t[hi] - t[lo] <= max_gap))[:, None, None]
    w = (query - t[lo]) / np.maximum(t[hi] - t[lo], 1e-12)
    result = points[lo] * (1 - w[:, None, None, None]) + points[hi] * w[:, None, None, None]
    return np.where(ok[..., None], result, 0).astype(np.float32), ok


def to_head(points, position, yaw):
    delta = points - position[:, None, None]
    c, s = np.cos(yaw)[:, None, None], np.sin(yaw)[:, None, None]
    return np.stack([c * delta[..., 0] + s * delta[..., 1],
                     -s * delta[..., 0] + c * delta[..., 1], delta[..., 2]], -1)


def make_targets(mocap, obs, labels):
    names = list(mocap['marker_names'])
    ids = [[names.index(side + name) for name in SOLE_MARKERS] for side in FEET]
    points = mocap['markers_m'][:, ids]
    if len(points) != len(mocap['t']):
        raise ValueError('Marker samples and mocap timestamps do not align')
    query = obs['t'][::2]
    world, valid = interpolate_markers(mocap['t'], points, mocap['valid'], query)
    pv = obs['pose_valid'][::2].astype(bool)
    pv &= np.isfinite(obs['head_pos'][::2]).all(-1) & np.isfinite(obs['head_yaw'][::2])
    valid &= pv[:, None, None]
    local = to_head(world, obs['head_pos'][::2], obs['head_yaw'][::2])
    local = np.where(valid[..., None], local, 0).astype(np.float32)
    plant = np.full((len(query), 2), -1, np.int64)
    for ri, row in enumerate(labels['intervals']):
        if int(row[F['flags']]) & BAD_FP:
            continue
        side = int(row[F['side']])
        active = (np.arange(len(query)) * 2 >= row[F['start']]) & (np.arange(len(query)) * 2 < row[F['end']])
        active &= labels['stable'][::2, side].astype(bool) & pv
        plant[active, side] = ri
    return dict(t=query, markers=local, marker_valid=valid, plant_id=plant)


def prepare_record(rec, root, observations, directory):
    inputs = sources(rec, root, observations)
    identity = dict(version=TARGET_VERSION, observations=observations,
                    sources=[fingerprint(p) for p in inputs])
    # A processed rig changed after this cache was written: require an explicit refresh.
    rig = streams.rig_path(DATA / rec['session'])
    if rig.exists() and rig.stat().st_mtime_ns > inputs[0].stat().st_mtime_ns:
        raise ValueError(f"Stale observations for {rec['key']}; refresh geometry into a separate observation variant")
    path = directory / f"{rec['key']}.npz"
    if path.exists():
        with np.load(path) as old:
            if json.loads(str(old['identity'].item())) == identity:
                return
        raise ValueError(f'Target provenance changed: {path}; use a new target directory')
    with np.load(inputs[0]) as obs, np.load(inputs[1]) as labels:
        values = make_targets(streams.mocap(DATA / rec['session']), obs, labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp, **values, identity=np.asarray(json.dumps(identity)))
    temp.replace(path)


@lru_cache(8)
def load_targets(path):
    with np.load(path) as z:
        identity = json.loads(str(z['identity'].item()))
        if identity['version'] != TARGET_VERSION:
            raise ValueError(f'Wrong dense target version: {path}')
        for source in identity['sources']:
            if fingerprint(source['path']) != source:
                raise ValueError(f'Stale dense target: {path}; source changed')
        return {k: z[k] for k in ('t', 'markers', 'marker_valid', 'plant_id')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--limit', type=int, default=0, help='Partial preparation; never marks the cache ready')
    args = ap.parse_args()
    config = load_config(args.config)
    split = load_split()
    root = cache_dir()
    records = json.loads((root / 'manifest.json').read_text())['sessions']
    selected = [r for r in records if 'error' not in r and r['key'] in set(split['train'] + split['val'])]
    if not selected:
        raise ValueError('No training/validation recordings selected')
    directory = root / config['data']['dense_targets']
    directory.mkdir(parents=True, exist_ok=True)
    readiness = directory / 'readiness.json'
    identity = dict(method_id=METHOD_ID, version=TARGET_VERSION, observations=config['data']['observations'],
                    keys=sorted(r['key'] for r in selected))
    if readiness.exists():
        previous = json.loads(readiness.read_text())
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError('Dense cache cohort/settings changed; use a new target directory')
    # Fail closed during an interrupted refresh; completed recordings remain reusable.
    readiness.write_text(json.dumps(dict(identity, complete=False), indent=2) + '\n')
    for i, rec in enumerate(selected[:args.limit] if args.limit else selected):
        prepare_record(rec, root, config['data']['observations'], directory)
        if i % 25 == 0:
            print(f"dense targets {i + 1}/{len(selected)}: {rec['key']}", flush=True)
    tmp = readiness.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(identity, complete=not bool(args.limit)), indent=2) + '\n')
    tmp.replace(readiness)
    print(readiness)


if __name__ == '__main__':
    main()
