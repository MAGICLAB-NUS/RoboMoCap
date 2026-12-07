"""Audit all selected camera headers and cache explicit source-bound availability."""
import argparse
import json
from pathlib import Path

from fmf.reconstruction.data import session_io as streams
from fmf.reconstruction.data.cameras import PAIRS
from fmf.reconstruction.common import DATA, cache_dir
from fmf.reconstruction.data.splits import load_split
from fmf.reconstruction.config.fmf import load_config
from fmf.reconstruction.video.inputs import probe_video


def audit_sessions(sessions, pair, output=None):
    statuses = []
    for i, s in enumerate(sessions):
        for cam in PAIRS[pair]:
            status = probe_video(streams.video_path(DATA / s.rec['session'], cam))
            statuses.append(dict(status, key=s.rec['key'], camera=cam))
        if (i + 1) % 250 == 0:
            print(f'Video header audit: {i + 1}/{len(sessions)} recordings', flush=True)
    report = dict(complete=True, recordings=len(sessions), camera_streams=len(statuses),
                  unavailable=[s for s in statuses if not s['available']])
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output)
    print(f"Video header audit complete: {len(sessions)} recordings, {len(report['unavailable'])} unavailable camera streams", flush=True)
    return report


def main():
    from types import SimpleNamespace
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', type=Path, default=cache_dir() / 'video_audit.json')
    args = ap.parse_args()
    c = load_config(args.config)
    split = load_split()
    records = json.loads((cache_dir() / 'manifest.json').read_text())['sessions']
    selected = [SimpleNamespace(rec=r) for r in records if 'error' not in r and
                r['key'] in set(split['train'] + split['val'])]
    audit_sessions(selected, c['data']['pair'], args.out)


if __name__ == '__main__':
    main()
