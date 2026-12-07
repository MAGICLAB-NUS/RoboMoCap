"""Resumable validation/test evaluation of an FMF checkpoint."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import torch

from fmf.reconstruction.models.backbone import Backbone
from fmf.reconstruction.data.splits import load_split
from fmf.reconstruction.training.utils import Stop
from fmf.reconstruction.config.fmf import METHOD_ID
from fmf.reconstruction.data.windows import load_sessions
from fmf.reconstruction.inference.runner import EvaluationBudgetReached, Runner, evaluate
from fmf.reconstruction.models.fmf import build_model
from fmf.reconstruction.data.provenance import data_signature, file_sha256
from fmf.reconstruction.video.inputs import require_video_dependencies


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--validation-only', action='store_true')
    ap.add_argument('--stop-after-hours', type=float, default=0)
    args = ap.parse_args()
    require_video_dependencies()
    started = time.monotonic()
    state = torch.load(args.ckpt, weights_only=False, map_location='cpu')
    if state['cfg'].get('method_id') != METHOD_ID:
        raise ValueError('Checkpoint belongs to a different method')
    cfg = deepcopy(state['cfg'])
    config = state['config']
    model = build_model(cfg['mode'], cfg['model_config'], cfg['memory']).cuda().eval()
    model.load_state_dict(state['model'], strict=True)
    runner = Runner(model, Backbone().cuda(), cfg)
    output = args.out or args.ckpt.parent / 'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    Stop.flag = False
    Stop.install()
    def stop():
        return Stop.flag or (args.stop_after_hours > 0 and time.monotonic() - started >= args.stop_after_hours * 3600)
    split = load_split()
    identity = file_sha256(args.ckpt)
    va = load_sessions(split['val'], observations=cfg['obs'])
    try:
        val = evaluate(runner, va, out_dir=output / 'predictions/val', tune=True,
            identity=dict(checkpoint=identity, sources=data_signature(va, config)), should_stop=stop)
        results = dict(method_id=METHOD_ID, checkpoint_sha256=identity, step=state['step'], decode=val['decode'])
        results.update({'val/' + k: v for k, v in val.items() if k != 'decode'})
        if not args.validation_only:
            test = load_sessions(split['test'], observations=cfg['obs'])
            value = evaluate(runner, test, out_dir=output / 'predictions/test', dec=val['decode'],
                identity=dict(checkpoint=identity, sources=data_signature(test, config)), should_stop=stop)
            results.update({'test/' + k: v for k, v in value.items() if k != 'decode'})
    except EvaluationBudgetReached as exc:
        print(str(exc))
        return
    tmp = output / 'results.tmp'
    tmp.write_text(json.dumps(results, indent=2, default=float) + '\n')
    tmp.replace(output / 'results.json')
    print(output / 'results.json')


if __name__ == '__main__':
    main()
