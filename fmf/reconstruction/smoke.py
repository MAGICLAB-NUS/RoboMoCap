"""Synthetic CPU check or a real, training-only CUDA forward/backward smoke test."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch

from fmf.reconstruction.data.sessions import compute_stats
from fmf.reconstruction.models.backbone import Backbone
from fmf.reconstruction.data.splits import load_split
from fmf.reconstruction.training.utils import batches
from fmf.reconstruction.config.fmf import load_config
from fmf.reconstruction.data.windows import TrainWindows, empty_intervals, load_sessions
from fmf.reconstruction.losses.fmf import total_loss
from fmf.reconstruction.models.fmf import build_model, optimizer_groups
from fmf.reconstruction.train import step_forward
from fmf.reconstruction.video.inputs import BatchDecoder, require_video_dependencies


def synthetic_batch(device='cpu', n50=40):
    B, E, frames, patches = 1, 4, max(1, n50 * 3 // 10), 4
    intervals = empty_intervals(E)
    intervals['iv_mask'][:2] = intervals['iv_tmask'][:2] = True
    intervals['iv_side'][:2] = [0, 1]
    intervals['iv_a'][:2] = [n50 // 2, n50]
    intervals['iv_b'][:2] = [n50, n50 * 3 // 2]
    intervals['iv_prev'][1] = 0
    intervals['iv_tgt'][1] = [.3, .1, .2]
    intervals['iv_frames_valid'][:2, :2] = True
    intervals['iv_frames'][:2, :2] = [max(frames - 2, 0), frames - 1]
    b = {k: torch.from_numpy(v[None]).to(device) for k, v in intervals.items()}
    b.update(imu=torch.randn(B, n50 * 4, 14, device=device),
        geom=torch.randn(B, n50, 20, device=device), flags=torch.ones(B, n50, 8, device=device),
        pad50=torch.zeros(B, n50, dtype=torch.bool, device=device),
        head_pos50=torch.zeros(B, n50, 3, device=device), head_yaw50=torch.zeros(B, n50, device=device),
        support=torch.zeros(B, n50 * 2, 2, device=device), stable=torch.zeros(B, n50 * 2, 2, device=device),
        boundary=torch.zeros(B, n50 * 2, 2, 2, device=device),
        lmask=torch.ones(B, n50 * 2, 2, dtype=torch.bool, device=device),
        marker_target=torch.randn(B, n50, 2, 4, 3, device=device) * .1,
        marker_valid=torch.ones(B, n50, 2, 4, dtype=torch.bool, device=device),
        plant_id=torch.zeros(B, n50, 2, dtype=torch.long, device=device),
        app_idx50=(torch.arange(n50, device=device) * (15 / 50)).round().long().clamp(max=frames - 1)[None],
        img_valid=torch.ones(B, frames, 2, dtype=torch.bool, device=device),
        cam_valid=torch.ones(B, frames, dtype=torch.bool, device=device),
        patch_mask=torch.ones(B, 2, patches, dtype=torch.bool, device=device),
        R_wc=torch.eye(3, device=device).expand(B, frames, 2, 3, 3).clone(),
        c_w=torch.zeros(B, frames, 2, 3, device=device), rays_c=torch.randn(B, 2, patches, 3, device=device))
    return b, torch.randn(B, frames, 2, patches, 768, device=device)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--recording', action='append', help='Training recording key; repeat to cover known failures')
    ap.add_argument('--updates', type=int, default=1)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    if args.updates < 1:
        ap.error('--updates must be positive')
    config = load_config(args.config)
    torch.manual_seed(config['run']['seed'])
    started = time.monotonic()
    if args.synthetic:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        config = deepcopy(config)
        config['model'].update(d=32, layers=1, ff=64, dropout=0., mamba_state=4,
                               mamba_headdim=16, mamba_backend='torch')
        config['memory'].update(layers=1)
        b, features = synthetic_batch()
        model = build_model('app_res', config['model'], config['memory'])
        backbone = None
        recording = 'synthetic; not a throughput or accuracy measurement'
    else:
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Real-video smoke requires CUDA')
        if args.device == 'cpu':
            torch.set_num_threads(4)
            config['model']['mamba_backend'] = 'torch'
        require_video_dependencies()
        split = load_split()
        keys = args.recording
        if keys is None:
            from fmf.reconstruction.common import cache_dir
            records = json.loads((cache_dir() / 'manifest.json').read_text())['sessions']
            keys = [next(r['key'] for r in records if 'error' not in r and r['key'] in set(split['train']) and r.get('has_rig'))]
        sessions = load_sessions(split['train'], observations=config['data']['observations'],
                                  dense_targets=config['data']['dense_targets'], keys=keys)
        if not sessions:
            raise ValueError('No training recording with head geometry')
        stats = compute_stats(sessions)
        size = config['trainer']['batch_size']
        ds = TrainWindows(sessions, stats, 'app_res', size, config=config, augment=False)
        span = config['data']['window_seconds'] * 100
        items = [ds.chunk(i % len(sessions), min((i // len(sessions)) * span,
                         max(sessions[i % len(sessions)].T - span, 0)) // 20 * 20,
                          np.random.default_rng(i)) for i in range(size)]
        loader = torch.utils.data.DataLoader(items, batch_size=size)
        decoder = BatchDecoder()
        b = next(batches(loader, sessions, decoder, config['data']['pair'], args.device))
        model = build_model('app_res', config['model'], config['memory']).to(args.device)
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        backbone = Backbone().to(args.device)
        recording = [s.rec['key'] for s in sessions]
    optimizer = torch.optim.AdamW(optimizer_groups(model, config['optimizer']['weight_decay']),
                                  lr=config['optimizer']['lr'])
    updates = []
    for i in range(args.updates):
        optimizer.zero_grad(set_to_none=True)
        out = (model(b, features) if args.synthetic else step_forward(model, backbone, dict(b),
               backbone_chunk=config['trainer']['backbone_chunk']))
        loss, parts = total_loss(out, b, config['loss'], yaw_loss=config['yaw_loss'],
                                 auxiliary=config['auxiliary'], step=config['auxiliary']['warmup_steps'])
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not torch.isfinite(loss) or not grads or any(not torch.isfinite(g).all() for g in grads):
            raise FloatingPointError('Nonfinite loss/gradients')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        updates.append(dict(update=i + 1, loss=float(loss.detach()), grad_norm=float(norm)))
        print(f"Training smoke update {i + 1}/{args.updates}: {float(loss.detach()):.5f}", flush=True)
    if not args.synthetic and args.device == 'cuda':
        torch.cuda.synchronize()
    report = dict(passed=True, recording=recording, loss=float(loss.detach()),
        parts={k: float(v) for k, v in parts.items()}, grad_norm=float(norm),
        parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic() - started,
        marker_shape=list(out['markers'].shape), footprint_shape=list(out['fp'].shape),
        updates=updates, device='cpu' if args.synthetic else args.device,
        valid_images=None if args.synthetic else b['img_valid'].sum((0, 1)).tolist(),
        peak_allocated_gib=None if args.synthetic or args.device == 'cpu' else torch.cuda.max_memory_allocated() / 1024 ** 3)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
