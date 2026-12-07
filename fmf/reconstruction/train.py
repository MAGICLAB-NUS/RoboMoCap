"""Train foot-motion memory from scratch; GPU runs are explicit CLI invocations."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time

import torch
import wandb

from fmf.reconstruction.common import RUNS as RUNS_ROOT
from fmf.reconstruction.config.core import as_namespace, effective_config, write_config
from fmf.reconstruction.data.sessions import ResumeSampler, compute_stats
from fmf.reconstruction.models.backbone import Backbone, validate_backbone
from fmf.reconstruction.data.splits import load_split
from fmf.reconstruction.video.frames import MEAN, STD, to_input
from fmf.reconstruction.training.utils import Stop, batches, safe, worker_init
from fmf.reconstruction.config.fmf import METHOD_ID, load_config, resume_config
from fmf.reconstruction.data.windows import TrainWindows, load_sessions
from fmf.reconstruction.inference.runner import EvaluationBudgetReached, Runner, evaluate
from fmf.reconstruction.losses.fmf import total_loss
from fmf.reconstruction.models.fmf import build_model, optimizer_groups
from fmf.reconstruction.data.provenance import data_signature, file_sha256
from fmf.reconstruction.video.inputs import BatchDecoder, DECODER_VERSION, require_video_dependencies
from fmf.reconstruction.training.timing import PerformanceMeter
from fmf.reconstruction.video.audit import audit_sessions

RUNS = RUNS_ROOT


def save_atomic(obj, path):
    """Flush checkpoint data and its rename to disk before reporting a saved state."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def checkpoint_due(step, every, last_saved, interval_seconds, now):
    return step % every == 0 or (interval_seconds > 0 and now - last_saved >= interval_seconds)


def configure_metrics(run):
    define = getattr(run, 'define_metric', None)
    if define is not None:
        safe(define, 'optimizer_step')
        for prefix in ('train/*', 'val/*'):
            safe(define, prefix, step_metric='optimizer_step')


def log_metrics(values, step):
    # W&B history may be ahead of the last durable checkpoint after a crash.
    # Let its internal row counter advance and use optimizer_step for the x-axis.
    safe(wandb.log, dict(values, optimizer_step=step))


def autocast(device):
    kind = torch.device(device).type
    return torch.autocast(kind, torch.bfloat16, enabled=kind == 'cuda')


def step_forward(model, backbone, batch, augment=False, backbone_chunk=16, meter=None):
    features = None
    if backbone is not None and 'frames' in batch:
        frames = batch.pop('frames')
        B, count, V = frames.shape[:3]
        # Photometric jitter remains coherent across the entire window/view.
        # Backbone activations and input normalization are bounded in memory.
        step = max(1, backbone_chunk // V)
        pieces = []
        photometric = None
        if augment:
            def draw(lo, hi):
                return torch.rand(B, 1, V, 1, 1, 1, device=frames.device) * (hi - lo) + lo
            photometric = (draw(.75, 1.25), draw(.75, 1.25), draw(.8, 1.2))
        for start in range(0, count, step):
            raw = frames[:, start:start + step]
            if photometric is None:
                x = to_input(raw)
            else:
                brightness, contrast, gamma = photometric
                x = raw.float() / 255
                mean = x.mean((3, 4, 5), keepdim=True)
                x = (((x - mean) * contrast + mean) * brightness).clamp(1e-4, 1) ** gamma
                x = x.flatten(0, 2)
                x = ((x - MEAN.to(x.device)) / STD.to(x.device)).to(torch.bfloat16)
            validity = batch.get('img_valid')
            selected = (None if validity is None else validity[:, start:start + step].flatten().nonzero().flatten())
            with meter.measure('backbone') if meter else nullcontext():
                if selected is None:
                    f = backbone(x, chunk=backbone_chunk)
                elif len(selected):
                    live = backbone(x[selected], chunk=backbone_chunk)
                    f = live.new_zeros(len(x), live.shape[-2], 768)
                    f[selected] = live
                else:
                    patches = (x.shape[-2] // 16) * (x.shape[-1] // 16)
                    f = x.new_zeros(len(x), patches, 768)
            pieces.append(f.reshape(B, -1, V, f.shape[-2], 768))
        features = torch.cat(pieces, 1)
    with autocast(batch['imu'].device):
        with meter.measure('forward') if meter else nullcontext():
            return model(batch, features)


@torch.no_grad()
def validate(model, backbone, loader, config, step):
    model.eval()
    totals, count = {}, 0
    for batch in loader:
        out = step_forward(model, backbone, batch, backbone_chunk=config['trainer']['backbone_chunk'])
        # Selection objective is fixed at full auxiliary strength throughout training.
        loss, parts = total_loss(out, batch, config['loss'], yaw_loss=config['yaw_loss'],
            auxiliary=config['auxiliary'], step=max(step, config['auxiliary']['warmup_steps']))
        for k, v in dict(loss=loss, **parts).items():
            totals[k] = totals.get(k, 0.) + float(v)
        count += 1
    model.train()
    if not count:
        raise ValueError('Empty validation loader')
    return {k: v / count for k, v in totals.items()}


def inference_config(config, stats):
    return dict(method_id=METHOD_ID, stats=stats, mode=config['model']['mode'],
                imu_set=config['data']['imu_set'], pair=config['data']['pair'],
                obs=config['data']['observations'],
                data=deepcopy(config['data']), model_config=deepcopy(config['model']),
                memory=deepcopy(config['memory']), backbone_chunk=config['trainer']['backbone_chunk'],
                inference_batch_size=config['trainer']['inference_batch_size'], decoder_version=DECODER_VERSION)


def restore_rng(state, device):
    torch.set_rng_state(state['rng_cpu'])
    if torch.device(device).type == 'cuda':
        torch.cuda.set_rng_state(state['rng_cuda'], device=device)


def checkpoint(path, *, model, optimizer, schedule, step, best, phase, config, cfg, signature, device):
    save_atomic(dict(model=model.state_dict(), opt=optimizer.state_dict(), sched=schedule.state_dict(),
                     step=step, best=best, phase=phase, config=config, cfg=cfg, data_signature=signature,
                     rng_cpu=torch.get_rng_state(),
                     rng_cuda=torch.cuda.get_rng_state(device) if torch.device(device).type == 'cuda' else None), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--phase', choices=('auto', 'train', 'eval'), default='auto')
    ap.add_argument('--print-config', action='store_true')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--smoke-updates', type=int, default=0, help='Isolated short run through the real training/validation loop')
    ap.add_argument('--smoke-recording', action='append', help='Training recording key for the isolated integration run')
    args = ap.parse_args()
    started = time.monotonic()
    config = load_config(args.config)
    if args.print_config:
        import yaml
        print(yaml.safe_dump(config, sort_keys=False))
        return
    if args.smoke_updates < 0:
        ap.error('--smoke-updates must be nonnegative')
    if args.smoke_recording and not args.smoke_updates:
        ap.error('--smoke-recording requires --smoke-updates')
    if args.device == 'cpu' and not args.smoke_updates:
        ap.error('CPU mode is restricted to --smoke-updates integration runs')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Full training requires CUDA; use fmf.reconstruction.smoke --synthetic for CPU validation')
    if args.smoke_updates:
        if args.phase == 'eval':
            ap.error('An integration smoke run does not perform final evaluation')
        args.phase = 'train'
        config['run']['name'] += '_integration_' + args.device
        config['trainer'].update(epochs=0, max_steps=args.smoke_updates, accumulate_grad_batches=1,
            eval_every=args.smoke_updates, val_windows=1, quick=False, stop_after_hours=0)
        if args.device == 'cpu':
            config['model']['mamba_backend'] = 'torch'
            torch.set_num_threads(4)
    a = as_namespace(config)
    directory = RUNS / a.name
    directory.mkdir(parents=True, exist_ok=True)
    # Prevent two writers from updating this experiment at once.
    import fcntl
    with (directory / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('This run already has an active writer') from exc
        _run(args, config, directory, started, device=args.device)


def _run(args, config, directory, started, device='cuda'):
    if torch.device(device).type == 'cuda':
        require_video_dependencies()
        validate_backbone()
    state = None
    resume = directory / 'resume.pt'
    if resume.exists():
        if not config['run']['resume']:
            raise ValueError('Run already has a checkpoint; choose a new run.name to start again')
        state = torch.load(resume, map_location='cpu', weights_only=False)
        config = resume_config(config, state)
        if state['phase'] == 'done' and (directory / 'results.json').exists():
            print(directory / 'results.json')
            return
    elif (directory / 'best.pt').exists():
        raise ValueError('Existing best checkpoint has no resume checkpoint; choose a fresh run name')
    a = as_namespace(config)
    if config['model']['mamba_backend'] == 'triton':
        from fmf.reconstruction.models.preflight import main as preflight
        preflight()
    torch.manual_seed(a.seed)
    split = load_split()
    smoke = bool(getattr(args, 'smoke_updates', 0))
    train_keys = getattr(args, 'smoke_recording', None) if smoke else None
    val_keys = None
    if smoke:
        from fmf.reconstruction.common import cache_dir
        records = json.loads((cache_dir() / 'manifest.json').read_text())['sessions']
        if train_keys is None:
            eligible = [r for r in records if 'error' not in r and r['key'] in set(split['train']) and r.get('has_rig')]
            report = cache_dir() / 'video_audit.json'
            unavailable = ({r['key'] for r in json.loads(report.read_text())['unavailable']}
                           if report.exists() else set())
            affected = next((r['key'] for r in eligible if r['key'] in unavailable), None)
            control = next((r['key'] for r in eligible if r['key'] not in unavailable), None)
            train_keys = list(dict.fromkeys(key for key in (affected, control) if key is not None))
            if not train_keys:
                raise ValueError('No eligible training recording for integration smoke')
        print(f'Integration training keys: {train_keys}; manifest: {cache_dir() / "manifest.json"}', flush=True)
        val_keys = split['val'][:1]
    tr = load_sessions(split['train'], observations=a.obs, dense_targets=config['data']['dense_targets'], keys=train_keys)
    va = load_sessions(split['val'], observations=a.obs,
                       dense_targets=config['data']['dense_targets'], keys=val_keys)
    if a.quick:
        tr, va = tr[:2], va[:2]
        a.epochs, a.steps, a.eval_every, a.val_windows = 0, 4, 2, 2
    signature = data_signature(tr + va, config, training=True)
    if state and signature != state['data_signature']:
        raise ValueError('Training/validation inputs changed; choose a new run name')
    if torch.device(device).type == 'cuda':
        audit_sessions(tr + va, a.pair, directory / 'video_audit.json')
    stats = state['cfg']['stats'] if state else compute_stats(tr)
    dataset = TrainWindows(tr, stats, a.mode, a.steps * a.accum * a.bs if not a.epochs else 0,
        config=config, epochs=a.epochs, multiple=a.bs * a.accum, seed=a.seed)
    per_epoch = dataset.per_epoch // (a.bs * a.accum) if a.epochs else None
    if a.epochs:
        a.steps = a.epochs * per_epoch
    a.eval_every = a.eval_every or per_epoch or 250
    config = effective_config(config, a)
    write_config(config, directory / 'config.yaml')
    cfg = inference_config(config, stats)
    model = build_model(a.mode, config['model'], config['memory']).to(device)
    backbone = Backbone().to(device)
    optimizer = torch.optim.AdamW(optimizer_groups(model, a.wd), lr=a.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
        min(1., (step + 1) / a.warmup) * .5 * (1 + math.cos(math.pi *
        min(1., max(0, step - a.warmup) / max(1, a.steps - a.warmup)))))
    step, best = (state['step'], state['best']) if state else (0, float('inf'))
    if state:
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['opt'])
        schedule.load_state_dict(state['sched'])
        restore_rng(state, device)
    if args.phase == 'eval' and step < a.steps:
        raise ValueError('--phase eval requires completed training')
    logging_options = dict(mode='disabled') if smoke else {}
    run = wandb.init(project=a.project, entity=a.entity, name=a.name, group=a.wandb_group,
        id=a.name, resume='allow', dir=str(directory), config=config, allow_val_change=True, **logging_options)
    configure_metrics(run)
    Stop.flag = False
    Stop.install()
    last_saved = time.monotonic()

    def save(phase):
        nonlocal last_saved
        checkpoint(resume, model=model, optimizer=optimizer, schedule=schedule, step=step, best=best,
                   phase=phase, config=config, cfg=cfg, signature=signature, device=device)
        last_saved = time.monotonic()

    def expired():
        return Stop.flag or (a.stop_after_hours > 0 and time.monotonic() - started >= a.stop_after_hours * 3600)

    if state is None:
        save('train')
    if expired():
        save('eval' if step >= a.steps else 'train')
        safe(run.finish)
        return
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.bs,
        sampler=ResumeSampler(len(dataset), step * a.accum * a.bs), num_workers=a.workers,
        worker_init_fn=worker_init, persistent_workers=a.workers > 0,
        pin_memory=torch.device(device).type == 'cuda',
        generator=torch.Generator().manual_seed(a.seed))
    validation = TrainWindows(va, stats, a.mode, max(a.val_windows, a.bs), config=config,
                              augment=False, seed=12345)
    validation_loader = torch.utils.data.DataLoader(validation, batch_size=a.bs, num_workers=0,
                                                   generator=torch.Generator().manual_seed(12345))
    decoder = BatchDecoder()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    meter = PerformanceMeter(device)
    input_started = time.perf_counter()
    for i, batch in enumerate(batches(loader, tr, decoder, a.pair, device)):
        if step >= a.steps:
            break
        meter.input_wait += time.perf_counter() - input_started
        out = step_forward(model, backbone, batch, augment=True,
                           backbone_chunk=config['trainer']['backbone_chunk'], meter=meter)
        loss, parts = total_loss(out, batch, config['loss'], yaw_loss=config['yaw_loss'],
                                 auxiliary=config['auxiliary'], step=step)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite training loss at update {step}')
        with meter.measure('backward'):
            (loss / a.accum).backward()
        if (i + 1) % a.accum:
            input_started = time.perf_counter()
            continue
        with meter.measure('optimizer'):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        step += 1
        meter.updates += 1
        if step % 50 == 0 or step == 1:
            performance = meter.report()
            values = dict(loss=float(loss.detach()), grad_norm=float(norm), lr=schedule.get_last_lr()[0],
                          **{k: float(v) for k, v in parts.items()}, **performance)
            if per_epoch:
                values['epoch_hours_estimate'] = performance['seconds_per_update'] * per_epoch / 3600
            log_metrics({'train/' + k: v for k, v in values.items()}, step)
            print(f"update {step}/{a.steps}: loss={values['loss']:.4f} grad_norm={float(norm):.3f} "
                  f"sec/update={performance['seconds_per_update']:.2f} "
                  f"input_wait={performance['input_wait_s_per_update']:.2f}s "
                  f"DINO={performance.get('backbone_s_per_update', 0):.2f}s "
                  f"forward={performance.get('forward_s_per_update', 0):.2f}s "
                  f"backward={performance.get('backward_s_per_update', 0):.2f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            save('train')  # Preserve the current update before a potentially long validation.
            # DataLoader iterator creation consumes Torch RNG even with deterministic data.
            # fork_rng prevents validation from changing the future training dropout sequence.
            devices = [torch.cuda.current_device()] if torch.device(device).type == 'cuda' else []
            with meter.exclude(), torch.random.fork_rng(devices=devices):
                metrics = validate(model, backbone, batches(validation_loader, va, decoder, a.pair, device), config, step)
            if not math.isfinite(metrics['loss']):
                raise FloatingPointError('Nonfinite validation loss')
            log_metrics({'val/' + k: v for k, v in metrics.items()}, step)
            ck = dict(model=model.state_dict(), cfg=cfg, config=config, step=step)
            save_atomic(ck, directory / 'last.pt')
            if metrics['loss'] < best:
                best = metrics['loss']
                save_atomic(ck, directory / 'best.pt')
            print(f"validation at {step}: {metrics['loss']:.4f}", flush=True)
            save('train')
        elif checkpoint_due(step, a.ckpt_every, last_saved,
                            config['trainer']['ckpt_every_seconds'], time.monotonic()):
            save('train')
        if expired():
            save('eval' if step >= a.steps else 'train')
            safe(run.finish)
            return
        input_started = time.perf_counter()
    save('eval')
    if args.phase == 'train' or (a.stop_after_hours > 0 and time.monotonic() - started >
                                (a.stop_after_hours - config['trainer']['eval_reserve_hours']) * 3600):
        print('Training complete; resume with --phase eval for final evaluation', flush=True)
        safe(run.finish)
        return
    selected = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(selected['model'], strict=True)
    model.eval()
    runner = Runner(model, backbone, cfg, device=device)
    identity = file_sha256(directory / 'best.pt')
    try:
        val = evaluate(runner, va, tune=True, out_dir=directory / 'predictions/val',
                       identity=dict(checkpoint=identity, sources=data_signature(va, config)), should_stop=expired)
        test_sessions = load_sessions(split['test'], observations=a.obs)
        test = evaluate(runner, test_sessions, dec=val['decode'], out_dir=directory / 'predictions/test',
                        identity=dict(checkpoint=identity, sources=data_signature(test_sessions, config)), should_stop=expired)
    except EvaluationBudgetReached as exc:
        # Resume model/optimizer state remains the final TRAINING state, not best.pt.
        print(str(exc), flush=True)
        safe(run.finish)
        return
    results = dict(method_id=METHOD_ID, checkpoint_sha256=identity, step=selected['step'], decode=val['decode'])
    for name, value in (('val', val), ('test', test)):
        results.update({name + '/' + k: v for k, v in value.items() if k != 'decode'})
    temporary = directory / 'results.tmp'
    temporary.write_text(json.dumps(results, indent=2, default=float) + '\n')
    temporary.replace(directory / 'results.json')
    # Change only phase on the existing final-state checkpoint, preserving exact resume state.
    state = torch.load(resume, map_location='cpu', weights_only=False)
    state['phase'] = 'done'
    save_atomic(state, resume)
    safe(run.finish)
    print(directory / 'results.json')


if __name__ == '__main__':
    main()
