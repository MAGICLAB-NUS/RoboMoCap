"""Strict, separate experiment schema; never resume historical FMF checkpoints."""
from copy import deepcopy
from pathlib import Path
import math

import yaml

from fmf.reconstruction.config.core import CONFIGS, _merge
from fmf.reconstruction.config.anchors import validate as validate_anchors

METHOD_ID = 'fmf_foot_memory_v1'
BASE = CONFIGS / 'fmf.yaml'


def validate(config):
    c = _merge(yaml.safe_load(BASE.read_text()), config)
    memory = c.pop('memory')
    auxiliary = c.pop('auxiliary')
    data = {k: c['data'].pop(k) for k in ('window_seconds', 'stride_seconds', 'dense_targets',
            'blackout_probability', 'blackout_seconds')}
    runtime = {k: c['trainer'].pop(k) for k in ('backbone_chunk', 'inference_batch_size', 'ckpt_every_seconds')}
    c = validate_anchors(c)
    for k in ('window_seconds', 'stride_seconds', 'blackout_seconds'):
        v = data[k]
        if type(v) is not int or v <= 0:
            raise ValueError(f'data.{k} must be a positive integer')
    if data['window_seconds'] % 4 or data['stride_seconds'] > data['window_seconds']:
        raise ValueError('window_seconds must be a multiple of four and stride must not exceed it')
    if data['blackout_seconds'] >= data['window_seconds']:
        raise ValueError('blackout_seconds must be shorter than the observation window')
    p = data['blackout_probability']
    if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('blackout_probability must be in [0,1]')
    name = data['dense_targets']
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('dense_targets must be a single cache directory name')
    interval = runtime['ckpt_every_seconds']
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval < 0:
        raise ValueError('trainer.ckpt_every_seconds must be finite and nonnegative')
    for k, v in {**{k: v for k, v in runtime.items() if k != 'ckpt_every_seconds'}, **memory}.items():
        if type(v) is not int or v < 1:
            raise ValueError(f'{k} must be a positive integer')
    if 128 % memory['heads']:
        raise ValueError('memory.heads must divide the 128-dimensional foot tokens')
    for k, v in auxiliary.items():
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError(f'auxiliary.{k} must be finite and nonnegative')
    if auxiliary['scale_m'] <= 0 or type(auxiliary['warmup_steps']) is not int:
        raise ValueError('auxiliary.scale_m must be positive and warmup_steps an integer')
    if c['trainer']['group'] != 1:
        raise ValueError('Foot memory uses one complete long window per dataset item; group must be 1')
    if c['model']['event_decoder_layers'] != 0:
        raise ValueError('FMF replaces event attention; event_decoder_layers must be 0')
    if c['yaw_loss']['kind'] != 'angular_smooth_l1':
        raise ValueError('Foot-memory v1 requires circular angular supervision')
    c['data'].update(data)
    c['trainer'].update(runtime)
    c.update(memory=memory, auxiliary=auxiliary)
    return c


def _read(path, chain=()):
    path = Path(path).resolve()
    if path in chain:
        raise ValueError('Config inheritance cycle')
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError('Config must be a mapping')
    parent = raw.pop('extends', None)
    base = yaml.safe_load(BASE.read_text()) if parent is None else _read(path.parent / parent, (*chain, path))
    return _merge(base, raw)


def load_config(path):
    return validate(_read(path))


def resume_config(requested, state):
    if state.get('cfg', {}).get('method_id') != METHOD_ID:
        raise ValueError('Checkpoint belongs to a different method')
    saved = deepcopy(state['config'])
    if saved['run']['name'] != requested['run']['name']:
        raise ValueError('Resume run name differs')
    for k in ('workers', 'ckpt_every', 'stop_after_hours', 'eval_reserve_hours',
              'backbone_chunk', 'inference_batch_size', 'ckpt_every_seconds'):
        saved['trainer'][k] = requested['trainer'][k]
    saved['run']['resume'] = requested['run']['resume']
    return validate(saved)
