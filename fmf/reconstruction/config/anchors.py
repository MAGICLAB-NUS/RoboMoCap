"""Schema of the Mamba-2 anchor model settings (model, edge losses, yaw loss) underneath the FMF schema."""
from copy import deepcopy
import math
import yaml

from fmf.reconstruction.config.core import CONFIGS, _merge, validate as validate_core
from fmf.reconstruction.losses.anchors import validate_yaw_loss

BASE = CONFIGS / 'anchors.yaml'
MAMBA_FIELDS = ('mamba_state','mamba_headdim','mamba_expand','mamba_conv','mamba_chunk','mamba_backend')


def validate(c):
    c = _merge(yaml.safe_load(BASE.read_text()), c)
    original = deepcopy(c)
    yaw_loss = validate_yaw_loss(original.pop('yaw_loss'))
    strength = original['model'].pop('event_yaw_strength')
    if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('model.event_yaw_strength must be in [0,1]')
    mamba = {k:original['model'].pop(k) for k in MAMBA_FIELDS}
    edge = {k:original['loss'].pop(k) for k in ('edge_xy','edge_yaw')}
    reserve=original['trainer'].pop('eval_reserve_hours')
    steps=original['trainer']['max_steps']
    if steps is None:
        if original['trainer']['epochs'] <= 0:
            raise ValueError('max_steps is required when epochs is zero')
        original['trainer']['max_steps']=1  # Borrowed validator requires a positive value.
    original['model']['heads']=8  # Borrowed schema only; no transformer is constructed.
    original = validate_core(original)
    original['model'].pop('heads')
    original['trainer']['max_steps']=steps
    if type(reserve) not in (int,float) or not math.isfinite(reserve) or reserve<0:
        raise ValueError('trainer.eval_reserve_hours must be finite and nonnegative')
    original['trainer']['eval_reserve_hours']=reserve
    if original['run']['init'] is not None or original['trainer']['freeze_base']:
        raise ValueError('The model trains from scratch with an unfrozen model')
    if original['trainer']['devices'] != 1 or original['model']['mode'] != 'app_res':
        raise ValueError('Training requires one GPU and app_res inputs')
    for key, value in mamba.items():
        if key == 'mamba_backend':
            if value not in ('torch','triton'):
                raise ValueError('mamba_backend must be torch or triton')
        elif type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if original['model']['d']*mamba['mamba_expand'] % mamba['mamba_headdim']:
        raise ValueError('Mamba inner width must be divisible by head dimension')
    if mamba['mamba_chunk'] & (mamba['mamba_chunk']-1):
        raise ValueError('Mamba chunk size must be a power of two')
    for key, value in edge.items():
        if type(value) not in (float,int) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    original['model'].update(mamba)
    original['model']['event_yaw_strength'] = strength
    original['loss'].update(edge)
    original['yaw_loss'] = yaw_loss
    return original

