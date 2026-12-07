"""Anchor/contact/edge losses with an opt-in circular angular yaw objective."""
import math
import torch
from torch.nn import functional as F
from fmf.reconstruction.losses.contact import total_loss as anchor_loss, step_consistency_loss, XY_SCALE, _mean


def validate_yaw_loss(settings=None):
    settings = dict(kind='cosine', scale_deg=10.0) if settings is None else dict(settings)
    if set(settings) != {'kind', 'scale_deg'}:
        raise ValueError('yaw_loss requires exactly kind and scale_deg')
    if settings['kind'] not in ('cosine', 'angular_smooth_l1'):
        raise ValueError('yaw_loss.kind must be cosine or angular_smooth_l1')
    scale = settings['scale_deg']
    if type(scale) not in (float, int) or not math.isfinite(scale) or not 0 < scale <= 180:
        raise ValueError('yaw_loss.scale_deg must be finite and in (0,180]')
    return settings


def unit_yaw(vector):
    """Normalize (cos,sin), using a finite zero-angle fallback for a zero vector."""
    vector = vector.float()
    valid = vector.square().sum(-1, keepdim=True) > 1.e-12
    fallback = torch.zeros_like(vector)
    fallback[..., 0] = 1.
    return F.normalize(torch.where(valid, vector, fallback), dim=-1)


def angular_yaw_loss(vector, target, scale_deg=10., ddp=False):
    """Mean SmoothL1(wrapped angular residual / scale), over selected targets only."""
    v = unit_yaw(vector)
    target = target.float()
    c, s = target.cos(), target.sin()
    # Complex product v * conjugate(reference) directly gives sin/cos(error).
    sine = v[..., 1]*c-v[..., 0]*s
    cosine = v[..., 0]*c+v[..., 1]*s
    error = torch.atan2(sine, cosine) / math.radians(scale_deg)
    return _mean(F.smooth_l1_loss(error, torch.zeros_like(error), reduction='sum'), error.numel(), ddp)


def pair_indices(batch, count):
    previous = batch['iv_prev']
    target, origin, angle = batch['iv_tgt'], batch['iv_axy'], batch['iv_ayaw']
    mask = (batch['iv_mask'] & batch['iv_tmask'] & torch.isfinite(target).all(-1)
            & torch.isfinite(origin[..., :2]).all(-1) & torch.isfinite(angle))
    indices = previous.clamp(min=0, max=count-1)
    valid = mask & (previous >= 0) & (previous < count) & mask.gather(1, indices)
    bi, i = valid.nonzero(as_tuple=True)
    return bi, previous[bi, i], i


def angular_anchor_loss(out, batch, weights, scale_deg, ddp):
    # Reuse original dense losses and displacement supervision. Only yaw changes.
    loss, parts = anchor_loss({'dense': out['dense']}, batch, weights, ddp)
    if 'fp' not in out:
        return loss, parts
    mask = batch['iv_mask'] & batch['iv_tmask'] & torch.isfinite(batch['iv_tgt']).all(-1)
    target = batch['iv_tgt'][mask].float()
    pose_parts = {}
    for name, xy_key, yaw_key in [('fp', 'xy', 'yaw'), ('fp_motion', 'xy_motion', 'yaw_motion')]:
        if name == 'fp_motion' and not out.get('residual'):
            continue
        prediction = out[name][mask].float()
        pose_parts[xy_key] = _mean(F.smooth_l1_loss(prediction[:, :2]/XY_SCALE,
            target[:, :2]/XY_SCALE, reduction='sum'), len(target), ddp)
        pose_parts[yaw_key] = angular_yaw_loss(prediction[:, 2:4], target[:, 2], scale_deg, ddp)
    if weights.get('step_xy', 0) or weights.get('step_yaw', 0):
        pose_parts['step_xy'], _ = step_consistency_loss(out['fp'], batch, ddp)
        bi, j, i = pair_indices(batch, out['fp'].shape[1])
        v0, v1 = unit_yaw(out['fp'][bi, j, 2:4]), unit_yaw(out['fp'][bi, i, 2:4])
        dot = (v0*v1).sum(-1)
        cross = v0[:, 0]*v1[:, 1]-v0[:, 1]*v1[:, 0]
        frame_delta = batch['iv_ayaw'][bi, i].float()-batch['iv_ayaw'][bi, j].float()
        c, s = frame_delta.cos(), frame_delta.sin()
        relative = torch.stack([c*dot-s*cross, s*dot+c*cross], -1)
        ref_delta = (batch['iv_tgt'][bi, i, 2].float()-batch['iv_tgt'][bi, j, 2].float()+frame_delta)
        pose_parts['step_yaw'] = angular_yaw_loss(relative, ref_delta, scale_deg, ddp)
    loss = loss + sum(weights[k]*v for k, v in pose_parts.items())
    parts.update({k:v.detach() for k,v in pose_parts.items()})
    return loss, parts


def total_loss(out, batch, weights, ddp=False, yaw_loss=None):
    settings = validate_yaw_loss(yaw_loss)
    base_weights = {k:v for k,v in weights.items() if k not in ('edge_xy', 'edge_yaw')}
    if settings['kind'] == 'cosine':
        loss, parts = anchor_loss(out, batch, base_weights, ddp)
    else:
        loss, parts = angular_anchor_loss(out, batch, base_weights, settings['scale_deg'], ddp)
    target, origin, angle = batch['iv_tgt'].float(), batch['iv_axy'].float()[..., :2], batch['iv_ayaw'].float()
    bi, j, i = pair_indices(batch, batch['iv_mask'].shape[1])
    def world(ids):
        c, s = angle[bi, ids].cos(), angle[bi, ids].sin()
        xy = target[bi, ids, :2]
        pos = torch.stack([c*xy[:, 0]-s*xy[:, 1], s*xy[:, 0]+c*xy[:, 1]], -1) + origin[bi, ids]
        return pos, angle[bi, ids] + target[bi, ids, 2]
    p0, a0 = world(j)
    p1, a1 = world(i)
    diff = p1-p0
    delta = torch.stack([a0.cos()*diff[:, 0]+a0.sin()*diff[:, 1],
                        -a0.sin()*diff[:, 0]+a0.cos()*diff[:, 1]], -1)
    prediction = out['edge'][bi, i].float()
    xy = _mean(F.smooth_l1_loss(prediction[:, :2]/XY_SCALE, delta/XY_SCALE, reduction='none').sum(), len(bi), ddp)
    yaw = a1-a0
    v = F.normalize(prediction[:, 2:4], dim=-1)
    if settings['kind'] == 'cosine':
        edge_yaw = _mean((1-v[:, 0]*yaw.cos()-v[:, 1]*yaw.sin()).sum(), len(bi), ddp)
    else:
        edge_yaw = angular_yaw_loss(prediction[:, 2:4], yaw, settings['scale_deg'], ddp)
    parts.update(edge_xy=xy.detach(), edge_yaw=edge_yaw.detach())
    return loss + weights['edge_xy']*xy + weights['edge_yaw']*edge_yaw, parts
