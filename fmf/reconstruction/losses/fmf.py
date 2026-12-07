"""Masked dense foot motion and stable-plant consistency, added to angular FMF loss."""
import torch
from torch.nn import functional as F

from fmf.reconstruction.losses.anchors import total_loss as footprint_loss


def to_world(points, position, yaw):
    c, s = yaw.cos()[..., None, None], yaw.sin()[..., None, None]
    rotated = torch.stack([c * points[..., 0] - s * points[..., 1],
                           s * points[..., 0] + c * points[..., 1], points[..., 2]], -1)
    return rotated + position[..., None, None, :]


def auxiliary_losses(out, batch, scale_m):
    prediction = out['markers'].float()
    valid = batch['marker_valid'] & ~batch['pad50'][..., None, None]
    valid &= torch.isfinite(batch['marker_target']).all(-1)
    target = batch['marker_target'].float()
    # Index BEFORE subtracting: masked NaNs must not enter forward or backward.
    markers = F.smooth_l1_loss(prediction[valid] / scale_m, target[valid] / scale_m,
                              reduction='sum') / valid.sum().clamp_min(1)
    world = to_world(prediction, batch['head_pos50'].float(), batch['head_yaw50'].float())
    same = (batch['plant_id'][:, 1:] == batch['plant_id'][:, :-1]) & (batch['plant_id'][:, 1:] >= 0)
    pairs = valid[:, 1:] & valid[:, :-1] & same[..., None]
    delta = (world[:, 1:] - world[:, :-1])[pairs]
    plant = F.smooth_l1_loss(delta / scale_m, torch.zeros_like(delta), reduction='sum') / pairs.sum().clamp_min(1)
    return markers, plant


def total_loss(out, batch, weights, *, yaw_loss, auxiliary, step=0):
    loss, parts = footprint_loss(out, batch, weights, yaw_loss=yaw_loss)
    markers, plant = auxiliary_losses(out, batch, auxiliary['scale_m'])
    warmup = auxiliary['warmup_steps']
    strength = min(1., (step + 1) / max(warmup, 1))
    loss = loss + strength * (auxiliary['markers'] * markers + auxiliary['plant'] * plant)
    parts.update(markers=markers.detach(), plant=plant.detach(), auxiliary_strength=loss.new_tensor(strength))
    return loss, parts
