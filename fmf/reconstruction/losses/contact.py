import torch
import torch.nn.functional as F
import torch.distributed as dist

W = dict(support=1.0, stable=0.25, boundary=0.5, xy=1.0, yaw=0.2, xy_motion=0.5, yaw_motion=0.1,
         step_xy=0.1, step_yaw=0.02)
XY_SCALE = 0.05


def _mean(numerator, count, ddp=False):
    """Scale local sums so DDP's averaged gradients equal a global masked mean."""
    count = torch.as_tensor(count, device=numerator.device, dtype=torch.float32).detach().clone()
    world = 1
    if ddp:
        dist.all_reduce(count)
        world = dist.get_world_size()
    return numerator * world / count.clamp(min=1)


def masked_bce(logit, target, mask, ddp=False):
    l = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return _mean((l * mask).sum(), mask.sum(), ddp)


def focal_soft(logit, target, mask, gamma=2.0, ddp=False):
    p = torch.sigmoid(logit)
    l = F.binary_cross_entropy_with_logits(logit, target, reduction="none") * (target - p).abs() ** gamma
    return _mean((l * mask).sum(), (target * mask).sum(), ddp)


def footprint_loss(fp, tgt, mask, ddp=False):
    m = mask.float()
    n = m.sum()
    xy = _mean((F.smooth_l1_loss(fp[..., :2] / XY_SCALE, tgt[..., :2] / XY_SCALE, reduction="none").sum(-1) * m).sum(), n, ddp)
    v = F.normalize(fp[..., 2:4], dim=-1)
    yaw = _mean(((1 - (v[..., 0] * torch.cos(tgt[..., 2]) + v[..., 1] * torch.sin(tgt[..., 2]))) * m).sum(), n, ddp)
    return xy, yaw


def step_consistency_loss(fp, b, ddp=False):
    """Supervised displacement/yaw in the predecessor foot frame; gradients reach both anchors.

    Each footprint has its own head-relative event frame, so compose into the common
    world first. Reference pairs are supplied by the training loader, never inference.
    """
    prev = b["iv_prev"]
    valid = b["iv_mask"] & b["iv_tmask"]
    target = b["iv_tgt"].float()
    origin, angle = b["iv_axy"].float()[..., :2], b["iv_ayaw"].float()
    valid = (valid & torch.isfinite(target).all(-1) & torch.isfinite(origin).all(-1)
             & torch.isfinite(angle))
    pi = prev.clamp(min=0, max=fp.shape[1] - 1)
    pairs = (prev >= 0) & (prev < fp.shape[1]) & valid & valid.gather(1, pi)
    bi, ni = pairs.nonzero(as_tuple=True)
    pj = pi[bi, ni]
    if len(bi) == 0:
        zero = fp.float().sum() * 0.0
        return _mean(zero, 0, ddp), _mean(zero, 0, ddp)

    def world(xy, yaw_vec, ids):
        c, s = angle[bi, ids].cos(), angle[bi, ids].sin()
        rotate = lambda v: torch.stack([c * v[:, 0] - s * v[:, 1],
                                         s * v[:, 0] + c * v[:, 1]], -1)
        return rotate(xy) + origin[bi, ids], rotate(yaw_vec)

    def relative(is_target):
        poses = []
        for ids in (pj, ni):
            if is_target:
                t = target[bi, ids]
                xy, yv = t[:, :2], torch.stack([t[:, 2].cos(), t[:, 2].sin()], -1)
            else:
                p = fp[bi, ids].float()
                xy, yv = p[:, :2], F.normalize(p[:, 2:4], dim=-1)
            poses.append(world(xy, yv, ids))
        (p0, y0), (p1, y1) = poses
        delta = p1 - p0
        xy = torch.stack([y0[:, 0] * delta[:, 0] + y0[:, 1] * delta[:, 1],
                          -y0[:, 1] * delta[:, 0] + y0[:, 0] * delta[:, 1]], -1)
        yaw = torch.stack([(y0 * y1).sum(-1),
                           y0[:, 0] * y1[:, 1] - y0[:, 1] * y1[:, 0]], -1)
        return xy, yaw

    pred_xy, pred_yaw = relative(False)
    ref_xy, ref_yaw = relative(True)
    xy = _mean(F.smooth_l1_loss(pred_xy / XY_SCALE, ref_xy / XY_SCALE, reduction="none").sum(), len(bi), ddp)
    yaw = _mean((1 - (pred_yaw * ref_yaw).sum(-1).clamp(-1, 1)).sum(), len(bi), ddp)
    return xy, yaw


def total_loss(out, b, w=W, ddp=False):
    d = out["dense"].float()
    m = b["lmask"].float()
    parts = dict(
        support=masked_bce(d[..., 0], b["support"], m, ddp),
        stable=masked_bce(d[..., 1], b["stable"], m, ddp),
        boundary=focal_soft(d[..., 2:4], b["boundary"], m[..., None].expand_as(b["boundary"]), ddp=ddp),
    )
    if "fp" in out:
        tm = b["iv_mask"] & b["iv_tmask"]  # flagged slide / pivot / no-stable intervals carry no anchor loss
        parts["xy"], parts["yaw"] = footprint_loss(out["fp"].float(), b["iv_tgt"], tm, ddp)
        if w.get("step_xy", 0) or w.get("step_yaw", 0):
            parts["step_xy"], parts["step_yaw"] = step_consistency_loss(out["fp"], b, ddp)
        if out.get("residual"):  # auxiliary loss on the motion estimate before visual correction
            parts["xy_motion"], parts["yaw_motion"] = footprint_loss(out["fp_motion"].float(), b["iv_tgt"], tm, ddp)
    loss = sum(w[k] * v for k, v in parts.items())
    return loss, {k: v.detach() for k, v in parts.items()}
