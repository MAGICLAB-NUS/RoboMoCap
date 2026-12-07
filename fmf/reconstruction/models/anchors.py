"""Independent-anchor FMF with bidirectional Mamba-2 and learned relative SE(2) measurements."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from fmf.reconstruction.models.contact import ContactModel, TOK_DIM, mlp
from fmf.reconstruction.models.mamba2 import BidirectionalMamba2Block, valid_span_groups


def scale_event_output(initial, output, mask, strength):
    """Scale only the realized circular event-yaw correction, before visual queries."""
    if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Event strength must be in [0,1]')
    if strength == 1:
        return output
    if strength == 0:
        return torch.where(mask[..., None], initial, output)
    a = torch.atan2(initial[..., 3].float(), initial[..., 2].float())
    b = torch.atan2(output[..., 3].float(), output[..., 2].float())
    delta = torch.atan2(torch.sin(b-a), torch.cos(b-a))
    yaw = a+strength*delta
    scaled = torch.cat([output[..., :2], torch.stack([yaw.cos(), yaw.sin()], -1).to(output.dtype)], -1)
    return torch.where(mask[..., None], scaled, output)


class RelativeStepHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(2*TOK_DIM + 5, 256, 128, 4)

    def forward(self, z0, z1, position0, position1, yaw0, yaw1, time0, time1):
        offset = position1[..., :2].float() - position0[..., :2].float()
        c, s = yaw0.float().cos(), yaw0.float().sin()
        local = torch.stack([c*offset[..., 0]+s*offset[..., 1], -s*offset[..., 0]+c*offset[..., 1]], -1)
        dyaw = yaw1.float() - yaw0.float()
        meta = torch.cat([local, dyaw.sin()[..., None], dyaw.cos()[..., None], (time1-time0)[..., None]], -1)
        out = self.net(torch.cat([z0.float(), z1.float(), meta], -1))
        return torch.cat([out[..., :2]*.05, out[..., 2:4]], -1)


class AnchorModel(ContactModel):
    def __init__(self, mamba_state=64, mamba_headdim=64, mamba_expand=2,
                 mamba_conv=4, mamba_chunk=32, mamba_backend='triton', event_yaw_strength=0.5, **kwargs):
        if type(event_yaw_strength) not in (int, float) or not math.isfinite(event_yaw_strength) or not 0 <= event_yaw_strength <= 1:
            raise ValueError('event_yaw_strength must be in [0,1]')
        if 'heads' in kwargs:
            raise ValueError('heads is a transformer-only setting; use mamba_headdim')
        layers=kwargs.pop('layers',4)
        super().__init__(layers=0,**kwargs)  # Do not build discarded transformer blocks.
        d=kwargs.get('d',256)
        self.blocks = nn.ModuleList([BidirectionalMamba2Block(d, kwargs.get('ff', 1024), kwargs.get('dropout', .1),
            d_state=mamba_state, headdim=mamba_headdim, expand=mamba_expand, d_conv=mamba_conv,
            chunk_size=mamba_chunk, backend=mamba_backend) for _ in range(layers)])
        self.relative_head = RelativeStepHead()
        self.event_strength = float(event_yaw_strength)
        if self.event_decoder is not None:
            # No new checkpoint parameters. Runs before visual conditioning and
            # before diagnostic observers registered around each forward pass.
            self.event_decoder.register_forward_hook(self._scale_event_yaw)

    def _scale_event_yaw(self, module, args, output):
        return scale_event_output(args[1], output, args[2]['iv_mask'], self.event_strength)

    def encode(self, imu, geom, flags, app=None, pad50=None):
        # Unlike the original transformer's empty-row workaround, an SSM must
        # retain all padding flags to prevent state contamination.
        e100 = self.imu(imu)
        e50 = F.avg_pool1d(e100.transpose(1, 2), 2).transpose(1, 2)
        if app is None:
            app = e50.new_zeros(*e50.shape[:2], 256)
        x = self.fuse(torch.cat([app.to(e50.dtype), e50, self.geom(geom), flags], -1))
        spans=valid_span_groups(pad50)
        for block in self.blocks:
            x = block(x,pad50,spans=spans)
        h = self.norm(x)
        if pad50 is not None:
            h = h.masked_fill(pad50[..., None], 0)
        return h, e100

    def interval_embed(self, *args, **kwargs):
        z, weak = super().interval_embed(*args, **kwargs)
        self._interval_z = z  # Used by forward immediately after anchor prediction.
        return z, weak

    def forward(self, batch, feats=None):
        out = super().forward(batch, feats)
        if 'iv_side' not in batch:
            return out
        z = self._interval_z
        previous = batch['iv_prev'].clamp(min=0, max=z.shape[1]-1)
        bi = torch.arange(len(z), device=z.device)[:, None]
        times = (batch['iv_a'].float()+batch['iv_b'].float())/200.
        # Reference topology selects supervised pairs in training. No target
        # footprint values or yaw enter the head; inference builds predicted edges.
        out['edge'] = self.relative_head(z[bi, previous], z,
            batch['iv_axy'][bi, previous], batch['iv_axy'],
            batch['iv_ayaw'][bi, previous], batch['iv_ayaw'], times[bi, previous], times)
        return out


def build_model(mode, config):
    if mode != 'app_res':
        raise ValueError('This separate method requires app_res inputs')
    return AnchorModel(appearance=True, residual=True, **{k:v for k,v in config.items() if k != 'mode'})


def optimizer_groups(model, weight_decay):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if getattr(p, '_no_weight_decay', False) else decay).append(p)
    return [dict(params=decay, weight_decay=weight_decay), dict(params=no_decay, weight_decay=0.)]
