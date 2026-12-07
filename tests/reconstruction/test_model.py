from copy import deepcopy

import pytest
import torch

from fmf.reconstruction.config.fmf import BASE, load_config
from fmf.reconstruction.losses.fmf import auxiliary_losses, to_world, total_loss
from fmf.reconstruction.models.fmf import build_model, optimizer_groups
from fmf.reconstruction.smoke import synthetic_batch


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def settings():
    c = load_config(BASE)
    c['model'].update(d=32, layers=1, ff=64, dropout=0., mamba_state=4,
                      mamba_headdim=16, mamba_backend='torch')
    c['memory'].update(layers=1, visual_chunk=4)
    return c


def model():
    c = settings()
    return build_model('app_res', c['model'], c['memory']).eval(), c


def test_full_forward_backward_optimizer_and_strict_reload():
    torch.manual_seed(4)
    m, c = model()
    b, features = synthetic_batch()
    out = m(b, features)
    loss, parts = total_loss(out, b, c['loss'], yaw_loss=c['yaw_loss'], auxiliary=c['auxiliary'], step=500)
    loss.backward()
    assert torch.isfinite(loss) and parts['markers'] > 0
    for p in (m.marker_head[-1].weight, m.visual_attention.in_proj_weight,
              m.memory_blocks[0].forward_ssm.in_proj.weight, m.readout[-1].weight,
              m.blocks[0].backward_ssm.in_proj.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    opt = torch.optim.AdamW(optimizer_groups(m, .01), lr=1e-4)
    opt.step()
    clone, _ = model()
    clone.load_state_dict(m.state_dict(), strict=True)
    torch.testing.assert_close(m(b, features)['fp'], clone(b, features)['fp'])
    groups = optimizer_groups(m, .01)
    excluded = {id(p) for p in groups[1]['params']}
    assert id(m.memory_blocks[0].forward_ssm.A_log) in excluded


def test_reference_markers_and_footprints_never_condition_predictions():
    m, _ = model()
    b, features = synthetic_batch()
    expected = m(b, features)
    changed = deepcopy(b)
    changed['marker_target'].fill_(1000)
    changed['marker_valid'].zero_()
    changed['plant_id'].fill_(-1)
    changed['iv_tgt'].fill_(-1000)
    changed['iv_tmask'].zero_()
    changed['support'].fill_(1)
    changed['stable'].fill_(1)
    actual = m(changed, features)
    for k in ('dense', 'markers', 'fp', 'edge'):
        torch.testing.assert_close(actual[k], expected[k], atol=0, rtol=0)


def test_visual_memory_uses_observations_before_and_after_contact():
    torch.manual_seed(9)
    m, _ = model()
    b, _ = synthetic_batch()
    # Isolate memory from the shared BiMamba's own temporal mixing.
    h = torch.zeros(1, 40, 32)
    tokens = torch.randn(1, 12, 2, 4, 128, requires_grad=True)
    memory = m.make_memory(h, b, tokens)
    initial = torch.zeros(1, 4, 128)
    retrieved = m.read_memory(initial, memory, b)
    retrieved[0, 0].square().sum().backward()
    # First contact occupies 100-Hz samples [20,40); these lie outside support.
    assert tokens.grad[:, 0].abs().sum() > 0
    assert tokens.grad[:, -1].abs().sum() > 0


def test_tracking_gaps_reset_encoder_convolutions_and_memory():
    torch.manual_seed(2)
    m, _ = model()
    b, _ = synthetic_batch()
    b['pad50'][:, 15:20] = True
    h0, _ = m.encode(b['imu'], b['geom'], b['flags'], pad50=b['pad50'])
    changed = b['imu'].clone()
    changed[:, :60] += 100
    h1, _ = m.encode(changed, b['geom'], b['flags'], pad50=b['pad50'])
    torch.testing.assert_close(h0[:, 20:], h1[:, 20:])
    tok = torch.randn(1, 12, 2, 4, 128)
    mem0 = m.make_memory(h0, b, tok)
    tok[:, :4] += 50
    mem1 = m.make_memory(h0, b, tok)
    torch.testing.assert_close(mem0[:, 20:], mem1[:, 20:])
    assert not mem0[:, 15:20].any()


def test_contact_query_cannot_retrieve_across_tracking_gap():
    torch.manual_seed(3)
    m, _ = model()
    b, _ = synthetic_batch()
    b['pad50'][:, 15:20] = True
    # Second contact midpoint is in the second tracked span.
    memory = torch.randn(1, 40, 2, 128)
    z = torch.randn(1, 4, 128)
    expected = m.read_memory(z, memory, b)
    memory[:, :15] += 100
    actual = m.read_memory(z, memory, b)
    torch.testing.assert_close(actual[:, 1], expected[:, 1])


def test_no_images_ignores_patch_values_and_keeps_motion_path():
    m, _ = model()
    b, features = synthetic_batch()
    b['img_valid'].zero_()
    first = m(b, features)
    second = m(b, features + 100)
    torch.testing.assert_close(first['fp'], second['fp'])
    torch.testing.assert_close(first['markers'], second['markers'])
    assert torch.isfinite(first['fp']).all() and not first['gate'].any()


@pytest.mark.parametrize('empty', ['contacts', 'targets', 'all_padding'])
def test_empty_supervision_remains_finite_and_differentiable(empty):
    m, c = model()
    b, features = synthetic_batch()
    if empty in ('contacts', 'all_padding'):
        b['iv_mask'].zero_()
        b['iv_tmask'].zero_()
    if empty in ('targets', 'all_padding'):
        b['marker_valid'].zero_()
        b['marker_target'].fill_(float('nan'))
        b['plant_id'].fill_(-1)
    if empty == 'all_padding':
        b['pad50'].fill_(True)
        b['lmask'].zero_()
    out = m(b, features)
    loss, _ = total_loss(out, b, c['loss'], yaw_loss=c['yaw_loss'], auxiliary=c['auxiliary'])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_stable_plant_in_world_despite_head_motion_and_rotation():
    b, _ = synthetic_batch()
    n = b['head_yaw50'].shape[1]
    yaw = torch.linspace(-1, 1, n)[None]
    position = torch.stack([torch.linspace(0, .3, n), torch.linspace(0, -.2, n), torch.ones(n)], -1)[None]
    world = torch.randn(1, 1, 2, 4, 3).expand(-1, n, -1, -1, -1).clone()
    delta = world - position[..., None, None, :]
    c, s = yaw.cos()[..., None, None], yaw.sin()[..., None, None]
    local = torch.stack([c * delta[..., 0] + s * delta[..., 1],
                         -s * delta[..., 0] + c * delta[..., 1], delta[..., 2]], -1).requires_grad_()
    b.update(head_pos50=position, head_yaw50=yaw, marker_target=local.detach())
    torch.testing.assert_close(to_world(local, position, yaw), world)
    marker_loss, plant = auxiliary_losses({'markers': local}, b, .05)
    assert marker_loss == 0 and plant < 1e-9
    (marker_loss + plant).backward()
    assert torch.isfinite(local.grad).all()


def test_plant_loss_does_not_bridge_different_contacts():
    b, _ = synthetic_batch()
    pred = torch.zeros_like(b['marker_target'])
    pred[:, 20:] = 10
    b['plant_id'][:, 20:] = 1
    _, plant = auxiliary_losses({'markers': pred}, b, .05)
    assert plant == 0


def test_bfloat16_forward_backward_is_finite_on_portable_backend():
    m, c = model()
    b, features = synthetic_batch()
    with torch.autocast('cpu', torch.bfloat16):
        out = m(b, features)
    loss, _ = total_loss(out, b, c['loss'], yaw_loss=c['yaw_loss'], auxiliary=c['auxiliary'])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
