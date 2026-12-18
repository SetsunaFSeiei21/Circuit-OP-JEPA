"""Check ACCFormer routing against the actual native attention inputs and gradients."""
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from final_exam.models.lasd_moe_pin import _fuse_pe_memories_pin
from final_exam.models.models_pin import build_model_pin
from final_exam.tests.test_multi_norm_models_pin import inputs


@pytest.mark.parametrize('name', ACCFORMER_LASD_PIN)
def test_native_initialization_all_layer_fusion_and_gradients(name, inputs):
    base, version = ACCFORMER_LASD_PIN[name]
    cfg = {**inputs['config'], 'cross_layers': 1}
    torch.manual_seed(17)
    original = build_model_pin(base, cfg, inputs['prep'])
    torch.manual_seed(17)
    model = build_model_pin(name, cfg, inputs['prep'],
                            lasd_moe_config=dict(aggregation_distance=2, hyper_connection_streams=3))
    assert type(model.decoder) is type(original.decoder)
    state = model.state_dict()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0, msg=key)

    encoder = model.encoder
    valid = inputs['batch']['device_mask']
    batch, pins = valid.shape
    heads, depth = cfg['heads'], cfg['encoder_layers']
    assert len(encoder.layer_fusion.graph_blocks) == depth
    assert hasattr(encoder, 'attention_hc') == hasattr(encoder, 'ffn_hc') == (version == 3)
    assert (encoder.decoder_input_norm is not None) == (version == 3)
    last = []
    if version != 3:
        encoder.layers[-1].register_forward_hook(lambda m, args, out: last.append(out))
    with patch('final_exam.models.accformer_lasd_pin._fuse_pe_memories_pin',
               wraps=_fuse_pe_memories_pin) as fuse:
        memory, padding, info = model.memory(inputs['batch'], return_scores=True)
    states, logits, masked = fuse.call_args.args
    assert len(states) == depth and all(not x.requires_grad for x in states)
    assert not info['score_features'].requires_grad and not info['power_scores'].requires_grad
    assert info['score_features'].shape == (batch, pins, 2, 10 * depth * heads)
    assert info['power_scores'].shape == (batch, pins, 2, depth, heads, 2)
    assert torch.equal(masked, ~valid) and torch.equal(padding[:, 1:], ~valid)
    weights = info['layer_weights']
    assert weights.requires_grad and weights.shape == (batch, pins, heads, depth)
    torch.testing.assert_close(weights[valid], logits[valid].softmax(-1))
    assert not weights[~valid].any()
    x = torch.stack(states, 2).unflatten(-1, (heads, -1))
    fused = torch.einsum('bnhl,bnlhd->bnhd', weights, x).flatten(-2)
    expected = fused if version == 4 else states[-1] + fused
    if version == 3:
        expected = encoder.decoder_input_norm(expected).masked_fill(~valid[..., None], 0.)
    torch.testing.assert_close(memory[:, 1:], expected)
    if version != 3:
        # v4 passes no forward residual, but the terminal path has Jacobian I
        # on real pins, even when the router favors much shallower layers.
        probe = torch.randn_like(last[0])
        gradient, = torch.autograd.grad(memory[:, 1:], last[0], probe, retain_graph=True)
        torch.testing.assert_close(gradient, probe * valid[..., None], rtol=0, atol=0)
    model.decoder(memory, padding).square().mean().backward()
    trainable = [encoder.layer_fusion.head_projection[-1].weight, model.decoder.output.weight,
                 *(layer.attention.in_proj_weight for layer in encoder.layers),
                 *(projection[0].weight for projection in encoder.layer_fusion.order_projections)]
    if version == 3:
        trainable.extend(hc.static_beta for hc in [*encoder.attention_hc, *encoder.ffn_hc])
        trainable.append(encoder.decoder_input_norm.weight)
    for parameter in trainable:
        assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.abs().sum() > 0


@pytest.mark.parametrize('name', ACCFORMER_LASD_PIN)
def test_pre_dropout_power_scores_match_native_mask_and_qk(name, inputs):
    torch.manual_seed(29)
    cfg = {**inputs['config'], 'dropout': .35}
    model = build_model_pin(name, cfg, inputs['prep'],
                            lasd_moe_config=dict(aggregation_distance=3, score_chunk_size=7)).train()
    valid = inputs['batch']['device_mask']
    observed = []

    @torch.no_grad()
    def reference(mha, args, kwargs):
        b, n, d = args[0].shape
        h = mha.num_heads
        q, k, _ = F.linear(args[0], mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)
        q, k = (z.view(b, n, h, d // h).transpose(1, 2) for z in (q, k))
        scores = (q @ k.transpose(-1, -2)) / (d // h) ** .5
        a = (scores + kwargs['attn_mask'].reshape_as(scores)).softmax(-1)
        a = a.masked_fill(~valid[:, None, :, None], 0.)
        orders = []
        for k in (1, 2, 3):
            power = torch.linalg.matrix_power(a, k)
            power.diagonal(dim1=-2, dim2=-1).zero_()
            orders.append(torch.stack((power.sum(-1), power.sum(-2)), -1).transpose(1, 2))
        observed.append(torch.stack(orders, 2))

    for layer in model.encoder.layers:
        layer.attention.register_forward_pre_hook(reference, with_kwargs=True)
    prediction, info = model(inputs['batch'], return_scores=True)
    assert prediction.isfinite().all() and len(observed) == cfg['encoder_layers']
    torch.testing.assert_close(info['power_scores'], torch.stack(observed, 3), atol=2e-6, rtol=1e-5)
