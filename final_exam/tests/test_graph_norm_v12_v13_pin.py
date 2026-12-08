"""No-HC LayerNorm ablations preserve v7 computations and staged training."""
import copy
from unittest.mock import patch

import pytest
import torch
from torch import nn

from device_jepa.training import state_digest
from final_exam.models.hyper_connection_pin import HyperConnectionPEBlockPin
from final_exam.models.lasd_moe_pin import LASDMoEModelPin
from final_exam.models.lasd_op_predictor_pin import LASDDeviceOPPredictorPin
from final_exam.models.op_gate_pin import DeviceOPPredictorPin
from final_exam.models.op_transfer_pin import describe_model_pin, rebuild_model_pin, op_objective_pin
from final_exam.op_test.models import DeviceOPTestModel
from final_exam.tests.test_width_decoder_models_pin import inputs


V7 = 'lasd_graph_layer_headwise_detach_pin_v7'
V12 = 'lasd_graph_layer_headwise_detach_pin_v_12'
V13 = 'lasd_graph_layer_headwise_detach_pin_v_13'
OP12 = 'op_device_lasd_v_12'


def assert_only_norm_added(reference, variant):
    old, new = reference.state_dict(), variant.state_dict()
    assert set(new) - set(old) == {'decoder_input_norm.weight', 'decoder_input_norm.bias'}
    assert set(old) <= set(new)
    for name, value in old.items():
        torch.testing.assert_close(new[name], value, atol=0, rtol=0)
    assert isinstance(variant.decoder_input_norm, nn.LayerNorm)
    assert not any(isinstance(m, HyperConnectionPEBlockPin) for m in variant.modules())


@pytest.mark.parametrize('layers', [1, 2, 3])
@pytest.mark.parametrize('distance', [1, 2])
def test_v12_is_exact_v7_plus_post_residual_norm(inputs, layers, distance):
    cfg, prep, support, batch = inputs
    cfg = {**cfg, 'cross_layers': layers, 'encoder_layers': layers + 2}
    options = dict(hidden_dim=9, aggregation_distance=distance, score_chunk_size=3)
    predictor = DeviceOPPredictorPin(cfg, prep, support)
    torch.manual_seed(29)
    reference = LASDMoEModelPin(V7, cfg, prep, copy.deepcopy(predictor), options).eval()
    torch.manual_seed(29)
    variant = LASDMoEModelPin(V12, cfg, prep, copy.deepcopy(predictor), options).eval()
    assert_only_norm_added(reference, variant)
    raw, padding, old = reference.memory(batch, return_scores=True)
    actual, new_padding, new = variant.memory(batch, return_scores=True)
    expected = variant.decoder_input_norm(raw).masked_fill(padding.unsqueeze(-1), 0.)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(padding, new_padding)
    for key in ('power_scores', 'score_features', 'layer_weights'):
        torch.testing.assert_close(new[key], old[key], atol=0, rtol=0)
    assert torch.isfinite(actual).all()
    # A learned affine bias must still leave padded memory at exactly zero.
    variant.decoder_input_norm.bias.data.fill_(.37)
    actual, padding = variant.memory(batch)
    assert torch.count_nonzero(actual[padding]) == 0


@pytest.mark.parametrize('distance', [1, 2])
def test_op_variant_is_exact_device_v7_plus_norm_before_shared_head(inputs, distance):
    cfg, prep, support, batch = inputs
    options = dict(hidden_dim=9, aggregation_distance=distance, score_chunk_size=3)
    torch.manual_seed(43)
    reference = DeviceOPTestModel('op_device_lasd_v7', cfg, prep['device_preprocessing'], support, options).eval()
    torch.manual_seed(43)
    variant = DeviceOPTestModel(OP12, cfg, prep['device_preprocessing'], support, options).eval()
    assert_only_norm_added(reference, variant)
    from final_exam.op_gate_data_pin import device_input_pin
    device_batch = device_input_pin(batch)
    raw, padding = reference.memory(device_batch)
    normalized = variant.decoder_input_norm(raw).masked_fill(padding.unsqueeze(-1), 0.)
    predicted, supported = variant(device_batch)
    expected = variant.head(normalized[:, 1:]).masked_fill(~supported, 0.)
    torch.testing.assert_close(predicted, expected, atol=0, rtol=0)


@pytest.mark.parametrize('mode', [V12, V13])
def test_trainable_norm_live_backbone_detached_fusion_frozen_op_and_replay(inputs, mode):
    cfg, prep, support, batch = inputs
    options = dict(hidden_dim=9, aggregation_distance=2, score_chunk_size=3)
    if mode == V13:
        op_cfg = {**cfg, 'dim': 12, 'heads': 3}
        predictor = LASDDeviceOPPredictorPin(OP12, op_cfg, prep, support, options)
        loss, *_ = op_objective_pin(predictor, batch)
        loss.backward()
        assert predictor.core.decoder_input_norm.weight.grad.abs().sum() > 0
        assert predictor.encoder.fusion_blocks[0].self_attn.in_proj_weight.grad.abs().sum() > 0
        predictor.zero_grad(set_to_none=True)
    else:
        predictor = DeviceOPPredictorPin(cfg, prep, support)
    before = state_digest(predictor)
    model = LASDMoEModelPin(mode, cfg, prep, predictor, options).train()
    assert not any(isinstance(m, HyperConnectionPEBlockPin) for m in model.modules())
    taps = []
    original = model.encoder.forward_fusion_memories
    def retain(*args, **kwargs):
        result = original(*args, **kwargs)
        for memory in result[0]:
            memory.retain_grad()
            taps.append(memory)
        return result
    with patch.object(model.encoder, 'forward_fusion_memories', side_effect=retain):
        output, diagnostics = model(batch, return_scores=True)
    assert output.shape == batch['performance'].shape
    assert not diagnostics['score_features'].requires_grad
    output.square().sum().backward()
    assert all(memory.grad is None for memory in taps[:-1])
    assert taps[-1].grad.abs().sum() > 0
    for block in model.encoder.fusion_blocks:
        assert block.self_attn.in_proj_weight.grad.abs().sum() > 0
    assert model.decoder_input_norm.weight.grad.abs().sum() > 0
    assert model.layer_fusion.head_projection[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in predictor.parameters())
    assert not predictor.training and state_digest(predictor) == before
    recipe = describe_model_pin(model)
    restored = rebuild_model_pin(recipe, cfg, prep).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    torch.testing.assert_close(model(batch), restored(batch), atol=0, rtol=0)
    poisoned = copy.deepcopy(batch)
    for key in ('op', 'owner_op', 'performance'):
        poisoned[key].fill_(float('nan'))
    torch.testing.assert_close(model(poisoned), model(batch), atol=0, rtol=0)
