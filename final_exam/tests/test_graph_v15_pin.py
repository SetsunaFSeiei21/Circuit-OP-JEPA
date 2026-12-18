"""Check the v15 forward value and surrogate gradient independently."""
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import torch

from final_exam.lasd_moe_registry_pin import validate_lasd_moe_contract_pin
from final_exam.models.lasd_moe_pin import LASDMoEModelPin
from final_exam.models.lasd_op_predictor_pin import LASDDeviceOPPredictorPin
from final_exam.multi_circuit.config_pin import init_model_pin, read_pin
from final_exam.multi_circuit.launch_pin import build_plan_pin as joint_plan
from final_exam.single_circuit_search.launch_pin import build_plan_pin as single_plan
from final_exam.tests.test_width_decoder_models_pin import inputs

ROOT = Path(__file__).resolve().parents[1]
V10 = 'lasd_graph_layer_headwise_detach_pin_v10'
V15 = 'lasd_graph_layer_headwise_detach_pin_v15'


def _model(inputs, mode, depth):
    cfg, prep, support, _ = inputs
    cfg = {**cfg, 'cross_layers': depth, 'encoder_layers': depth + 2}
    opts = dict(hidden_dim=12, aggregation_distance=2, score_chunk_size=3)
    torch.manual_seed(17)
    predictor = LASDDeviceOPPredictorPin('op_device_lasd_v7', cfg, prep, support, opts)
    return LASDMoEModelPin(mode, cfg, prep, predictor, opts).train()


def _forward(model, batch):
    taps, decoder_inputs = [], []
    original = model.encoder.forward_fusion_memories

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        taps.extend(result[0])
        return result

    handle = model.decoder.register_forward_pre_hook(lambda _, args: decoder_inputs.append(args[0]))
    try:
        with patch.object(model.encoder, 'forward_fusion_memories', side_effect=capture):
            output, info = model(batch, return_scores=True)
    finally:
        handle.remove()
    return output, info, taps, decoder_inputs[0]


@pytest.mark.parametrize('depth', [1, 3])
def test_v15_keeps_v10_parameters_and_routes_but_only_decodes_weighted_memory(inputs, depth):
    batch = inputs[-1]
    base, model = _model(inputs, V10, depth), _model(inputs, V15, depth)
    torch.testing.assert_close(base.state_dict(), model.state_dict(), atol=0, rtol=0)
    _, ref, _, old_input = _forward(base, batch)
    _, info, taps, actual = _forward(model, batch)
    assert not model.predictor.training
    assert not info['score_features'].requires_grad
    assert model.decoder_input_norm is None and model.final_graph_encoder is None
    for key in ('power_scores', 'score_features', 'layer_logits', 'layer_weights'):
        torch.testing.assert_close(info[key], ref[key], atol=0, rtol=0)

    logits = info['layer_logits']
    weights = logits.softmax(-1).masked_fill(~info['valid'][:, :, None, None], 0.)
    torch.testing.assert_close(info['layer_weights'], weights)
    values = torch.stack(taps, dim=2).unflatten(-1, (weights.size(2), -1))
    weighted = torch.einsum('bnhl,bnlhd->bnhd', weights, values).flatten(-2)
    torch.testing.assert_close(actual, weighted)
    torch.testing.assert_close(old_input, weighted + taps[-1])


def test_v15_identity_last_gradient_detached_shallow_taps_and_trainable_router(inputs):
    model = _model(inputs, V15, 3)
    output, info, taps, actual = _forward(model, inputs[-1])
    logits = info['layer_logits']
    cotangent = torch.randn_like(actual)
    *tap_grads, router_grad = torch.autograd.grad(
        actual, (*taps, logits), cotangent, allow_unused=True, retain_graph=True)
    assert all(g is None for g in tap_grads[:-1])
    torch.testing.assert_close(tap_grads[-1], cotangent, atol=0, rtol=0)

    # The router still receives the ordinary weighted-sum softmax derivative.
    weights = info['layer_weights']
    values = torch.stack(taps, dim=2).unflatten(-1, (weights.size(2), -1))
    upstream = cotangent.unflatten(-1, (weights.size(2), -1))
    dw = torch.einsum('bnhd,bnlhd->bnhl', upstream, values)
    torch.testing.assert_close(router_grad, weights * (dw - (weights * dw).sum(-1, keepdim=True)))
    assert router_grad.abs().sum() > 0

    # The projected shallow taps are detached, but the sequential PE chain is live.
    output.square().sum().backward()
    assert all(b.self_attn.in_proj_weight.grad.abs().sum() > 0 for b in model.encoder.fusion_blocks)
    assert all(p[0].weight.grad.abs().sum() > 0 for p in model.layer_fusion.order_projections)
    assert all(p.grad is None and not p.requires_grad for p in model.predictor.parameters())


def test_v15_saved_contract_distinguishes_forward_and_backward_paths(inputs):
    spec = _model(inputs, V15, 3).architecture_contract
    assert spec['residual_connection'] == 'none'
    assert spec['decoder_merge_inputs'] == ['score_weighted_fusion']
    assert spec['last_pe_gradient'] == 'straight_through_identity'
    assert spec['op_predictor'] == 'op_device_lasd_v7'
    validate_lasd_moe_contract_pin(V15, spec)
    with pytest.raises(ValueError):
        validate_lasd_moe_contract_pin(V15, dict(spec, residual_connection='last_pe_memory_add'))
    del spec['last_pe_gradient']
    with pytest.raises(ValueError):
        validate_lasd_moe_contract_pin(V15, spec)


@pytest.mark.parametrize('task,build', [('single_circuit_search', single_plan), ('multi_circuit', joint_plan)])
def test_v15_search_defaults_and_op_grid(task, build, tmp_path):
    configs = ROOT / task / 'configs_pin'
    _, plans = build([V10, V15], ['A', 'B'], configs, configs / 'protocol_pin.json', None, None)
    plan = plans['A'] if build is single_plan else plans
    assert plan[V15]['config']['op_predictor'] == plan[V10]['config']['op_predictor']
    assert [t['parameters'] for t in plan[V15]['op_search']['trials']] == [
        t['parameters'] for t in plan[V10]['op_search']['trials']]
    trials = plan[V15]['trials']
    assert len(trials) == 6
    assert all(t['config']['op_transfer']['lr'] == 1e-4 and t['config']['model']['dropout'] == .1
               for t in trials)
    _, grid = init_model_pin(V15, tmp_path)
    assert read_pin(grid) == read_pin(configs / 'search_spaces' / grid.name)


def test_v15_single_preset():
    cmd = ['bash', str(ROOT / 'single_circuit/train_lasd_moe_pin.sh'), '--graph-layer-detach-v15', '--dry-run']
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert f'--models {V15} --seeds' in result.stdout
