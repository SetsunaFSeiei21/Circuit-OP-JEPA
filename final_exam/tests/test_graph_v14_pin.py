"""LASD v14 compares the original per-head distributions in performance PEs."""
from collections import deque
import copy
import csv
import json
from pathlib import Path
import subprocess

import pytest
import torch
from torch import nn

from final_exam.lasd_moe_registry_pin import validate_lasd_moe_contract_pin
from final_exam.models.attention_power_score_pin import AttentionPowerScoreExtractorPin
from final_exam.models.lasd_moe_pin import LASDMoEModelPin
from final_exam.models.lasd_op_predictor_pin import LASDDeviceOPPredictorPin
from final_exam.multi_circuit.config_pin import init_model_pin, read_pin
from final_exam.multi_circuit.launch_pin import build_plan_pin as joint_plan
from final_exam.run_pin import load_checkpoint_pin
from final_exam.single_circuit_search.launch_pin import build_plan_pin as single_plan
from final_exam.tests.test_width_decoder_models_pin import inputs
from final_exam.tests.test_width_decoder_run_pin import setup

ROOT = Path(__file__).resolve().parents[1]
V10 = 'lasd_graph_layer_headwise_detach_pin_v10'
V14A = 'lasd_graph_layer_headwise_detach_pin_v14a'
V14B = 'lasd_graph_layer_headwise_detach_pin_v14b'


@pytest.mark.parametrize('lag,expected', [(1, [0., .5, 0., .5, .5]), (2, [0., 0., .5, .5, 0.])])
def test_attention_moves_between_pins_with_identical_three_order_rt(lag, expected):
    # Both matrices are doubly stochastic, with identical diagonals at every power.
    a = torch.tensor([[.7, .1, .1, .1], [.1, .2, .6, .1],
                      [.1, .1, .2, .6], [.1, .6, .1, .2]], dtype=torch.float64)
    x = torch.zeros(1, 4, 4, dtype=a.dtype)
    valid = torch.ones(1, 4, dtype=torch.bool)
    attention = nn.MultiheadAttention(4, 1, dropout=.9, batch_first=True).double().train()
    extractor = AttentionPowerScoreExtractorPin(3, chunk_size=2)
    history = deque(maxlen=lag)
    results = [extractor(attention, x, p.log(), valid, tv_history=history)
               for p in (a, a.T, a.T, a, a.T)]
    for (powers, tv), value in zip(results, expected):
        torch.testing.assert_close(powers, results[0][0])
        torch.testing.assert_close(tv[0, :, 0], x.new_tensor([0., value, value, value]))


@pytest.mark.parametrize('lag', [1, 2])
@pytest.mark.parametrize('distance,chunk', [(1, 1), (2, 16), (3, 2)])
def test_tv_matches_native_probabilities_with_different_masks_and_padding(lag, distance, chunk):
    torch.manual_seed(17)
    valid = torch.tensor([[True]*5, [True, True, True, False, False]])
    history = deque(maxlen=lag)
    extractor = AttentionPowerScoreExtractorPin(distance, chunk_size=chunk)
    full = []
    for layer in range(5):
        attention = nn.MultiheadAttention(8, 2, dropout=.7, batch_first=True).double()
        x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
        mask = torch.randn(2, 2, 5, 5, dtype=x.dtype)
        if layer % 2 == 0:
            # Local mask with both GRAPH and self connections.
            mask[:, :, 1:, 1:].masked_fill_(~torch.eye(4, dtype=torch.bool), -torch.inf)
        mask = mask.masked_fill(~valid[:, None, None, :], -torch.inf).flatten(0, 1)
        with torch.no_grad():
            _, a = attention.eval()(x, x, x, attn_mask=mask, need_weights=True,
                                    average_attn_weights=False)
            full.append(a.masked_fill(~valid[:, None, :, None], 0.))
        attention.train()
        rng = torch.get_rng_state()
        rt, actual = extractor(attention, x, mask, valid, tv_history=history)
        assert torch.equal(torch.get_rng_state(), rng)
        assert not actual.requires_grad and not rt.requires_grad
        expected = torch.zeros_like(actual) if layer < lag else (
            .5 * (full[layer] - full[layer-lag]).abs().sum(-1).transpose(1, 2))
        torch.testing.assert_close(actual, expected)
        assert torch.count_nonzero(actual[~valid]) == 0
        torch.testing.assert_close(rt, extractor(attention, x, mask, valid))


@pytest.mark.parametrize('mode,lag', [(V14A, 1), (V14B, 2)])
@pytest.mark.parametrize('depth', [2, 5])
def test_only_tv_changes_routing_and_v10_can_be_recovered(inputs, mode, lag, depth):
    cfg, prep, support, batch = inputs
    cfg = {**cfg, 'cross_layers': depth, 'encoder_layers': depth+2}
    opts = dict(hidden_dim=12, aggregation_distance=2, score_chunk_size=3)
    predictor = LASDDeviceOPPredictorPin('op_device_lasd_v7', cfg, prep, support, opts)
    torch.manual_seed(11)
    base = LASDMoEModelPin(V10, cfg, prep, copy.deepcopy(predictor), opts).eval()
    torch.manual_seed(11)
    model = LASDMoEModelPin(mode, cfg, prep, copy.deepcopy(predictor), opts).eval()
    assert set(model.state_dict()) - set(base.state_dict()) == {'tv_projection.weight'}
    for key, tensor in base.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[key], rtol=0, atol=0)
    expected, reference = base(batch, return_scores=True)
    output, info = model(batch, return_scores=True)
    for key in ('score_features', 'power_scores', 'power_differences', 'power_global_differences'):
        torch.testing.assert_close(reference[key], info[key], rtol=0, atol=0)
    tv = info['attention_tv']
    assert tv.shape == (*info['valid'].shape, depth, cfg['heads'])
    assert not tv.requires_grad and not tv[:, :, :lag].count_nonzero()
    torch.testing.assert_close(model(batch), output, rtol=0, atol=0)
    if depth > lag:
        assert tv[:, :, lag:].count_nonzero()
        assert not torch.equal(reference['layer_weights'], info['layer_weights'])
        output.square().sum().backward()
        assert model.tv_projection.weight.grad.abs().sum() > 0
        assert all(p.grad is None and not p.requires_grad for p in model.predictor.parameters())
        assert model.encoder.fusion_blocks[0].self_attn.in_proj_weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.tv_projection.weight.zero_()
    # Use the same MHA execution path (grad enabled) as the v10 reference.
    torch.testing.assert_close(model(batch), expected, rtol=0, atol=0)
    spec = model.architecture_contract
    assert spec['attention_tv']['lag'] == lag
    validate_lasd_moe_contract_pin(mode, spec)
    spec['attention_tv']['lag'] = 3-lag
    with pytest.raises(ValueError):
        validate_lasd_moe_contract_pin(mode, spec)


def test_paired_training_shares_frozen_v10_op_and_exports_actual_reference_pe(setup):
    _, cfg, _, config, run = setup
    cfg['model'].update(encoder_layers=5, cross_layers=3)
    cfg['lasd_moe_pin'] = dict(aggregation_distance=2, hidden_dim=8, diagnostic_samples=1)
    config.write_text(json.dumps(cfg))
    output, result = run('paired', [V10, V14A, V14B])
    assert sum(s['stage_id'].endswith('/device_op_lasd_v7_predictor_pin')
               for s in result['stages']) == 1
    seed = output / 'seed_17_pin'
    for mode, lag in ((V14A, 1), (V14B, 2)):
        model, payload = load_checkpoint_pin(seed / mode / 'checkpoint_pin.pt')
        assert payload['recipe']['architecture'] == model.architecture_contract
        assert model.architecture_contract['attention_tv']['lag'] == lag
        assert 'attention_tv' not in model.predictor.architecture_contract
        history = read_pin(seed / 'stages_pin' / mode / 'history_pin.json')
        groups = history[0]['encoder_gradients']['layers']
        assert any(g['layer'] == 'SCORE_TV1' and g['mean_l2'] > 0 for g in groups)
        with (seed / mode / 'lasd_moe_scores_pin.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert any(float(row['attention_tv']) > 0 for row in rows)
        for row in rows:
            layer = int(row['pe_layer'])
            assert int(row['tv_lag']) == lag
            assert row['tv_reference_pe'] == (str(layer-lag) if layer > lag else '')
            assert row['tv_is_boundary_fill'] == str(layer <= lag)
            assert row['delta_is_boundary_fill'] == str(layer == 1)
            if layer <= lag:
                assert float(row['attention_tv']) == 0.


@pytest.mark.parametrize('task', ['single_circuit_search', 'multi_circuit'])
def test_grid_uses_v10_op_and_fixed_downstream_lr(task, tmp_path):
    configs = ROOT / task / 'configs_pin'
    build = single_plan if task == 'single_circuit_search' else joint_plan
    _, plans = build([V10, V14A, V14B], ['A', 'B'], configs, configs / 'protocol_pin.json', None, None)
    plan = plans['A'] if task == 'single_circuit_search' else plans
    for mode in (V14A, V14B):
        assert plan[mode]['config']['op_predictor'] == plan[V10]['config']['op_predictor']
        assert [t['parameters'] for t in plan[mode]['op_search']['trials']] == [
            t['parameters'] for t in plan[V10]['op_search']['trials']]
        assert len(plan[mode]['trials']) == 6
        assert all('op_transfer.lr' not in t['parameters'] and t['config']['op_transfer']['lr'] == 1e-4
                   for t in plan[mode]['trials'])
        _, space = init_model_pin(mode, tmp_path)
        assert read_pin(space) == read_pin(configs / 'search_spaces' / space.name)


def test_single_circuit_presets():
    for suffix, names in [('v14a', [V14A]), ('v14b', [V14B]), ('v14a-v14b', [V14A, V14B])]:
        cmd = ['bash', str(ROOT / 'single_circuit/train_lasd_moe_pin.sh'),
               '--graph-layer-detach-' + suffix, '--dry-run']
        result = subprocess.run(cmd, check=True, text=True, capture_output=True)
        assert '--models ' + ' '.join(names) + ' --seeds' in result.stdout
