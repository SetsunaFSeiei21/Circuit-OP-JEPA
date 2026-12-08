"""OP-only equivalence, leakage, gradient-boundary and replay checks."""
import copy
import io
import re

import pytest
import torch

from device_jepa.data import build_manifest, fit_preprocessor, samples_for_split, synthetic_dataset
from device_jepa.resident import ResidentDataset
from experiments.op_transfer.models import OPPredictor, design_encoder, fit_op_support
from final_exam.models.hyper_connection_pin import HyperConnectionPEBlockPin
from final_exam.models.lasd_moe_pin import _fuse_pe_memories_pin
from final_exam.op_test.models import MODEL_NAMES, build_model


@pytest.fixture(scope='module')
def inputs():
    torch.set_num_threads(1)
    data = synthetic_dataset(16)
    data['samples'] = [row for row in data['samples'] if row['circuit_id'] in ('synthetic_0', 'synthetic_1')]
    manifest = build_manifest(data, config=dict(train_circuits=['synthetic_0', 'synthetic_1'],
        ood_circuits=[], split_ratios=[.6, .2, .2], split_seed=17))
    prep = fit_preprocessor(data, manifest, include_performance=False)
    rows = samples_for_split(data, manifest, 'train')
    support = fit_op_support(rows, prep)
    selected = [min(rows, key=lambda row: len(row['devices'])),
                max(rows, key=lambda row: len(row['devices']))]
    store = ResidentDataset(selected, prep, 'cpu', include_op=True, max_tokens=16, verbose=False)
    _, batch = next(store.batches(2, metadata=True))
    cfg = dict(dim=8, heads=2, encoder_layers=5, cross_layers=3, ffn_dim=16,
        decoder_layers=1, decoder_ffn_dim=16, dropout=0., max_devices=16, terminal_bias=True)
    return cfg, prep, support, batch


def make(inputs, name, distance=2):
    cfg, prep, support, _ = inputs
    return build_model(name, cfg, prep, support,
        {'hidden_dim': 12, 'dropout': 0., 'score_chunk_size': 3, 'aggregation_distance': distance})


def test_baseline_is_exact_existing_op_predictor(inputs):
    cfg, prep, support, batch = inputs
    torch.manual_seed(17)
    reference = OPPredictor(design_encoder(cfg, prep), prep, support).eval()
    torch.manual_seed(17)
    baseline = make(inputs, 'op_device_baseline').eval()
    assert reference.state_dict().keys() == baseline.state_dict().keys()
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, baseline.state_dict()[key], atol=0, rtol=0)
    expected = reference(batch)
    actual = baseline(batch)
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert baseline.layer_fusion is None
    assert baseline.architecture_contract['output_head'] == 'shared_per_device_linear_gelu_linear'


@pytest.mark.parametrize('name', MODEL_NAMES[1:])
def test_matched_seed_preserves_common_encoder_and_op_head(inputs, name):
    torch.manual_seed(29)
    baseline = make(inputs, MODEL_NAMES[0])
    torch.manual_seed(29)
    variant = make(inputs, name)
    state = variant.state_dict()
    for key, value in baseline.state_dict().items():
        other = re.sub(r'(encoder\.fusion_blocks\.\d+\.)', r'\1block.', key) if name.endswith('v9') else key
        torch.testing.assert_close(value, state[other], atol=0, rtol=0)


@pytest.mark.parametrize('name', MODEL_NAMES)
def test_true_op_and_performance_never_enter_model(inputs, name):
    model = make(inputs, name).eval()
    batch = inputs[-1]
    poisoned = copy.deepcopy(batch)
    for key in ('op', 'physical_op', 'performance', 'physical_performance'):
        poisoned[key] = torch.full_like(batch['op'], float('nan'))
    poisoned['op_mask'] = ~batch['op_mask']
    poisoned['op_target_mask'] = ~batch['op_target_mask']
    poisoned['op_status'] = ['arbitrary'] * batch['device_mask'].shape[0]
    expected, expected_support = model(batch)
    actual, actual_support = model(poisoned)
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    assert torch.equal(expected_support, actual_support)
    assert not actual_support[~batch['device_mask']].any()
    assert torch.count_nonzero(actual[~actual_support]) == 0


@pytest.mark.parametrize('name', MODEL_NAMES[1:])
@pytest.mark.parametrize('distance', [1, 2])
def test_all_pe_scores_detached_taps_and_live_residual_gradients(inputs, name, distance):
    torch.manual_seed(43)
    model = make(inputs, name, distance).train()
    retained = []
    original = model.encoder.forward_fusion_memories

    def remember(*args, **kwargs):
        result = original(*args, **kwargs)
        for memory in result[0]:
            memory.retain_grad()
            retained.append(memory)
        return result

    model.encoder.forward_fusion_memories = remember
    prediction, supported, diag = model(inputs[-1], return_scores=True)
    cfg = inputs[0]
    assert diag['power_scores'].shape[2:] == (distance, cfg['cross_layers'], cfg['heads'], 2)
    assert not diag['score_features'].requires_grad
    assert torch.count_nonzero(diag['power_differences'][:, :, :, 0]) == 0
    weights = diag['layer_weights'][diag['valid']]
    torch.testing.assert_close(weights.sum(-1), torch.ones(weights.shape[:-1]))
    assert torch.count_nonzero(diag['layer_weights'][~diag['valid']]) == 0
    prediction[supported].square().mean().backward()
    assert all(memory.grad is None for memory in retained[:-1])
    assert retained[-1].grad.abs().sum() > 0
    # Earlier PEs still train through the normal sequential path to the residual.
    for block in [*model.encoder.structure_encoder.blocks, *model.encoder.fusion_blocks]:
        gradient = block.self_attn.in_proj_weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert model.encoder.parameter_names.weight.grad.abs().sum() > 0
    for projection in model.layer_fusion.order_projections:
        assert projection[0].weight.grad.abs().sum() > 0
    assert model.layer_fusion.head_projection[-1].weight.grad.abs().sum() > 0
    assert model.layer_fusion.layer_encoder.self_attn.in_proj_weight.grad.abs().sum() > 0
    assert all(block.self_attn.in_proj_weight.grad.abs().sum() > 0
               for block in model.layer_fusion.graph_blocks)
    assert model.head[-1].weight.grad.abs().sum() > 0
    assert model.final_graph_encoder is None


@pytest.mark.parametrize('name', MODEL_NAMES[1:])
def test_exact_last_pe_residual_and_optional_post_sum_norm(inputs, name):
    model = make(inputs, name).eval()
    retained = []
    original = model.encoder.forward_fusion_memories

    def remember(*args, **kwargs):
        result = original(*args, **kwargs)
        retained.extend(result[0])
        return result

    model.encoder.forward_fusion_memories = remember
    memory, padding, diag = model.memory(inputs[-1], return_scores=True)
    fused, _ = _fuse_pe_memories_pin(retained, diag['layer_logits'], padding)
    expected = retained[-1] + fused
    if 'hyper_connection' in model.architecture_contract:
        assert all(isinstance(block, HyperConnectionPEBlockPin) for block in model.encoder.fusion_blocks)
        assert model.architecture_contract['hyper_connection']['scope'] == 'op_predictor_pe_only'
    else:
        assert all(not isinstance(block, HyperConnectionPEBlockPin) for block in model.encoder.fusion_blocks)
    if 'decoder_input_norm' in model.architecture_contract:
        assert isinstance(model.decoder_input_norm, torch.nn.LayerNorm)
        expected = model.decoder_input_norm(expected).masked_fill(padding.unsqueeze(-1), 0.)
    else:
        assert model.decoder_input_norm is None
    torch.testing.assert_close(memory, expected, atol=0, rtol=0)


@pytest.mark.parametrize('name', MODEL_NAMES)
def test_heterogeneous_padding_batch_isolation_and_state_roundtrip(inputs, name):
    model = make(inputs, name).eval()
    batch = inputs[-1]
    assert (~batch['device_mask']).any()
    output, support = model(batch)
    for index in range(2):
        single = {key: value[index:index+1] if isinstance(value, torch.Tensor) else [value[index]]
                  for key, value in batch.items()}
        actual, actual_support = model(single)
        torch.testing.assert_close(actual, output[index:index+1], atol=3e-7, rtol=2e-5)
        assert torch.equal(actual_support, support[index:index+1])
    handle = io.BytesIO()
    torch.save(model.state_dict(), handle)
    handle.seek(0)
    rebuilt = make(inputs, name).eval()
    rebuilt.load_state_dict(torch.load(handle, weights_only=True))
    torch.testing.assert_close(rebuilt(batch)[0], output, atol=0, rtol=0)
    assert rebuilt.architecture_contract == model.architecture_contract


def test_pe1_is_observed_before_design_fusion_but_memory_includes_design(inputs):
    model = make(inputs, 'op_device_lasd_v7').eval()
    batch = inputs[-1]
    changed = copy.deepcopy(batch)
    changed['parameters'] = batch['parameters'] + batch['parameter_mask'].to(torch.float32) * .7
    memory, _, before = model.memory(batch, return_scores=True)
    after_memory, _, after = model.memory(changed, return_scores=True)
    torch.testing.assert_close(before['power_scores'][:, :, :, 0], after['power_scores'][:, :, :, 0],
                               atol=0, rtol=0)
    assert not torch.equal(before['power_scores'][:, :, :, 1:], after['power_scores'][:, :, :, 1:])
    assert not torch.equal(memory, after_memory)


def test_rejects_unknown_variant_and_pin_preprocessing(inputs):
    cfg, prep, support, _ = inputs
    with pytest.raises(ValueError, match='Unknown OP-test'):
        build_model('anything', cfg, prep, support)
    with pytest.raises(ValueError, match='original device'):
        build_model('op_device_baseline', cfg, {**prep, 'granularity': 'pin'}, support)
