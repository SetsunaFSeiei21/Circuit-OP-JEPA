"""Dual-LASD models reuse OP-test math and keep pretraining independently replayable."""
import contextlib
import copy
import io
import json
from unittest.mock import patch

import pytest
import torch

from device_jepa.training import state_digest
from experiments.op_transfer import engine
from final_exam.lasd_moe_registry_pin import LASD_OP_VARIANTS_PIN, validate_lasd_moe_contract_pin
from final_exam.models.lasd_op_predictor_pin import LASDDeviceOPPredictorPin
from final_exam.models.lasd_moe_pin import LASDMoEModelPin
from final_exam.models.op_transfer_pin import describe_model_pin, rebuild_model_pin, op_objective_pin
from final_exam.op_gate_data_pin import device_input_pin
from final_exam.op_test.models import DeviceOPTestModel
from final_exam.run_pin import run_experiment_pin, load_checkpoint_pin
from final_exam.tests.test_width_decoder_models_pin import inputs
from final_exam.tests.test_width_decoder_run_pin import setup


@pytest.mark.parametrize('mode', LASD_OP_VARIANTS_PIN)
def test_adapter_exact_op_test_parity_and_independent_architecture(inputs, mode):
    cfg, prep, support, batch = inputs
    op_cfg = {**cfg, 'dim': 12, 'heads': 3, 'encoder_layers': 3, 'cross_layers': 2}
    options = dict(hidden_dim=9, aggregation_distance=2, dropout=0., score_chunk_size=3)
    name = LASD_OP_VARIANTS_PIN[mode][1]
    torch.manual_seed(17)
    reference = DeviceOPTestModel(name, op_cfg, prep['device_preprocessing'], support, options).eval()
    torch.manual_seed(17)
    adapter = LASDDeviceOPPredictorPin(name, op_cfg, prep, support, options).eval()
    for actual, expected in zip(adapter(batch), reference(device_input_pin(batch))):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    loss, _, _ = op_objective_pin(adapter, batch)
    loss.backward()
    assert adapter.encoder.fusion_blocks[-1].self_attn.in_proj_weight.grad.abs().sum() > 0
    assert adapter.core.layer_fusion.head_projection[-1].weight.grad.abs().sum() > 0
    adapter.zero_grad(set_to_none=True)
    frozen_digest = state_digest(adapter)
    model = LASDMoEModelPin(mode, cfg, prep, adapter, options).train()
    model(batch).square().sum().backward()
    assert all(p.grad is None and not p.requires_grad for p in model.predictor.parameters())
    assert state_digest(adapter) == frozen_digest
    assert model.model_config['dim'] == cfg['dim'] != model.predictor.model_config['dim']
    validate_lasd_moe_contract_pin(mode, model.architecture_contract)
    recipe = describe_model_pin(model)
    restored = rebuild_model_pin(recipe, cfg, prep).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    torch.testing.assert_close(model(batch), restored(batch), atol=0, rtol=0)


@pytest.mark.parametrize('mode', LASD_OP_VARIANTS_PIN)
def test_single_pipeline_freeze_checkpoint_and_completed_resume(setup, mode):
    root, cfg, data_path, config, run = setup
    cfg['lasd_moe_pin'] = dict(hidden_dim=8, diagnostic_samples=0, aggregation_distance=1)
    cfg['op_predictor'] = dict(model={**cfg['model'], 'dim': 12, 'heads': 3},
        training=dict(epochs=1), lasd=dict(hidden_dim=8, diagnostic_samples=0, aggregation_distance=1))
    config.write_text(json.dumps(cfg))
    output, result = run('dual_lasd', [mode])
    model, payload = load_checkpoint_pin(output / f'seed_17_pin/{mode}/checkpoint_pin.pt')
    assert model.predictor.model_name == LASD_OP_VARIANTS_PIN[mode][1]
    assert all(not p.requires_grad for p in model.predictor.parameters())
    assert len(result['results']) == 1
    with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('completed model retrained')):
        replay, _ = run('dual_lasd_resume', [mode], output)
    resumed, _ = load_checkpoint_pin(replay / f'seed_17_pin/{mode}/checkpoint_pin.pt')
    assert state_digest(model) == state_digest(resumed)


@pytest.mark.parametrize('mode', ['device_op_cascade_pin', 'predicted_op_pin', 'width_decoder_op_pin',
                                 'deepgen_op_pretrained_pin', *LASD_OP_VARIANTS_PIN])
def test_op_only_search_winner_reused_without_retraining_and_no_test_access(setup, mode):
    root, cfg, data_path, config, _ = setup
    from device_jepa.data import synthetic_dataset
    data = synthetic_dataset(24)
    data['samples'] = [row for row in data['samples'] if row['circuit_id'] in ('synthetic_0', 'synthetic_1')]
    for row in data['samples']:
        row['devices'] = row['devices'][:4]
    cfg['dataset']['train_circuits'] = ['synthetic_0', 'synthetic_1']
    data_path.write_text(json.dumps(data))
    cfg['lasd_moe_pin'] = dict(hidden_dim=8, diagnostic_samples=0, aggregation_distance=1)
    cfg['op_predictor'] = dict(model=copy.deepcopy(cfg['model']), training=dict(epochs=1),
        lasd=dict(hidden_dim=8, diagnostic_samples=0, aggregation_distance=1))
    config.write_text(json.dumps(cfg))
    def execute(name, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return run_experiment_pin(data_path, config, root / f'{name}_pin', [mode], [17], 'cpu',
                joint=True, evaluation_split='val', compact_stage_checkpoints=True, **kwargs)
    searched = execute('op_search', op_pretrain_only=True)
    winner = searched['op_pretraining']
    assert winner['score'] >= 0 and winner['selection_objective'] == 'validation_normalized_op_field_equal_mse'
    assert searched['results'] == []
    assert not list((root / 'op_search_pin').rglob('test_pin.json'))
    cfg['op_predictor'] = winner['resolved_op_predictor']
    config.write_text(json.dumps(cfg))
    real_fit = engine.fit_stage
    def forbid_op(ctx, model, name, *args, **kwargs):
        assert 'op_predictor' not in name and '_predictor_pin' not in name
        return real_fit(ctx, model, name, *args, **kwargs)
    with patch.object(engine, 'fit_stage', side_effect=forbid_op):
        downstream = execute('downstream', pretrained_op_checkpoint=winner['checkpoint'])
    assert len(downstream['results']) == 1
    assert any(s.get('reused_op_checkpoint') for s in downstream['stages'])
    cfg['op_predictor']['training']['lr'] *= 2
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='search settings'):
        execute('mismatch', pretrained_op_checkpoint=winner['checkpoint'])
    with pytest.raises(ValueError, match='formal seeds'):
        run_experiment_pin(data_path, config, root / 'formal_pin', [mode], [17], 'cpu',
                           joint=True, pretrained_op_checkpoint=winner['checkpoint'])
