"""Real single-circuit search training, test isolation and recoverable OP selection."""
import contextlib
import copy
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from device_jepa.training import state_digest
from experiments.op_transfer import engine
from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin, expand_staged_grid_pin, read_pin
from final_exam.multi_circuit.context_pin import MultiCircuitContextPin
from final_exam.multi_circuit.worker_pin import prepare_pin, model_worker_pin, run_task_pin
from final_exam.run_pin import run_experiment_pin, load_checkpoint_pin, validate_request_pin
from final_exam.tests.test_run_pin import tiny_inputs


@pytest.fixture
def single(tmp_path):
    data, cfg, data_path, config_path = tiny_inputs(tmp_path)
    cfg['final_exam_pin']['model_overrides'] = {}
    cfg['model'].update(encoder_layers=4, cross_layers=2)
    cfg['lasd_moe_pin'] = dict(hidden_dim=8, dropout=0., diagnostic_samples=0, aggregation_distance=1)
    cfg['op_predictor'] = dict(model=copy.deepcopy(cfg['model']), training=dict(epochs=1, patience=0),
        lasd=dict(hidden_dim=8, dropout=0., diagnostic_samples=0, aggregation_distance=1))
    config_path.write_text(json.dumps(cfg))
    torch.set_num_threads(1)

    def run(model, name='run', split='val', resume=None, seed=17, **kwargs):
        output = tmp_path / f'{name}_pin'
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = run_experiment_pin(data_path, config_path, output, [model], [seed], 'cpu',
                smoke=True, single_search=True, evaluation_split=split, resume_from=resume, **kwargs)
        return output, result
    return data, cfg, data_path, config_path, tmp_path, run


@pytest.mark.parametrize('name', [
    'mlp_pin', 'xgboost_pin', 'gat_pin', 'deepgen_supervised_pin', 'deepgen_op_pretrained_pin',
    'gtn_pin', 'zerosim_supervised_pin', 'accformer_pin', 'device_op_cascade_pin',
    'lasd_graph_layer_headwise_detach_pin_v10', 'lasd_graph_layer_headwise_detach_pin_v11',
    'lasd_graph_layer_headwise_detach_pin_v15', *ACCFORMER_LASD_PIN,
])
def test_single_search_replay_test_isolation_and_explicit_identity(single, name):
    data, cfg, _, _, root, run = single
    output, result = run(name)
    record = read_pin(output / 'run_pin.json')
    assert record['joint'] is False and record['single_search'] is True
    assert record['circuits'] == ['synthetic_0']
    report = result['results'][0]['report']
    assert set(report['per_circuit']) == {'synthetic_0'}
    expected = np.mean([value['r2'] for value in report['per_circuit']['synthetic_0'].values()
                        if value['r2'] is not None])
    assert report['macro_r2'] == pytest.approx(expected)
    assert not list(output.rglob('test_pin.json'))
    assert not list(output.rglob('test_predictions_pin.npz'))
    directory = output / f'seed_17_pin/{name}'
    checkpoint = 'checkpoint_pin.json' if name == 'xgboost_pin' else 'checkpoint_pin.pt'
    model, _ = load_checkpoint_pin(directory / checkpoint)
    replay = root / 'replay_pin'
    replay.mkdir()
    ctx = MultiCircuitContextPin(data, read_pin(output / 'manifest_pin.json'), cfg,
        'cpu', {}, replay, preprocessing=read_pin(output / 'preprocessing_pin.json'))
    assert ctx.cache('train').device.type == 'cpu'
    with pytest.raises(RuntimeError, match='Search cannot'):
        ctx.cache('test')
    with torch.no_grad():
        values = np.concatenate([model(batch).double().numpy() for batch in ctx.batches('val', 8)])
    with np.load(directory / 'val_predictions_pin.npz', allow_pickle=False) as saved:
        np.testing.assert_allclose(values, saved['normalized_prediction'], rtol=1e-5, atol=1e-6)
        assert set(saved['circuit_id']) == {'synthetic_0'}
    if name == 'mlp_pin':
        with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('retrained completed stage')):
            recovered, _ = run(name, name='resumed', resume=output)
        other, _ = load_checkpoint_pin(recovered / f'seed_17_pin/{name}/{checkpoint}')
        assert state_digest(model) == state_digest(other)


def test_single_search_scope_and_search_to_formal_resume_are_rejected(single):
    _, cfg, _, _, root, run = single
    with pytest.raises(ValueError, match='mutually exclusive'):
        validate_request_pin(cfg, ['mlp_pin'], [17], 'cpu', joint=True, single_search=True)
    with pytest.raises(ValueError, match='requires >=2'):
        validate_request_pin(cfg, ['mlp_pin'], [17], 'cpu', joint=True)
    multi = copy.deepcopy(cfg)
    multi['dataset']['train_circuits'].append('synthetic_1')
    with pytest.raises(ValueError, match='single ID requires one'):
        validate_request_pin(multi, ['mlp_pin'], [17], 'cpu', single_search=True)
    output, _ = run('mlp_pin')
    with pytest.raises(ValueError, match='same single/joint search/formal protocol'):
        run('mlp_pin', name='invalid_formal', split='test', resume=output)
    assert not (root / 'invalid_formal_pin').exists()
    with pytest.raises(ValueError, match='formal seeds must retrain OP'):
        run('device_op_cascade_pin', name='invalid_op', split='test', pretrained_op_checkpoint='unused.pt')


def test_interrupted_single_search_restores_optimizer_and_rng(single):
    _, _, _, _, root, run = single
    reference, _ = run('mlp_pin', name='reference')
    real_fit = engine.fit_stage
    def interrupted(ctx, model, *args, **kwargs):
        calls = 0
        def before(_):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('simulated interruption')
        return real_fit(ctx, model, *args, **kwargs, before_epoch=before)
    with patch.object(engine, 'fit_stage', side_effect=interrupted):
        with pytest.raises(RuntimeError, match='simulated interruption'):
            run('mlp_pin', name='interrupted')
    recovered, result = run('mlp_pin', name='recovered', resume=root / 'interrupted_pin')
    assert result['stages'][0]['resume']['optimizer_state_restored']
    assert result['stages'][0]['resume']['restored_epoch'] == 1
    a, _ = load_checkpoint_pin(reference / 'seed_17_pin/mlp_pin/checkpoint_pin.pt')
    b, _ = load_checkpoint_pin(recovered / 'seed_17_pin/mlp_pin/checkpoint_pin.pt')
    assert state_digest(a) == state_digest(b)


def test_worker_op_then_performance_selection_fresh_formal_seeds_and_idempotence(single):
    _, cfg, data_path, _, root, _ = single
    model = 'device_op_cascade_pin'
    cfg['final_exam_pin']['models'] = [model]
    plan = {model: expand_staged_grid_pin(model, cfg, {
        'op_grid': {'op_predictor.training.lr': [1e-4, 3e-4]},
        'grid': {'op_transfer.lr': [1e-4, 3e-4]},
    })}
    campaign = root / 'campaign_pin'
    protocol = dict(dataset=cfg['dataset'], normalization=cfg['normalization'], search_seed=11,
        seeds=[17, 29], selection='circuit_macro_val_r2', baseline=model)
    record = dict(single_search=True, protocol=protocol, models=[model], source_files={},
        source_digest=digest_pin({}), plan_digest=digest_pin(plan), canonical_data=str(data_path),
        code_commit='fixture', smoke=True, fixed_config=False, device='cpu', raw_root='',
        log_dir=str(root / 'logs_pin'), hpc_dir=str(root / 'hpc_logs_pin'),
        storage=dict(mode='lean', data_cache_root=str(root / 'cache_pin')))
    atomic_pin(campaign / 'campaign_pin.json', record)
    atomic_pin(campaign / 'plan_pin.json', plan)
    prepare_pin(campaign)
    model_worker_pin(campaign, 0, 'search')
    selected_op = read_pin(campaign / f'selected_op_pin/{model}.json')
    op_trials = read_pin(campaign / f'op_search_pin/{model}/trials_pin.json')
    assert selected_op['validation_loss'] == min(t['op_val_loss'] for t in op_trials)
    selected = read_pin(campaign / f'selected_pin/{model}.json')
    perf_trials = read_pin(campaign / f'search_pin/{model}/trials_pin.json')
    assert selected['validation_macro_r2'] == max(t['macro_r2'] for t in perf_trials)
    assert selected['config']['op_predictor'] == selected_op['op_predictor']
    assert not (campaign / 'training_pin').exists()
    for directory in ('search_pin', 'op_search_pin'):
        assert not list((campaign / directory).rglob('test_predictions_pin.npz'))
    for task in (campaign / 'search_pin').rglob('task_pin.json'):
        assert read_pin(task)['pretrained_op_checkpoint'] == selected_op['checkpoint']
    model_worker_pin(campaign, 0, 'train')
    tasks = list((campaign / 'training_pin').rglob('task_pin.json'))
    assert len(tasks) == 2
    for path in tasks:
        task = read_pin(path)
        assert 'pretrained_op_checkpoint' not in task
        output = Path(task['output'])
        actual = read_pin(output / 'run_pin.json')
        assert actual['single_search'] is True and actual['joint'] is False
        assert any(s['optimizer_steps'] > 0 and s['stage_id'].endswith('/device_op_predictor_pin')
                   for s in read_pin(output / 'stages_pin.json'))
    with patch('final_exam.multi_circuit.worker_pin.subprocess.run',
               side_effect=AssertionError('restarted completed task')):
        prepare_pin(campaign)
        model_worker_pin(campaign, 0, 'all')
    with pytest.raises(ValueError, match='Formal seeds must retrain OP'):
        run_task_pin(campaign, model, 17, selected['config'], campaign / 'forbidden_pin', 'test',
                     pretrained_op_checkpoint=selected_op['checkpoint'])
    record.pop('single_search')
    atomic_pin(campaign / 'campaign_pin.json', record)
    with pytest.raises(ValueError, match='Prepared data identity changed'):
        prepare_pin(campaign)
