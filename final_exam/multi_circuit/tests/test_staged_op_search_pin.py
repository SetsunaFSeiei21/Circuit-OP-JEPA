"""Independent OP selection, immutable reuse, fresh formal seeds and lean replay."""
import copy
from pathlib import Path
from unittest.mock import patch

import pytest

from final_exam.multi_circuit.config_pin import (
    atomic_pin, digest_pin, read_pin, expand_staged_grid_pin, with_selected_op_pin,
    materialize_op_predictor_pin, allowed_grid_pin,
)
from final_exam.multi_circuit.tests.test_joint_pin import joint
from final_exam.multi_circuit.worker_pin import prepare_pin, model_worker_pin, run_task_pin
from final_exam.multi_circuit.summarize_pin import export_pin


def test_op_grid_is_additive_not_cartesian_and_namespace_isolated(joint):
    _, cfg, _, _ = joint
    name = 'lasd_graph_layer_headwise_detach_pin_v10'
    space = {'op_grid': {'op_predictor.training.lr': [1e-4, 3e-4],
                         'op_predictor.lasd.aggregation_distance': [1, 2]},
             'grid': {'model.dim': [8, 16], 'lasd_moe_pin.aggregation_distance': [1, 2, 3]}}
    plan = expand_staged_grid_pin(name, cfg, space)
    assert len(plan['op_search']['trials']) == 4
    assert len(plan['trials']) == 6
    assert {t['config']['op_predictor']['model']['dim'] for t in plan['trials']} == {cfg['model']['dim']}
    assert all(t['config']['lasd_moe_pin']['aggregation_distance'] == 2 for t in plan['op_search']['trials'])
    assert 'op_predictor.lasd.aggregation_distance' not in allowed_grid_pin('device_op_cascade_pin')
    with pytest.raises(ValueError, match='unapproved'):
        expand_staged_grid_pin('device_op_cascade_pin', cfg, space)


def test_legacy_flat_op_paths_are_split_only_for_new_plans(joint):
    _, cfg, _, _ = joint
    plan = expand_staged_grid_pin('device_op_cascade_pin', cfg, {'grid': {
        'op_predictor.training.lr': [1e-4, 3e-4], 'op_transfer.lr': [1e-4, 2e-4, 3e-4]}})
    assert len(plan['op_search']['trials']) == 2 and len(plan['trials']) == 3
    assert all(not any(k.startswith('op_predictor.') for k in t['parameters']) for t in plan['trials'])
    with pytest.raises(ValueError, match='no OP'):
        expand_staged_grid_pin('mlp_pin', cfg, {'grid': {}, 'op_grid': {'op_predictor.training.lr': [1e-4]}})


def test_deepgen_encoder_transfer_conditions_downstream_grid(joint):
    _, cfg, _, _ = joint
    name = 'deepgen_op_pretrained_pin'
    plan = expand_staged_grid_pin(name, cfg, {'op_grid': {'op_predictor.model.dim': [8, 16]},
                                           'grid': {'model.dim': [8, 16], 'op_transfer.lr': [1e-4]}})
    assert len(plan['op_search']['trials']) == 2
    for t in plan['op_search']['trials']:
        assert t['config']['model']['dim'] == t['config']['op_predictor']['model']['dim']
    winning = plan['op_search']['trials'][1]['config']['op_predictor']
    candidates = [with_selected_op_pin(name, t, winning) for t in plan['trials']]
    assert sum(c is not None for c in candidates) == 1
    assert next(c for c in candidates if c is not None)['model']['dim'] == 16


def staged_campaign(joint):
    _, cfg, root, _ = joint
    name = 'device_op_cascade_pin'
    cfg = copy.deepcopy(cfg)
    cfg['final_exam_pin']['models'] = [name]
    cfg['op_predictor'] = {'training': {'epochs': 1, 'patience': 0}}
    item = expand_staged_grid_pin(name, cfg, {'op_grid': {'op_predictor.training.lr': [1e-4, 3e-4]},
        'grid': {'op_transfer.lr': [1e-4, 3e-4]}})
    campaign = root/'staged_campaign_pin'
    plan = {name: item}
    protocol = dict(dataset=cfg['dataset'], normalization=cfg['normalization'], search_seed=11,
        seeds=[17, 29], selection='circuit_macro_val_r2', baseline=name)
    record = dict(protocol=protocol, models=[name], source_files={}, source_digest=digest_pin({}),
        plan_digest=digest_pin(plan), canonical_data=str(root/'data.json'), code_commit='fixture',
        smoke=True, fixed_config=False, device='cpu', conda_home='', conda_env='', raw_root='',
        log_dir=str(root/'logs_pin'), hpc_dir=str(root/'hpc_logs_pin'),
        storage=dict(mode='lean', data_cache_root=str(root/'cache_pin')))
    atomic_pin(campaign/'campaign_pin.json', record)
    atomic_pin(campaign/'plan_pin.json', plan)
    return campaign, name


def test_two_stage_real_training_fresh_formal_seeds_and_lean_resume(joint):
    campaign, model = staged_campaign(joint)
    prepare_pin(campaign)
    model_worker_pin(campaign, 0, 'search')
    selected_op = read_pin(campaign/'selected_op_pin'/f'{model}.json')
    trials = read_pin(campaign/'op_search_pin'/model/'trials_pin.json')
    assert len(trials) == 2
    assert selected_op['validation_loss'] == min(t['op_val_loss'] for t in trials)
    assert Path(selected_op['checkpoint']).is_file()
    assert len(list((campaign/'op_search_pin').rglob('*.pt'))) == 1
    selected = read_pin(campaign/'selected_pin'/f'{model}.json')
    assert selected['config']['op_predictor'] == selected_op['op_predictor']
    search_tasks = list((campaign/'search_pin').rglob('task_pin.json'))
    assert len(search_tasks) == 2
    assert all(read_pin(t)['pretrained_op_checkpoint'] == selected_op['checkpoint'] for t in search_tasks)
    for root in ('search_pin', 'op_search_pin'):
        assert not list((campaign/root).rglob('test_pin.json'))
        assert not list((campaign/root).rglob('test_predictions_pin.npz'))
    model_worker_pin(campaign, 0, 'train')
    formal_tasks = list((campaign/'training_pin').rglob('task_pin.json'))
    assert len(formal_tasks) == 2
    assert all('pretrained_op_checkpoint' not in read_pin(t) for t in formal_tasks)
    for task in formal_tasks:
        stages = read_pin(Path(read_pin(task)['output'])/'stages_pin.json')
        assert any(s['optimizer_steps'] > 0 and s['stage_id'].endswith('/device_op_predictor_pin') for s in stages)
    with patch('final_exam.multi_circuit.worker_pin.subprocess.run', side_effect=AssertionError('retrained complete task')):
        model_worker_pin(campaign, 0, 'all')
    export_pin(campaign)
    summary = read_pin(campaign/'reports_pin/summary_pin.json')
    assert len(summary['OPSearchTrials']) == 2 and len(summary['OPBestConfigs']) == 1
    assert any(row['phase'] == 'op_search' for row in summary['TrainingCost'])
    assert all(row['completed_seeds'] == 2 for row in summary['PooledTest'])


def test_test_phase_cannot_inject_search_checkpoint(joint):
    campaign, model = staged_campaign(joint)
    prepare_pin(campaign)
    cfg = read_pin(campaign/'plan_pin.json')[model]['config']
    with pytest.raises(ValueError, match='Formal seeds'):
        run_task_pin(campaign, model, 17, cfg, campaign/'forbidden', 'test', pretrained_op_checkpoint='missing.pt')


def test_all_failed_op_grid_blocks_downstream_selection(joint):
    campaign, model = staged_campaign(joint)
    prepare_pin(campaign)
    calls = []
    def fail(*args, **kwargs):
        calls.append(kwargs)
        return {'status': 'failed'}
    with patch('final_exam.multi_circuit.worker_pin.run_task_pin', side_effect=fail):
        with pytest.raises(RuntimeError, match='no successful OP trials'):
            model_worker_pin(campaign, 0, 'all')
    assert len(calls) == 2 and all(call.get('op_pretrain_only') for call in calls)
    assert not (campaign/'selected_pin'/f'{model}.json').exists()
    assert not (campaign/'selected_op_pin'/f'{model}.json').exists()
