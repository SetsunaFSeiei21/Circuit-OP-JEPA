"""Actual OP fits, checkpoint replay, shared data and interrupted-stage recovery."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from device_jepa.data import load_dataset, synthetic_dataset
from device_jepa.training import state_digest
from experiments.op_transfer import engine
from final_exam.op_test.config import resolve_config
from final_exam.op_test.data import OPDataContext
from final_exam.op_test.models import MODEL_NAMES
from final_exam.op_test.report_log import format_report
from final_exam.op_test.run import load_checkpoint, run_experiment


@pytest.fixture
def inputs(tmp_path):
    torch.set_num_threads(1)
    dataset = synthetic_dataset(12)
    dataset['samples'] = [r for r in dataset['samples']
                          if r['circuit_id'] in ('synthetic_0', 'synthetic_1')]
    for row in dataset['samples']:
        row['performance'] = {}
    path = tmp_path / 'canonical.json'
    path.write_text(json.dumps(dataset))
    config = dict(op_predictor=dict(
        model=dict(dim=8, heads=2, encoder_layers=4, cross_layers=3,
                   ffn_dim=16, max_devices=32, dropout=0.),
        training=dict(epochs=2, lr=.001, batch_size=4, patience=0, torch_threads=1)),
        dataset=dict(split_ratios=[.6,.2,.2], split_seed=17, sampling_seed=17,
                     max_samples_per_circuit=None),
        normalization=dict(weighting='equal_circuit'),
        op_test=dict(lasd=dict(hidden_dim=8, score_chunk_size=8, checkpoint_scores=False,
                              aggregation_distance=2, diagnostic_samples=0)))
    return dataset, path, config


def read(path):
    return json.loads(path.read_text())


def test_three_models_two_seeds_joint_no_performance_replay_and_resume(inputs, tmp_path):
    _, path, cfg = inputs
    out = tmp_path / 'run'
    kwargs = dict(config=cfg, output=out, circuits=['synthetic_0','synthetic_1'],
        models=list(MODEL_NAMES), seeds=[17,29], device='cpu', mode='multi',
        data_path=path, data_cache=tmp_path/'cache')
    result = run_experiment(**kwargs)
    assert result['status'] == 'complete'
    assert not list(out.rglob('last.pt'))
    assert not list(out.rglob('best.pt'))
    assert not [p for p in out.rglob('attempt_*') if p.is_dir()]
    assert len(list(out.rglob('checkpoint.pt'))) == 6
    assert not list(out.rglob('predictions_*.jsonl.gz'))
    canonical = out/'data_pin/data_pin.json.gz'
    cached = next((tmp_path/'cache').glob('*/data_pin.json.gz'))
    assert canonical.stat().st_ino == cached.stat().st_ino
    dataset = load_dataset(canonical, sampling_config=read(out/'config.json')['dataset'])
    context = OPDataContext(dataset, read(out/'data/manifest.json'), read(out/'config.json'),
        'cpu', tmp_path/'replay', preprocessing=read(out/'data/preprocessing.json'))
    batch = next(context.batches('test',4))
    for seed in (17,29):
        for name in MODEL_NAMES:
            task = out/'training'/f'seed_{seed}'/name
            model, payload = load_checkpoint(task/'checkpoint.pt')
            assert payload['complete']
            assert read(task/'cost.json')['parameters'] == sum(p.numel() for p in model.parameters())
            report = read(task/'report_test.json')
            assert report['model'] == name and report['seed'] == seed
            assert set(report['circuits']) == {'synthetic_0','synthetic_1'}
            task_log = (out/'logs'/f'seed_{seed}'/name/'attempt_001.log').read_text()
            run_log = (out/'logs/run_001.log').read_text()
            for split in ('val', 'test'):
                report_path = task/f'report_{split}.json'
                expected = format_report(read(report_path), report_path)
                assert expected in task_log
                assert expected in run_log
                assert f'[OP EVAL START] model={name} seed={seed} split={split}' in task_log
            poisoned = deepcopy(batch)
            poisoned['op'][:] = float('nan')
            poisoned['op_mask'] = ~poisoned['op_mask']
            with torch.no_grad():
                torch.testing.assert_close(model(batch)[0], model(poisoned)[0], atol=0, rtol=0)
    with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('completed model retrained')):
        resumed = run_experiment(**kwargs, resume=True)
    assert resumed['status'] == 'complete'
    replay_log = (out/'logs/run_002.log').read_text()
    for seed in (17, 29):
        for name in MODEL_NAMES:
            report_path = out/'training'/f'seed_{seed}'/name/'report_test.json'
            assert format_report(read(report_path), report_path) in replay_log
    assert (out/'summary_per_circuit.csv').is_file()
    assert (out/'summary_pooled.csv').is_file()
    with pytest.raises(ValueError, match='already exists'):
        run_experiment(**kwargs)
    with pytest.raises(ValueError, match='differ'):
        run_experiment(**{**kwargs, 'seeds':[43]}, resume=True)


def test_exact_epoch_recovery_and_sampling_before_split(inputs, tmp_path):
    data, _, cfg = inputs
    data['samples'] = [r for r in data['samples'] if r['circuit_id'] == 'synthetic_0']
    path = tmp_path/'single.json'
    path.write_text(json.dumps(data))
    cfg['dataset']['max_samples_per_circuit'] = 10
    kwargs = dict(config=cfg, circuits=['synthetic_0'], models=['op_device_baseline'],
                  seeds=[17], device='cpu', data_path=path, data_cache=tmp_path/'cache')
    reference = tmp_path/'reference'
    run_experiment(**kwargs, output=reference)
    source = tmp_path/'interrupted'
    original = OPDataContext.batches
    train_calls = 0

    def interrupt(self, split, *args, **kw):
        nonlocal train_calls
        if split == 'train':
            train_calls += 1
            if train_calls == 2:
                raise RuntimeError('simulated interruption after complete epoch')
        yield from original(self, split, *args, **kw)

    with patch.object(OPDataContext, 'batches', interrupt):
        with pytest.raises(RuntimeError, match='simulated interruption'):
            run_experiment(**kwargs, output=source)
    last = list(source.rglob('last.pt'))
    assert len(last) == 1
    assert torch.load(last[0], weights_only=True)['epoch'] == 1
    run_experiment(**kwargs, output=source, resume=True)
    relative = Path('training/seed_17/op_device_baseline')
    before, _ = load_checkpoint(reference/relative/'checkpoint.pt')
    after, _ = load_checkpoint(source/relative/'checkpoint.pt')
    assert state_digest(before) == state_digest(after)
    cost = read(source/relative/'cost.json')
    assert cost['resume']['restored_epoch'] == 1
    assert cost['resume']['optimizer_state_restored']
    manifest = read(source/'data/manifest.json')
    assert sum(len(manifest[k]) for k in ('train','val','test')) == 10
    assert read(source/relative/'report_test.json') == read(reference/relative/'report_test.json')


def test_failed_evaluation_recovers_final_weights_without_optimizer(inputs, tmp_path):
    _, path, cfg = inputs
    kwargs = dict(config=cfg, output=tmp_path/'run', circuits=['synthetic_0','synthetic_1'],
        models=['op_device_lasd_v7'], seeds=[17], device='cpu', mode='multi', data_path=path,
        data_cache=tmp_path/'cache', smoke=True)
    with patch('final_exam.op_test.run.evaluate', side_effect=RuntimeError('evaluation interruption')):
        with pytest.raises(RuntimeError, match='evaluation interruption'):
            run_experiment(**kwargs)
    assert (tmp_path/'run/training/seed_17/op_device_lasd_v7/checkpoint.pt').is_file()
    with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('evaluation recovery retrained')):
        run_experiment(**kwargs, resume=True)
    assert read(tmp_path/'run/run.json')['status'] == 'complete'


def test_independent_config_and_validation(inputs):
    _, _, cfg = inputs
    before = deepcopy(cfg)
    effective = resolve_config(cfg, ['synthetic_0'])
    assert effective['model']['cross_layers'] == 3
    assert effective['model']['encoder_layers']-effective['model']['cross_layers'] == 1
    assert engine.settings(effective)['lr'] == .001
    assert cfg == before
    with pytest.raises(ValueError, match='Unknown OP-test'):
        resolve_config({**cfg,'model':dict(dim=4096)}, ['synthetic_0'])
    with pytest.raises(ValueError, match='all observed'):
        resolve_config({**cfg,'dataset':dict(finetune_label_fraction=.5)}, ['synthetic_0'])
