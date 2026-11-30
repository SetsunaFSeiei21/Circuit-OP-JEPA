"""OP-only cohorts, device order, host storage and train-only preprocessing."""
import copy
from unittest.mock import patch

import pytest
import torch

from device_jepa.data import build_manifest, synthetic_dataset
from device_jepa.resident import normalize
from final_exam.op_test.data import OPDataContext


@pytest.fixture
def inputs():
    torch.set_num_threads(1)
    data = synthetic_dataset(15)
    data['samples'] = [row for row in data['samples']
                       if row['circuit_id'] in ('synthetic_0', 'synthetic_1')]
    for row in data['samples']:
        row['performance'] = {}
        row['devices'].reverse()  # Input ordering must not become tensor ordering.
    cfg = dict(model=dict(max_devices=32), normalization=dict(weighting='equal_circuit'),
               dataset=dict(train_circuits=['synthetic_0', 'synthetic_1'], ood_circuits=[],
                            split_ratios=[.6, .2, .2], split_seed=17))
    manifest = build_manifest(data, config=cfg['dataset'])
    return data, manifest, cfg


def test_no_performance_labels_and_one_manifest_verification(inputs, tmp_path):
    import device_jepa.data as data_module
    data, manifest, cfg = inputs
    with patch.object(data_module, 'verify_manifest', wraps=data_module.verify_manifest) as verify:
        ctx = OPDataContext(data, manifest, cfg, 'cpu', tmp_path)
    assert verify.call_count == 1
    assert 'performance' not in ctx.prep
    assert ctx.prep['fitted_sample_ids'] == sorted(manifest['train'])
    assert (tmp_path/'cohort.json').is_file()
    assert (tmp_path/'preprocessing.json').is_file()
    assert set(ctx.rows) == {'train', 'val', 'test', 'ood'}
    assert not ctx.rows['ood']
    assert list(ctx.batches('ood', 4)) == []
    batch = next(ctx.batches('train', 4))
    assert 'op' in batch and 'op_mask' in batch
    assert not any('performance' in name or name.startswith('owner_') for name in batch)
    assert ctx.storage_device.type == 'cpu'
    cache = ctx.cache('train')
    assert all(tensor.device.type == 'cpu' for tensor in cache.tables.values())


def test_all_samples_once_seeded_order_and_device_metadata(inputs, tmp_path):
    data, manifest, cfg = inputs
    ctx = OPDataContext(data, manifest, cfg, 'cpu', tmp_path)
    rows = {row['sample_id']: row for row in data['samples']}
    first = list(ctx.batches('train', 3, seed=71))
    second = list(ctx.batches('train', 3, seed=71))
    other = list(ctx.batches('train', 3, seed=72))
    flatten = lambda batches: [sid for batch in batches for sid in batch['_sample_ids']]
    assert flatten(first) == flatten(second)
    assert flatten(first) != flatten(other)
    assert sorted(flatten(first)) == manifest['train']
    names = ctx.prep['feature_spec']['op_names']
    for batch in first:
        assert len(set(batch['_circuit_ids'])) == 1
        for bi, sid in enumerate(batch['_sample_ids']):
            row = rows[sid]
            devices = sorted(row['devices'], key=lambda device: device['device_id'])
            assert batch['_device_ids'][bi] == [device['device_id'] for device in devices]
            assert batch['_circuit_ids'][bi] == row['circuit_id']
            for ni, device in enumerate(devices):
                if device['device_type'] == 'resistor':
                    assert not batch['op_target_mask'][bi, ni]
                    assert not batch['op_mask'][bi, ni].any()
                    continue
                values = torch.tensor([[device['op'].get(name) or 0. for name in names]],
                                      dtype=torch.float64)
                observed = torch.tensor([[device['op'].get(name) is not None for name in names]])
                expected = normalize(values, observed, ctx.prep['op'], names)[0]
                torch.testing.assert_close(batch['op'][bi, ni], expected)
                torch.testing.assert_close(batch['op_mask'][bi, ni], observed[0])


def test_heterogeneous_cache_padding_and_design_only_batches(inputs, tmp_path):
    data, manifest, cfg = inputs
    ctx = OPDataContext(data, manifest, cfg, 'cpu', tmp_path)
    cache = ctx.cache('train')
    _, batch = next(cache.batches(len(cache.rows), metadata=True))
    lengths = [len(ids) for ids in batch['device_ids']]
    assert min(lengths) < max(lengths)
    for row, length in enumerate(lengths):
        assert not batch['device_mask'][row, length:].any()
        assert not batch['op_mask'][row, length:].any()
        assert not batch['op'][row, length:].any()
    without_op = next(ctx.batches('test', 4, op=False))
    assert 'parameters' in without_op
    assert 'op' not in without_op and 'op_mask' not in without_op


def test_statistics_never_read_heldout_op_values(inputs, tmp_path):
    data, manifest, cfg = inputs
    original = OPDataContext(data, manifest, cfg, 'cpu', tmp_path/'original')
    changed = copy.deepcopy(data)
    heldout = set(manifest['val'] + manifest['test'])
    for row in changed['samples']:
        if row['sample_id'] in heldout:
            for device in row['devices']:
                device['op']['vds'] = 9e12
                device['op']['id'] = 5e10
    new_manifest = build_manifest(changed, config=cfg['dataset'])
    assert new_manifest['train'] == manifest['train']
    updated = OPDataContext(changed, new_manifest, cfg, 'cpu', tmp_path/'changed')
    assert original.prep['op'] == updated.prep['op']
    assert original.prep['parameters'] == updated.prep['parameters']


def test_untrained_fields_are_removed_before_float32_cast(inputs, tmp_path):
    data, manifest, cfg = inputs
    train = set(manifest['train'])
    for row in data['samples']:
        for device in row['devices']:
            device['op']['vds'] = None if row['sample_id'] in train else 1e300
    manifest = build_manifest(data, config=cfg['dataset'])
    ctx = OPDataContext(data, manifest, cfg, 'cpu', tmp_path)
    field = ctx.prep['feature_spec']['op_names'].index('vds')
    assert ctx.prep['op']['count'][field] == 0
    for batch in ctx.batches('test', 4):
        assert torch.isfinite(batch['op']).all()
        assert not batch['op_mask'][..., field].any()
        assert not batch['op'][..., field].any()


def test_resume_reuses_statistics_and_rejects_changed_inputs(inputs, tmp_path):
    data, manifest, cfg = inputs
    fresh = OPDataContext(data, manifest, cfg, 'cpu', tmp_path/'fresh')
    with patch('final_exam.op_test.data.fit_preprocessor', side_effect=AssertionError('refitted')):
        resumed = OPDataContext(data, manifest, cfg, 'cpu', tmp_path/'resumed', preprocessing=fresh.prep)
    assert resumed.prep == fresh.prep
    for name in ('op', 'parameters', 'device_mask', 'adjacency'):
        torch.testing.assert_close(next(fresh.batches('train', 4))[name],
                                   next(resumed.batches('train', 4))[name], atol=0, rtol=0)
    altered_prep = copy.deepcopy(fresh.prep)
    altered_prep['op']['mean'][0] += 1
    with pytest.raises(ValueError, match='integrity'):
        OPDataContext(data, manifest, cfg, 'cpu', tmp_path/'bad_prep', preprocessing=altered_prep)
    altered_cfg = copy.deepcopy(cfg)
    altered_cfg['normalization']['weighting'] = 'observation'
    with pytest.raises(ValueError, match='normalization'):
        OPDataContext(data, manifest, altered_cfg, 'cpu', tmp_path/'bad_cfg', preprocessing=fresh.prep)
    altered_manifest = build_manifest(data, config={**cfg['dataset'], 'split_seed': 19})
    with pytest.raises(ValueError, match='cohort'):
        OPDataContext(data, altered_manifest, cfg, 'cpu', tmp_path/'bad_cohort', preprocessing=fresh.prep)


def test_device_limit_and_empty_training_op_fail_explicitly(inputs, tmp_path):
    data, manifest, cfg = inputs
    with pytest.raises(ValueError, match='no truncation'):
        OPDataContext(data, manifest, {**cfg, 'model': {'max_devices': 3}}, 'cpu', tmp_path/'small')
    for row in data['samples']:
        for device in row['devices']:
            device['op'] = {}
    manifest = build_manifest(data, config=cfg['dataset'])
    with pytest.raises(ValueError, match='No observed training OP'):
        OPDataContext(data, manifest, cfg, 'cpu', tmp_path/'empty')
