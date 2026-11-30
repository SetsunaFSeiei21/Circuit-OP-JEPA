"""Temporary XGBoost inputs stay bounded without changing training or replay."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import xgboost as xgb

from device_jepa.data import build_manifest
from experiments.op_transfer.engine import settings
from final_exam.multi_circuit.context_pin import MultiCircuitContextPin
from final_exam.multi_circuit.tests.test_joint_pin import joint
from final_exam.multi_circuit import tree_pin


@pytest.fixture
def context(joint):
    data, config, root, _ = joint
    config['final_exam_pin']['xgboost'].update(num_boost_round=4, max_depth=2)
    manifest = build_manifest(data, config=config['dataset'])
    output = root / 'context_pin'
    output.mkdir()
    ctx = MultiCircuitContextPin(data, manifest, config, 'cpu', {}, output)
    options = settings(config)
    options.update(batch_size=8, torch_threads=1, patience=2)
    return ctx, config, options, root


def test_tables_preserve_values_and_close_on_exit(context, monkeypatch):
    ctx, _, options, root = context
    scratch = root / 'scratch_pin'
    monkeypatch.setenv('JEPA_XGBOOST_TMPDIR', str(scratch))
    with tree_pin._temporary_tables_pin(root / 'model_pin') as (temporary, mappings):
        estimate = tree_pin._table_budget_pin(ctx, temporary)
        tables = tree_pin.collect_pin(ctx, 'train', temporary, options['batch_size'], mapped_arrays=mappings)
        expected_x, expected_y, expected_mask = [], [], []
        for batch in ctx.batches('train', options['batch_size']):
            expected_x.append(tree_pin.features_pin(batch, ctx.prep, ctx.config['model']['max_devices']).numpy())
            expected_y.append(batch['performance'].numpy())
            expected_mask.append(batch['performance_mask'].numpy())
        for actual, expected in zip(tables[:3], (expected_x, expected_y, expected_mask)):
            # Training historically stores both X and Y as float32, including
            # the normalized targets produced in float64 by the data context.
            np.testing.assert_array_equal(actual, np.concatenate(expected).astype(actual.dtype))
        assert sum(path.stat().st_size for path in temporary.glob('*.npy')) < estimate
        assert all(not array._mmap.closed for array in mappings)
    assert all(array._mmap.closed for array in mappings)
    assert not temporary.exists()
    assert not list(scratch.iterdir())


def test_repeated_fits_and_replay_need_no_tables(context, monkeypatch):
    ctx, config, options, root = context
    scratch = root / 'scratch_pin'
    scratch.mkdir()
    marker = scratch / 'unrelated.npy'
    marker.write_bytes(b'leave unrelated files untouched')
    monkeypatch.setenv('JEPA_XGBOOST_TMPDIR', str(scratch))
    predictions = []
    for attempt in ('trial_one_pin', 'trial_two_pin'):
        destination = root / attempt
        model, _ = tree_pin.fit_xgboost_joint_pin(ctx, config, options, 17, destination)
        restored, metadata = tree_pin.load_xgboost_joint_pin(destination / 'checkpoint_pin.json')
        outputs = []
        for batch in ctx.batches('val', options['batch_size']):
            torch.testing.assert_close(model(batch), restored(batch), rtol=0, atol=0)
            outputs.append(restored(batch))
        predictions.append(torch.cat(outputs))
        assert metadata['format'] == 'multi_circuit_xgboost_pin_v1'
        assert list(destination.glob('metric_*_pin.ubj'))
        assert not list(destination.rglob('*.npy'))
        assert list(scratch.iterdir()) == [marker]
    torch.testing.assert_close(*predictions, rtol=0, atol=0)


@pytest.mark.parametrize('failure', ['allocation', 'collection', 'training', 'checkpoint'])
def test_failures_close_all_mappings_and_remove_only_owned_directory(context, monkeypatch, failure):
    ctx, config, options, root = context
    scratch = root / 'scratch_pin'
    scratch.mkdir()
    marker = scratch / 'unrelated.npy'
    marker.write_bytes(b'keep')
    monkeypatch.setenv('JEPA_XGBOOST_TMPDIR', str(scratch))
    owners = []
    original_open = np.lib.format.open_memmap

    def tracked_open(*args, **kwargs):
        if failure == 'allocation' and len(owners) == 2:
            raise OSError('injected allocation failure')
        array = original_open(*args, **kwargs)
        owners.append(array)
        return array

    monkeypatch.setattr(np.lib.format, 'open_memmap', tracked_open)
    if failure == 'collection':
        original_batches = ctx.batches

        def batches(split, *args, **kwargs):
            iterator = original_batches(split, *args, **kwargs)
            if split == 'val':
                yield next(iterator)
                raise OSError('injected collection failure')
            yield from iterator

        monkeypatch.setattr(ctx, 'batches', batches)
    elif failure == 'training':
        def fail_train(*args, **kwargs):
            raise OSError('injected training failure')
        monkeypatch.setattr(xgb, 'train', fail_train)
    elif failure == 'checkpoint':
        def fail_write(*args, **kwargs):
            raise OSError('injected checkpoint failure')
        monkeypatch.setattr(tree_pin, 'atomic_json', fail_write)

    with pytest.raises(OSError, match='injected'):
        tree_pin.fit_xgboost_joint_pin(ctx, config, options, 17, root / 'failed_pin')
    assert owners
    assert all(array._mmap.closed for array in owners)
    assert list(scratch.iterdir()) == [marker]
    assert not list((root / 'failed_pin').rglob('*.npy'))


def test_budget_failure_happens_before_allocation(context, monkeypatch):
    ctx, config, options, root = context
    monkeypatch.delenv('JEPA_XGBOOST_TMPDIR', raising=False)
    monkeypatch.setattr(tree_pin.shutil, 'disk_usage', lambda path: SimpleNamespace(free=1))

    def fail_allocate(*args, **kwargs):
        raise AssertionError('must check capacity before creating a memmap')

    monkeypatch.setattr(np.lib.format, 'open_memmap', fail_allocate)
    destination = root / 'no_space_pin'
    with pytest.raises(OSError, match='JEPA_XGBOOST_TMPDIR'):
        tree_pin.fit_xgboost_joint_pin(ctx, config, options, 17, destination)
    assert not list(destination.iterdir())
