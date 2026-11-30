"""Train-only OP normalization and CPU-resident original-device minibatches.

The data contract is deliberately independent of performance labels and pin
expansion. Only a minibatch is copied to the training device; the numerical
tables for the complete cohort stay on the host.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch

from device_jepa.data import (
    _preprocessing_config, fit_preprocessor, verify_manifest,
)
from device_jepa.resident import ResidentDataset, _topology_key, require_device
from experiments.op_transfer.resume import atomic_json


_SPLITS = ('train', 'val', 'test', 'ood')
_INTEGRITY_KEY = 'op_test_data_integrity'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _integrity(preprocessing, manifest):
    payload = {key: value for key, value in preprocessing.items() if key != _INTEGRITY_KEY}
    return dict(version=1, dataset_fingerprint=manifest['dataset_fingerprint'],
                cohort_digest=_digest({key: manifest[key] for key in _SPLITS}),
                preprocessing_digest=_digest(payload))


def _validate_preprocessing(preprocessing, dataset, manifest, normalization):
    """Validate the saved artifact without fitting statistics a second time."""
    if not isinstance(preprocessing, dict):
        raise ValueError('Saved OP preprocessing must be an object')
    if preprocessing.get(_INTEGRITY_KEY) != _integrity(preprocessing, manifest):
        raise ValueError('Saved OP preprocessing integrity/cohort does not match this run')
    train_ids = sorted(manifest['train'])
    if (preprocessing.get('fitted_sample_ids') != train_ids
            or any(preprocessing.get('fit_ids', {}).get(key) != train_ids for key in
                   ('parameters', 'op', 'vocabulary', 'model_vocabulary', 'port_role_vocabulary'))):
        raise ValueError('Saved OP preprocessing must be fitted on exactly the training cohort')
    raw_spec = dataset['feature_spec']
    normalized = _preprocessing_config(normalization, raw_spec)
    expected_spec = {**raw_spec, 'op_names': normalized['op_fields']}
    if (preprocessing.get('raw_feature_spec') != raw_spec
            or preprocessing.get('feature_spec') != expected_spec
            or preprocessing.get('normalization_config') != normalized
            or preprocessing.get('transform_config') != normalized):
        raise ValueError('Saved OP preprocessing schema/normalization settings changed')
    if 'performance' in preprocessing or 'performance_fitted_sample_ids' in preprocessing:
        raise ValueError('OP-only preprocessing must not contain fitted performance transforms')
    for collection, field_key in (('parameters', 'parameter_names'), ('op', 'op_names')):
        statistics = preprocessing.get(collection, {})
        size = len(expected_spec[field_key])
        for key in ('mean', 'std', 'count', 'kind', 'asinh_scale', 'circuit_count'):
            if not isinstance(statistics.get(key), list) or len(statistics[key]) != size:
                raise ValueError(f'Saved OP preprocessing has invalid {collection}.{key}')
        for key in ('mean', 'std', 'asinh_scale'):
            if any(type(value) not in (int, float) or not math.isfinite(value)
                   or (key != 'mean' and value <= 0) for value in statistics[key]):
                raise ValueError(f'Saved OP preprocessing has invalid {collection}.{key}')
        if any(type(value) is not int or value < 0 for value in statistics['count']):
            raise ValueError(f'Saved OP preprocessing has invalid {collection}.count')


class OPDataContext:
    """The small context interface used by ``op_transfer.engine.fit_stage``.

    ``op=True`` includes OP labels; it never changes model input construction.
    The OP models apply the existing design-only input whitelist themselves.
    """

    def __init__(self, dataset, manifest, config, device, output, *, preprocessing=None):
        self.device = require_device(device)
        self.storage_device = torch.device('cpu')
        self.config, self.output = config, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.full_manifest = self.selection = copy.deepcopy(manifest)
        self.max_tokens = config['model']['max_devices']
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError('OP max_devices must be a positive integer')
        if preprocessing is None:
            # fit_preprocessor verifies the complete manifest once internally.
            # Subsequent split lookups below do not repeatedly hash the dataset.
            print('OP: fitting device input/OP transforms on ID train only', flush=True)
            self.prep = fit_preprocessor(dataset, manifest, include_performance=False,
                config=config.get('normalization'), statistics_device=self.storage_device)
            self.prep['op_state_features'] = []
            self.prep[_INTEGRITY_KEY] = _integrity(self.prep, manifest)
        else:
            verify_manifest(dataset, manifest)
            _validate_preprocessing(preprocessing, dataset, manifest, config.get('normalization'))
            self.prep = copy.deepcopy(preprocessing)
            print('OP resume: reusing saved training-only normalization and vocabulary', flush=True)
        lookup = {row['sample_id']: row for row in dataset['samples']}
        self.rows, self.groups, self.caches = {}, {}, {}
        for split in _SPLITS:
            self.rows[split] = sorted((lookup[sid] for sid in manifest[split]),
                key=lambda row: hashlib.sha256(
                    f"{manifest['split_seed']}:{row['sample_id']}".encode()).hexdigest())
            groups = defaultdict(list)
            for index, row in enumerate(self.rows[split]):
                devices = sorted(row['devices'], key=lambda item: item['device_id'])
                if len(devices) > self.max_tokens:
                    raise ValueError(f"{row['sample_id']}: {len(devices)} device tokens exceed "
                                     f'max_devices={self.max_tokens}; no truncation is allowed')
                groups[(row['circuit_id'], _topology_key(row, devices))].append(index)
            self.groups[split] = dict(groups)
        if not self.rows['train'] or not self.rows['val']:
            raise ValueError('OP training requires nonempty train and validation cohorts')
        if not any(self.prep['op']['count']):
            raise ValueError('No observed training OP field is available for prediction')
        atomic_json(self.output/'cohort.json', {key: manifest[key] for key in
                    (*_SPLITS, 'labeled_train')})
        atomic_json(self.output/'preprocessing.json', self.prep)

    def cache(self, split, op=True):
        if split not in _SPLITS:
            raise ValueError(f'Unknown OP split: {split}')
        key = (split, bool(op))
        if key not in self.caches:
            rows = self.rows[split]
            if not rows:
                return None
            if op:
                supported = {name for name, count in zip(self.prep['feature_spec']['op_names'],
                                                         self.prep['op']['count']) if count > 0}
                if len(supported) != len(self.prep['feature_spec']['op_names']):
                    # Exclude unsupported held-out fields before any transform
                    # or float32 cast, including finite values such as 1e300.
                    rows = [{**row, 'devices': [{**item, 'op': {
                        name: value for name, value in item.get('op', {}).items()
                        if name in supported}} for item in row['devices']]} for row in rows]
            self.caches[key] = ResidentDataset(rows, self.prep, self.storage_device,
                include_op=op, include_performance=False, max_tokens=self.max_tokens,
                label=f'OP {split} (CPU device tables)')
        return self.caches[key]

    def batches(self, split, batch_size, seed=None, op=True, repeated=False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        cache = self.cache(split, op)
        if cache is None:
            return
        chunks, rng = [], random.Random(seed)
        for source_indices in self.groups[split].values():
            indices = list(source_indices)
            if seed is not None:
                rng.shuffle(indices)
            parts = [indices[i:i+batch_size] for i in range(0, len(indices), batch_size)]
            if repeated and len(parts) > 1 and len(parts[-1]) == 1:
                parts[-2].extend(parts.pop())
            chunks.extend(parts)
        if seed is not None:
            rng.shuffle(chunks)
        for indices in chunks:
            batch_indices, batch = next(cache.batches(len(indices), indices=indices, metadata=True))
            sample_ids = batch.pop('sample_ids')
            device_ids = batch.pop('device_ids')
            batch = {key: value.to(self.device) if torch.is_tensor(value) else value
                     for key, value in batch.items()}
            batch.update(_indices=batch_indices.to(self.device), _sample_ids=sample_ids,
                         _circuit_ids=[self.rows[split][i]['circuit_id'] for i in indices],
                         _device_ids=device_ids)
            yield batch
