"""Compressed canonical input sharing without changing sample identity."""
import copy
import errno
import gzip
import json
import os
from pathlib import Path
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from device_jepa.cli import _write
from device_jepa.data import load_dataset, synthetic_dataset, dataset_fingerprint
from final_exam.multi_circuit.data_cache_pin import (
    ensure_canonical_data_pin, source_identity_pin, _link_or_copy,
)


def setup(tmp_path):
    source = tmp_path / 'source.json'
    dataset = synthetic_dataset(6)
    _write(source, dataset)
    cfg = dict(dataset=dict(train_circuits=['synthetic_0', 'synthetic_1'],
                            max_samples_per_circuit=None, sampling_seed=17))
    record = dict(canonical_data=str(source), raw_root=str(tmp_path / 'raw'), storage={})
    return source, dataset, cfg, record


def campaign(tmp_path, name):
    return tmp_path / 'multi_circuit' / 'results_pin' / name


def test_gzip_dataset_roundtrip_preserves_values_sampling_and_fingerprint(tmp_path):
    source, data, cfg, record = setup(tmp_path)
    target = tmp_path / 'data.json.gz'
    _write(target, data)
    plain = load_dataset(source)
    compressed = load_dataset(target)
    assert plain == compressed
    assert dataset_fingerprint(plain) == dataset_fingerprint(compressed)
    with gzip.open(target, 'rt') as stream:
        assert '\n  ' not in stream.read()
    sampled = dict(max_samples_per_circuit=3, sampling_seed=29)
    assert load_dataset(source, sampling_config=sampled) == load_dataset(target, sampling_config=sampled)
    assert target.stat().st_size < source.stat().st_size / 3


def test_real_raw_import_writes_only_compressed_selected_data(tmp_path):
    from tests.test_adapter import fixture
    from device_jepa.adapter import adapt_analog_agent, combine_datasets
    from device_jepa.states import apply_op_states
    raw = tmp_path / 'raw'
    names = ['TinyA', 'TinyB']
    for name in names:
        directory = raw / name
        directory.mkdir(parents=True)
        fixture(directory, circuit=name)
    cfg = dict(dataset=dict(train_circuits=names, max_samples_per_circuit=2, sampling_seed=29),
               op_state=dict(mode='preserve_only'))
    record = dict(canonical_data=None, raw_root=str(raw), storage={})
    output = campaign(tmp_path, 'import')
    target = ensure_canonical_data_pin(output, record, cfg)
    observed = load_dataset(target, sampling_config=cfg['dataset'])
    expected = apply_op_states(combine_datasets([
        adapt_analog_agent(raw / name, max_samples_per_circuit=2, sampling_seed=29)
        for name in names]), cfg['op_state'])
    assert len(observed['samples']) == 4
    assert observed == expected
    assert not list(output.rglob('data_pin.json'))
    assert not list((output.parent.parent / 'cache_pin').rglob('.build_*.json.gz'))


def test_two_campaigns_share_one_compressed_inode_and_survive_cache_removal(tmp_path):
    source, data, cfg, record = setup(tmp_path)
    first = ensure_canonical_data_pin(campaign(tmp_path, 'first'), record, cfg)
    second_cfg = copy.deepcopy(cfg)
    second_cfg.update(model=dict(dim=512), op_transfer=dict(lr=.001))
    second_cfg['dataset']['split_seed'] = 29
    second = ensure_canonical_data_pin(campaign(tmp_path, 'second'), record, second_cfg,
                                       builder=lambda _: pytest.fail('reimported unchanged source'))
    assert first.suffix == '.gz' and not first.with_suffix('').exists()
    assert os.path.samefile(first, second)
    audit = json.loads((first.parent / 'data_cache_pin.json').read_text())
    assert audit['mode'] == 'hardlink'
    assert first.stat().st_nlink == 3
    shutil.rmtree(Path(audit['cache_entry']).parent)
    assert load_dataset(first) == load_dataset(second) == data


def test_windows_volume_without_hardlinks_copies_data(tmp_path):
    source, target = tmp_path / '源', tmp_path / '本地'
    source.write_bytes(b'compressed')
    error = OSError(errno.EINVAL, 'unsupported')
    error.winerror = 50
    with patch('os.link', side_effect=error):
        assert _link_or_copy(source, target) == 'unsupported_link_copy'
    assert target.read_bytes() == source.read_bytes()
    assert not list(tmp_path.glob('.data_link_*'))


def test_raw_content_sampling_order_and_import_code_invalidate_cache_key(tmp_path):
    _, _, cfg, record = setup(tmp_path)
    record['canonical_data'] = None
    for circuit in cfg['dataset']['train_circuits']:
        root = Path(record['raw_root']) / circuit
        root.mkdir(parents=True)
        (root / 'sampling_history.sqlite3').write_bytes(b'database contents')
        (root / (circuit + '.sp')).write_text('W=1\n')
        (root / 'circuit_metadata.json').write_text('{}')
    original = source_identity_pin(record, cfg)
    changed = copy.deepcopy(cfg)
    changed['dataset']['sampling_seed'] = 43
    assert original != source_identity_pin(record, changed)
    changed = copy.deepcopy(cfg)
    changed['dataset']['max_samples_per_circuit'] = 3
    assert original != source_identity_pin(record, changed)
    changed = copy.deepcopy(cfg)
    changed['dataset']['train_circuits'].reverse()
    assert original != source_identity_pin(record, changed)
    netlist = Path(record['raw_root']) / 'synthetic_0' / 'synthetic_0.sp'
    stamp = netlist.stat()
    netlist.write_text('W=2\n')
    os.utime(netlist, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert original != source_identity_pin(record, cfg)  # same size/mtime, different content
    assert original['import_code']['adapter.py']


def test_interrupted_build_is_not_published_and_can_be_retried(tmp_path):
    _, data, cfg, record = setup(tmp_path)
    output = campaign(tmp_path, 'broken')
    def broken(path):
        path.write_bytes(b'partial')
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError, match='interrupted'):
        ensure_canonical_data_pin(output, record, cfg, builder=broken)
    cache = output.parent.parent / 'cache_pin'
    assert not list(cache.rglob('ready_pin.json'))
    assert not list(cache.rglob('.build_*.json.gz'))
    target = ensure_canonical_data_pin(output, record, cfg, builder=lambda p: _write(p, data))
    assert load_dataset(target) == data


def test_source_mutation_during_build_cannot_publish_old_identity(tmp_path):
    source, data, cfg, record = setup(tmp_path)
    output = campaign(tmp_path, 'mutation')
    def mutate(path):
        _write(path, data)
        with source.open('a') as stream:
            stream.write(' ')
    with pytest.raises(RuntimeError, match='changed during import'):
        ensure_canonical_data_pin(output, record, cfg, builder=mutate)
    assert not list((output.parent.parent / 'cache_pin').rglob('ready_pin.json'))
    assert not (output / 'data_pin/data_pin.json.gz').exists()


def test_concurrent_campaigns_build_once(tmp_path):
    _, data, cfg, record = setup(tmp_path)
    count = []
    guard = threading.Lock()
    def build(path):
        with guard:
            count.append(path)
        _write(path, data)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(ensure_canonical_data_pin, campaign(tmp_path, name), record, cfg,
                               builder=build) for name in ('a', 'b')]
        targets = [f.result(timeout=20) for f in futures]
    assert len(count) == 1
    assert os.path.samefile(*targets)


def test_cross_filesystem_fallback_is_explicit_and_only_for_exdev(tmp_path):
    source = tmp_path / 'cache.json.gz'
    source.write_bytes(b'bytes')
    target = tmp_path / 'campaign.json.gz'
    with patch('final_exam.multi_circuit.data_cache_pin.os.link', side_effect=OSError(errno.EXDEV, 'mounts')):
        assert _link_or_copy(source, target) == 'cross_filesystem_copy'
    assert target.read_bytes() == source.read_bytes()
    target.unlink()
    with patch('final_exam.multi_circuit.data_cache_pin.os.link', side_effect=PermissionError(errno.EACCES, 'denied')):
        with pytest.raises(PermissionError):
            _link_or_copy(source, target)
    assert not target.exists()


def test_legacy_campaign_data_is_preserved_without_requiring_raw_sources(tmp_path):
    _, data, cfg, record = setup(tmp_path)
    output = campaign(tmp_path, 'legacy')
    target = output / 'data_pin/data_pin.json'
    _write(target, data)
    record['canonical_data'] = '/unavailable/source.json'
    assert ensure_canonical_data_pin(output, record, cfg) == target
    assert not (output / 'data_pin/data_pin.json.gz').exists()


def test_corrupt_cache_and_truncated_gzip_are_rejected(tmp_path):
    _, _, cfg, record = setup(tmp_path)
    output = campaign(tmp_path, 'truncated')
    def broken(path):
        path.write_bytes(gzip.compress(b'{}')[:-3])
    with pytest.raises(EOFError):
        ensure_canonical_data_pin(output, record, cfg, builder=broken)
    target = ensure_canonical_data_pin(output, record, cfg)
    target.chmod(0o644)
    target.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='missing/corrupt'):
        ensure_canonical_data_pin(campaign(tmp_path, 'other'), record, cfg)
