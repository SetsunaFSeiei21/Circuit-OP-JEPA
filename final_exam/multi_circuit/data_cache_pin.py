"""Immutable, compressed canonical inputs shared by independent campaigns.

The key describes import semantics and source *contents*, not downstream model
settings. A completed cache entry is hard-linked into each campaign so removing
the cache name cannot invalidate an existing experiment. No raw database or
previous campaign artifact is modified. This module needs only the stdlib.
"""
import errno
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from final_exam.common.file_lock_pin import exclusive_lock_pin


FORMAT = 'multi_circuit_canonical_cache_pin_v1'
IMPORT_FILES = ('__init__.py', '__main__.py', 'adapter.py', 'cli.py', 'data.py',
                'sampling.py', 'states.py')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def _file_digest(path):
    """Hash bounded chunks, rejecting files modified while being read."""
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if signature(before) != signature(after):
        raise RuntimeError(f'Source changed while hashing: {path}; retry after data collection stops')
    return dict(sha256=h.hexdigest(), bytes=after.st_size)


def _atomic_json(path, value):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, separators=(',', ':'), allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def source_identity_pin(record, cfg):
    """Content identity; architecture, LR, split seed and training seeds excluded."""
    from device_jepa.sampling import sampling_options
    cap, seed = sampling_options(cfg.get('dataset'))
    circuits = list(cfg['dataset']['train_circuits'])
    if not circuits or len(set(circuits)) != len(circuits):
        raise ValueError('Canonical cache needs distinct nonempty train_circuits')
    if record.get('canonical_data'):
        source = Path(record['canonical_data']).resolve()
        inputs = dict(canonical=_file_digest(source), compressed=source.suffix == '.gz')
    else:
        inputs = {}
        raw = Path(record['raw_root']).resolve()
        for circuit in circuits:
            directory = (raw / circuit).resolve()
            if not directory.is_relative_to(raw) or not directory.is_dir():
                raise ValueError(f'Invalid raw circuit directory: {circuit}')
            database = directory / 'sampling_history.sqlite3'
            if not database.is_file():
                raise ValueError(f'Missing raw source: {database}')
            # The importer reads the database, its WAL when present, metadata,
            # and a root-local .sp netlist with its sole allowed *_params.sp.
            # Extra .sp files conservatively invalidate a cache, never omit an
            # input that could affect how the selected netlist is interpreted.
            paths = {database, *directory.glob('*.sp')}
            for name in ('sampling_history.sqlite3-wal', 'circuit_metadata.json'):
                if (directory / name).exists():
                    paths.add(directory / name)
            if any(not p.resolve().is_relative_to(directory) for p in paths):
                raise ValueError(f'Raw cache source escapes circuit directory: {directory}')
            print(f'Canonical cache: hashing source contents for {circuit}', flush=True)
            inputs[circuit] = {p.name: _file_digest(p) for p in sorted(paths)}
    package = Path(__file__).resolve().parents[2] / 'device_jepa'
    code = {name: _file_digest(package / name)['sha256'] for name in IMPORT_FILES}
    return dict(format=FORMAT, circuits=circuits, sources=inputs, import_code=code,
                sampling=dict(max_samples_per_circuit=cap, sampling_seed=seed),
                op_state=cfg.get('op_state'), max_table_rows=None)


def _build(campaign, record, cfg, destination):
    if record.get('canonical_data'):
        source = Path(record['canonical_data'])
        if source.suffix == '.gz':
            shutil.copyfile(source, destination)
        else:
            # Stream compression of supplied canonical JSON. It is validated
            # by prepare_pin afterwards, exactly like the previous copy path.
            with source.open('rb') as src, gzip.open(destination, 'wb', compresslevel=1) as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    else:
        config = campaign / 'data_pin' / 'import_config_pin.json'
        _atomic_json(config, cfg)
        subprocess.run([sys.executable, '-u', '-m', 'device_jepa', 'import_analog_agent',
            '--input', *[str(Path(record['raw_root']) / c) for c in cfg['dataset']['train_circuits']],
            '--config', str(config), '--output', str(destination), '--max-table-rows', 'none'], check=True)


def _validate_gzip(path):
    # Validate CRC/end-of-stream without loading the canonical object twice.
    with gzip.open(path, 'rb') as stream:
        while stream.read(8 * 1024 * 1024):
            pass


def _link_or_copy(source, target):
    descriptor, name = tempfile.mkstemp(prefix='.data_link_', dir=target.parent)
    os.close(descriptor)
    os.unlink(name)
    try:
        try:
            os.link(source, name)
            mode = 'hardlink'
        except OSError as error:
            if error.errno == errno.EXDEV or getattr(error, 'winerror', None) == 17:
                mode = 'cross_filesystem_copy'
            elif getattr(error, 'winerror', None) in (1, 50, 1142):
                # Unsupported operation or too many links on a Windows volume.
                mode = 'unsupported_link_copy'
            else:
                raise
            print('Canonical cache: hardlink unavailable, storing a compressed campaign copy', flush=True)
            shutil.copyfile(source, name)
        os.replace(name, target)
        return mode
    finally:
        if os.path.exists(name):
            os.unlink(name)


def ensure_canonical_data_pin(campaign, record, cfg, *, builder=None):
    """Return an existing legacy JSON or a validated linked JSON.gz artifact.

    ``builder`` is an optional callable receiving the compressed destination;
    production uses the normal importer. Call under the campaign prepare lock.
    A second cache lock serializes equal imports across different campaigns.
    """
    campaign = Path(campaign)
    destination_dir = campaign / 'data_pin'
    destination_dir.mkdir(parents=True, exist_ok=True)
    legacy = destination_dir / 'data_pin.json'
    if legacy.is_file():
        print('Canonical cache: preserving existing legacy data_pin.json', flush=True)
        return legacy
    identity = source_identity_pin(record, cfg)
    key = _digest(identity)
    storage = record.get('storage', {})
    default_root = campaign.parent.parent / 'cache_pin' / 'data'
    root = Path(storage.get('data_cache_root') or default_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    entry = root / key
    entry.mkdir(exist_ok=True)
    cached = entry / 'data_pin.json.gz'
    ready = entry / 'ready_pin.json'
    target = destination_dir / 'data_pin.json.gz'
    print(f'Canonical cache: waiting for/checking entry {key[:12]}', flush=True)
    with exclusive_lock_pin(entry / 'build_pin.lock'):
        built = False
        if ready.is_file():
            metadata = json.loads(ready.read_text(encoding='utf-8'))
            if metadata.get('identity') != identity:
                raise ValueError(f'Canonical cache identity mismatch: {entry}')
            if not cached.is_file() or _file_digest(cached) != metadata.get('artifact'):
                raise ValueError(f'Canonical cache is missing/corrupt: {entry}')
            print(f'Canonical cache: reusing compressed data {key[:12]}', flush=True)
        else:
            # Only unfinished products in this locked cache entry are removed.
            for stale in entry.glob('.build_*.json.gz'):
                stale.unlink()
            descriptor, temporary = tempfile.mkstemp(prefix='.build_', suffix='.json.gz', dir=entry)
            os.close(descriptor)
            temporary = Path(temporary)
            try:
                print(f'Canonical cache: importing directly to gzip {key[:12]}', flush=True)
                if builder is None:
                    _build(campaign, record, cfg, temporary)
                else:
                    builder(temporary)
                _validate_gzip(temporary)
                if source_identity_pin(record, cfg) != identity:
                    raise RuntimeError('Raw/canonical source changed during import; cache was not published')
                artifact = _file_digest(temporary)
                # Windows _commit needs write access, and its read-only flag
                # prevents even unlinking a completed cache entry.
                with temporary.open('r+b') as stream:
                    os.fsync(stream.fileno())
                if os.name != 'nt':
                    temporary.chmod(0o444)
                temporary.replace(cached)
                metadata = dict(format=FORMAT, key=key, identity=identity, artifact=artifact)
                _atomic_json(ready, metadata)
                built = True
            finally:
                if temporary.exists():
                    temporary.unlink()
        # Source hashes were checked before the lock; a different campaign may
        # have spent hours building while this process waited. Revalidate even
        # on cache hit before attaching the old source contents to a new run.
        if not built and source_identity_pin(record, cfg) != identity:
            raise RuntimeError('Raw/canonical source changed while waiting for cache; retry preparation')
        if target.exists():
            if _file_digest(target) != metadata['artifact']:
                raise ValueError('Existing campaign data_pin.json.gz differs from requested cache')
            mode = 'hardlink' if os.path.samefile(target, cached) else 'existing_compressed_copy'
        else:
            mode = _link_or_copy(cached, target)
        _atomic_json(destination_dir / 'data_cache_pin.json', dict(
            format=FORMAT, key=key, cache_entry=str(entry), artifact=metadata['artifact'],
            mode=mode, data_file=target.name, sources=identity['sources']))
    return target
