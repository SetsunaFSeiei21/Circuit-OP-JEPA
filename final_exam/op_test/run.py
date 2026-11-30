"""Fixed-budget OP-only training with shared data and epoch-boundary recovery."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import torch

from device_jepa.data import build_manifest, load_dataset
from device_jepa.training import seed_everything, state_digest
from experiments.op_transfer import engine
from experiments.op_transfer.models import fit_op_support
from experiments.op_transfer.resume import atomic_json
from final_exam.logging_utils import log_to
from final_exam.multi_circuit.data_cache_pin import ensure_canonical_data_pin
from .config import resolve_config
from .data import OPDataContext
from .evaluate import evaluate
from .models import MODEL_NAMES, build_model
from .report_log import print_report
from .summarize import summarize


FORMAT = 'device_op_test_v1'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


@contextmanager
def run_lock(output):
    with (output / 'run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process owns OP run: {output}') from None
        yield


def _source_identity(output):
    launch = output / 'launch.json'
    if launch.is_file():
        return read_json(launch)['source_digest']
    # Direct CLI runs get a conservative source identity too, even outside Git.
    root = Path(__file__).resolve().parents[1]
    paths = [*root.joinpath('op_test').glob('*.py'), *root.joinpath('models').glob('*.py'),
             root / 'lasd_moe_registry_pin.py',
             *root.parent.joinpath('device_jepa').glob('*.py'),
             *root.parent.joinpath('experiments/op_transfer').glob('*.py')]
    return digest({str(path.relative_to(root.parent)): file_digest(path) for path in sorted(paths)})


def _publish_checkpoint(source, target):
    """One physical best checkpoint; the temporary stage link is later removed."""
    temporary = target.with_name('.checkpoint.pt.tmp')
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
    except OSError:
        shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def load_checkpoint(path, device='cpu'):
    """Rebuild a deployable design-input OP model from its standalone checkpoint."""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    metadata = payload.get('stage_metadata', {})
    if metadata.get('format') != FORMAT or not payload.get('complete'):
        raise ValueError('Not a completed OP-test checkpoint')
    model = build_model(metadata['model'], metadata['model_config'], payload['preprocessing'],
                        metadata['support'], metadata['lasd_config'])
    if model.architecture_contract != metadata['architecture']:
        raise ValueError('OP checkpoint architecture differs from current implementation')
    model.load_state_dict(payload['state_dict'], strict=True)
    if state_digest(model) != payload['cost']['selected_state_digest']:
        raise ValueError('OP checkpoint weight digest mismatch')
    return model.to(device).eval(), payload


def _prepare(config, output, device, *, raw_root, data_path, data_cache, resume):
    directory = output / 'data'
    directory.mkdir(exist_ok=True)
    ready_path = directory / 'ready.json'
    if ready_path.is_file():
        ready = read_json(ready_path)
        if ready['config_digest'] != digest(config):
            raise ValueError('Prepared OP configuration changed; start a new run')
        for name, expected in ready['artifacts'].items():
            if file_digest(directory / name) != expected:
                raise ValueError(f'Prepared OP artifact changed: {name}')
        canonical = output / ready['canonical_data']
        if file_digest(canonical) != ready['canonical_sha256']:
            raise ValueError('Saved canonical OP data changed')
        dataset = load_dataset(canonical, sampling_config=config['dataset'])
        manifest = read_json(directory / 'manifest.json')
        ctx = OPDataContext(dataset, manifest, config, device, directory,
                            preprocessing=read_json(directory / 'preprocessing.json'))
        support = read_json(directory / 'support.json')
        if support['fit_sample_ids'] != sorted(ctx.selection['train']):
            raise ValueError('Saved OP support was not fitted on this training cohort')
        return ctx, support, manifest
    if resume and (directory / 'manifest.json').exists():
        print('Recovering interrupted data preparation from the immutable canonical cache', flush=True)
    if data_path is None and raw_root is None:
        raise ValueError('Supply --raw-root or --data to prepare OP samples')
    record = dict(raw_root=str(Path(raw_root).resolve()) if raw_root else '',
                  canonical_data=str(Path(data_path).resolve()) if data_path else None,
                  storage=dict(data_cache_root=str(data_cache)))
    canonical = ensure_canonical_data_pin(output, record, config)
    dataset = load_dataset(canonical, sampling_config=config['dataset'])
    circuits = config['dataset']['train_circuits']
    if {row['circuit_id'] for row in dataset['samples']} != set(circuits):
        raise ValueError('Canonical data must contain exactly the requested circuits')
    manifest = build_manifest(dataset, config=config['dataset'])
    lookup = {row['sample_id']: row for row in dataset['samples']}
    for split in ('train', 'val', 'test'):
        if {lookup[sid]['circuit_id'] for sid in manifest[split]} != set(circuits):
            raise ValueError(f'Each circuit requires a nonempty {split} cohort')
    atomic_json(directory / 'manifest.json', manifest)
    ctx = OPDataContext(dataset, manifest, config, device, directory)
    support = fit_op_support(ctx.rows['train'], ctx.prep)
    atomic_json(directory / 'support.json', support)
    atomic_json(ready_path, dict(config_digest=digest(config),
        canonical_data=str(canonical.relative_to(output)), canonical_sha256=file_digest(canonical),
        dataset_fingerprint=manifest['dataset_fingerprint'],
        artifacts={name: file_digest(directory / name) for name in
                   ('manifest.json', 'preprocessing.json', 'cohort.json', 'support.json')},
        split_counts={split: {c: sum(row['circuit_id'] == c for row in rows) for c in circuits}
                      for split, rows in ctx.rows.items()}))
    return ctx, support, manifest


def _complete_task_valid(task, status):
    if status.get('status') != 'complete':
        return False
    for name, expected in status['artifacts'].items():
        path = task / name
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f'Completed OP artifact missing or changed: {path}')
    return True


def _task(ctx, support, manifest, config, name, seed, root, logs, run_identity):
    task = root / 'training' / f'seed_{seed}' / name
    task.mkdir(parents=True, exist_ok=True)
    status_path = task / 'status.json'
    status = read_json(status_path) if status_path.exists() else dict(attempts=[])
    identity = digest(dict(run=run_identity, model=name, seed=seed,
                          dataset_fingerprint=manifest['dataset_fingerprint']))
    if status.get('identity', identity) != identity:
        raise ValueError('OP task identity changed')
    if _complete_task_valid(task, status):
        for item in status['attempts']:
            shutil.rmtree(task / item['directory'], ignore_errors=True)
        print(f'{name} seed={seed}: completed, skipping', flush=True)
        for split in ('val', 'test'):
            path = task / f'report_{split}.json'
            print_report(read_json(path), path)
        return
    options = engine.settings(config)
    seed_everything(seed, options['torch_threads'])
    model = build_model(name, config['model'], ctx.prep, support, config['op_test']['lasd'])
    checkpoint = task / 'checkpoint.pt'
    status.update(identity=identity, status='running', model=name, seed=seed)
    previous = None
    for attempt in reversed(status['attempts']):
        candidate = task / attempt['directory'] / 'stages' / name
        if (candidate / 'last.pt').is_file() or (candidate / 'best.pt').is_file():
            previous = candidate
            break
    number = len(status['attempts']) + 1
    attempt = task / f'attempt_{number:03d}'
    status['attempts'].append(dict(directory=attempt.name, started_unix=time.time()))
    atomic_json(status_path, status)
    attempt.mkdir()
    ctx.output = attempt
    ctx.compact_stage_checkpoints = True
    try:
        with log_to(logs / f'seed_{seed}' / name / f'attempt_{number:03d}.log'):
            if checkpoint.is_file():
                print('Reusing finalized weights; recovering evaluation only', flush=True)
                model, payload = load_checkpoint(checkpoint, ctx.device)
                cost = payload['cost']
                history = payload['history']
            else:
                if ctx.device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(ctx.device)
                metadata = dict(format=FORMAT, model=name, seed=seed, model_config=model.model_config,
                    lasd_config=model.lasd_config, support=support, architecture=model.architecture_contract,
                    inference_requires_measured_op=False)
                model, cost = engine.fit_stage(ctx, model, name, options['epochs']['op_predictor'],
                    options, seed, engine.op_objective, op=True,
                    resume_from=previous,
                    resume_identity=dict(dataset_fingerprint=manifest['dataset_fingerprint'],
                        manifest_digest=digest(manifest), architecture=model.architecture_contract,
                        selection_objective='validation_normalized_op_field_equal_mse'),
                    checkpoint_extra=lambda _: metadata)
                stage = attempt / 'stages' / name
                history = read_json(stage / 'history.json')
                # The engine payload retains replay + recovery metadata. This
                # link avoids a second copy of the fitted model on disk.
                _publish_checkpoint(stage / 'best.pt', checkpoint)
            cost = {**cost, 'model': name, 'seed': seed,
                    'selection_objective': 'validation_normalized_op_field_equal_mse'}
            atomic_json(task / 'cost.json', cost)
            atomic_json(task / 'history.json', history)
            atomic_json(task / 'architecture.json', model.architecture_contract)
            for split in ('val', 'test'):
                print(f'[OP EVAL START] model={name} seed={seed} split={split}', flush=True)
                predictions = (task / f'predictions_{split}.jsonl.gz'
                               if config['op_test']['save_predictions'] else None)
                report = evaluate(model, ctx, split, batch_size=options['batch_size'],
                                  predictions_path=predictions)
                report.update(model=name, seed=seed, selection=cost['selection'],
                              selected_state_digest=cost['selected_state_digest'])
                report_path = task / f'report_{split}.json'
                atomic_json(report_path, report)
                print_report(report, report_path)
        names = ['checkpoint.pt', 'cost.json', 'history.json', 'architecture.json',
                 'report_val.json', 'report_test.json']
        if config['op_test']['save_predictions']:
            names += ['predictions_val.jsonl.gz', 'predictions_test.jsonl.gz']
        status.update(status='complete', finished_unix=time.time(),
                      artifacts={item: file_digest(task / item) for item in names})
        status.pop('error', None)
        atomic_json(status_path, status)
        # Preserve all reports and one final model per seed. Epoch/optimizer
        # checkpoints are useful only while a task is unfinished.
        for item in status['attempts']:
            shutil.rmtree(task / item['directory'], ignore_errors=True)
    except BaseException as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}',
                      failed_unix=time.time())
        atomic_json(status_path, status)
        raise
    finally:
        del model
        if ctx.device.type == 'cuda':
            torch.cuda.empty_cache()


def run_experiment(config, output, circuits, models, seeds, device='cuda', *, mode='single',
                   raw_root=None, data_path=None, data_cache=None, log_dir=None,
                   resume=False, smoke=False):
    """One single-circuit or jointly trained multi-circuit fixed-config run."""
    if mode not in ('single', 'multi') or (mode == 'single' and len(circuits) != 1):
        raise ValueError('single mode requires exactly one circuit; multi trains jointly')
    if not circuits or len(set(circuits)) != len(circuits):
        raise ValueError('Circuits must be distinct and nonempty')
    if not models or len(set(models)) != len(models) or set(models) - set(MODEL_NAMES):
        raise ValueError(f'Models must be selected from {MODEL_NAMES}')
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Seeds must be distinct nonnegative 32-bit integers')
    source_config = read_json(config) if isinstance(config, (str, Path)) else deepcopy(config)
    cfg = resolve_config(source_config, circuits, smoke=smoke)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = Path(log_dir).resolve() if log_dir else output / 'logs'
    cache = Path(data_cache).resolve() if data_cache else output.parent.parent / 'data_cache'
    record_path = output / 'run.json'
    identity = digest(dict(format=FORMAT, config=cfg, models=list(models), seeds=list(seeds),
        circuits=list(circuits), mode=mode, device=str(device), smoke=smoke,
        source=_source_identity(output), torch=str(torch.__version__), python=list(sys.version_info[:2])))
    with run_lock(output):
        if record_path.exists():
            if not resume:
                raise ValueError('Run already exists; use --resume or a fresh output')
            record = read_json(record_path)
            if record['identity'] != identity:
                raise ValueError('Saved OP settings/code/runtime differ; use a new run')
        else:
            if resume:
                raise ValueError('Cannot resume: run.json is missing; use the original fresh command')
            record = dict(format=FORMAT, identity=identity, models=list(models), seeds=list(seeds),
                circuits=list(circuits), mode=mode, device=str(device), smoke=smoke,
                source_identity=_source_identity(output), torch=str(torch.__version__),
                python=sys.version, log_dir=str(logs), created_unix=time.time(),
                task='dc_operating_point', granularity='device', hyperparameter_search=False,
                selection='validation_normalized_op_field_equal_mse', training='from_scratch',
                inference_requires_measured_op=False, attempts=0)
        record.update(status='running', attempts=record.get('attempts', 0) + 1)
        atomic_json(record_path, record)
        atomic_json(output / 'config.json', cfg)
        try:
            with log_to(logs / f'run_{record["attempts"]:03d}.log'):
                seed_everything(0, engine.settings(cfg)['torch_threads'])
                ctx, support, manifest = _prepare(cfg, output, device, raw_root=raw_root,
                    data_path=data_path, data_cache=cache, resume=resume)
                # Do not charge one-time CPU tensorization to the first model
                # while later models reuse it. Model training timers start only
                # after this shared preparation has finished.
                ctx.cache('train', op=True)
                ctx.cache('val', op=True)
                for seed in seeds:
                    for name in models:
                        _task(ctx, support, manifest, cfg, name, seed, output, logs, identity)
                        summarize(output)
                record.update(status='complete', finished_unix=time.time())
                record.pop('error', None)
                atomic_json(record_path, record)
                summarize(output)
        except BaseException as error:
            record.update(status='failed', error=f'{type(error).__name__}: {error}',
                          failed_unix=time.time())
            atomic_json(record_path, record)
            try:
                summarize(output)
            except Exception:
                traceback.print_exc()
            raise
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--circuits', nargs='+', required=True)
    parser.add_argument('--models', nargs='+', default=list(MODEL_NAMES))
    parser.add_argument('--seeds', nargs='+', type=int, default=[17, 29, 43])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--mode', choices=['single', 'multi'], default='single')
    parser.add_argument('--raw-root')
    parser.add_argument('--data', dest='data_path')
    parser.add_argument('--data-cache')
    parser.add_argument('--log-dir')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = vars(parser.parse_args())
    run_experiment(**args)


if __name__ == '__main__':
    main()
