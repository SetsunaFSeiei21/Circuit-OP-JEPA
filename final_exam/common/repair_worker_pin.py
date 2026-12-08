#!/usr/bin/env python3
"""Standalone immutable repair controller; training imports come from source_pin."""
import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


def _read_pin(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object: {path}')
    return value


def _digest_pin(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def load_runtime_pin(campaign, kind):
    campaign = Path(campaign).resolve()
    record = _read_pin(campaign / 'campaign_pin.json')
    repair = record.get('repair_pin', {})
    if repair.get('version') != 1 or record.get('storage', {}).get('mode') != 'full':
        raise ValueError('Expected an isolated repair campaign with full artifact retention')
    code = Path(repair['controller_root']).resolve()
    if code != campaign / 'repair_code_pin' or Path(__file__).resolve().parent != code:
        raise ValueError('Run the immutable repair controller saved inside this campaign')
    files = repair['controller_files']
    required = {'repair_worker_pin.py', 'repair_engine_pin.py', 'repair_run_pin.sh'}
    if set(files) != required or _digest_pin(files) != repair['controller_digest']:
        raise ValueError('Repair controller manifest changed')
    for name, expected in files.items():
        if hashlib.sha256((code / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Repair controller changed: {name}')
    source = campaign / 'source_pin'
    for name, expected in record['source_files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unsafe source path: {name}')
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Original training snapshot changed: {name}')
    # Never let an already-imported checkout package override the saved runtime.
    for name, module in list(sys.modules.items()):
        if name == 'final_exam' or name.startswith('final_exam.'):
            path = getattr(module, '__file__', None)
            if path and not Path(path).resolve().is_relative_to(source):
                raise RuntimeError('Repair controller must start in a fresh Python process')
    sys.path.insert(0, str(source))
    os.chdir(source)
    backend = importlib.import_module('final_exam.multi_circuit.worker_pin')
    if kind == 'single':
        launch = importlib.import_module('final_exam.single_circuit_search.launch_pin')
        verified = launch.verify_campaign_pin(campaign)
        for circuit in verified['circuits']:
            child = campaign / verified['children'][circuit]
            child_record = backend.verify_snapshot_pin(child)
            expected = {**repair, 'original_campaign': str(
                Path(repair['original_campaign']) / verified['children'][circuit])}
            if child_record.get('repair_pin') != expected:
                raise ValueError(f'Circuit repair provenance changed: {circuit}')
    else:
        verified = backend.verify_snapshot_pin(campaign)
        if verified.get('single_search') or verified.get('format') == 'single_circuit_search_pin_v1':
            raise ValueError('Use the single repair controller for a single-circuit campaign')
    spec = importlib.util.spec_from_file_location('immutable_repair_engine_pin', code / 'repair_engine_pin.py')
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)
    return verified, backend, engine


def run_circuit_pin(campaign, index, record, backend, engine, *, max_rounds=0, retry_delay=30):
    if not 0 <= index < len(record['circuits']):
        raise ValueError('Circuit array index is outside the saved campaign')
    circuit = record['circuits'][index]
    child = campaign / record['children'][circuit]
    export_child = importlib.import_module('final_exam.multi_circuit.summarize_pin').export_pin
    export_parent = importlib.import_module('final_exam.single_circuit_search.summarize_pin').export_pin
    status_path = child / 'status_pin.json'
    with backend.lock_pin(child / 'circuit_pin.lock'):
        status = dict(circuit=circuit, models=record['models'], status='running', mode='repair',
                      repair=True, started_unix=time.time(), failures=[])
        backend.atomic_pin(status_path, status)
        try:
            backend.prepare_pin(child)
            for model_index, model in enumerate(record['models']):
                print(f'=== Repair circuit {circuit} | Model {model} ===', flush=True)
                try:
                    engine.repair_model_pin(child, model_index, backend,
                        max_rounds=max_rounds, retry_delay=retry_delay)
                except Exception as error:
                    traceback.print_exc()
                    status['failures'].append(dict(model=model, error=f'{type(error).__name__}: {error}'))
                backend.atomic_pin(status_path, status)
                export_child(child)
                export_parent(campaign)
            if status['failures']:
                raise RuntimeError(f'{circuit}: incomplete model repairs: '
                                   f'{[failure["model"] for failure in status["failures"]]}')
            status['status'] = 'complete'
        except BaseException as error:
            status.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            unwinding = sys.exc_info()[0] is not None
            status['ended_unix'] = time.time()
            backend.atomic_pin(status_path, status)
            first_error = None
            for scope, export, root in (('circuit', export_child, child), ('campaign', export_parent, campaign)):
                try:
                    export(root)
                except Exception as error:
                    traceback.print_exc()
                    first_error = first_error or error
                    status.setdefault('export_errors', []).append(dict(scope=scope,
                        error=f'{type(error).__name__}: {error}'))
                    if status['status'] == 'complete':
                        status['status'] = 'failed_export'
                    backend.atomic_pin(status_path, status)
                    if scope == 'campaign':
                        try:
                            export_parent(campaign)
                        except Exception:
                            traceback.print_exc()
            if first_error is not None and not unwinding:
                raise first_error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--kind', choices=['single', 'multi'], required=True)
    parser.add_argument('--action', choices=['prepare', 'model', 'summary', 'circuit'], required=True)
    parser.add_argument('--index', type=int)
    parser.add_argument('--max-rounds', type=int, default=0)
    parser.add_argument('--retry-delay', type=float, default=30)
    args = parser.parse_args(argv)
    if args.max_rounds < 0 or not math.isfinite(args.retry_delay) or args.retry_delay < 0:
        parser.error('max-rounds/retry-delay must be finite and nonnegative')
    if (args.kind == 'single') != (args.action == 'circuit'):
        parser.error('Single repair uses circuit action; multi repair uses prepare/model/summary')
    campaign = args.campaign.expanduser().resolve()
    record, backend, engine = load_runtime_pin(campaign, args.kind)
    if args.action == 'prepare':
        backend.prepare_pin(campaign)
    elif args.action == 'summary':
        importlib.import_module('final_exam.multi_circuit.summarize_pin').export_pin(campaign)
    else:
        index = args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
        if args.action == 'model':
            engine.repair_model_pin(campaign, index, backend,
                max_rounds=args.max_rounds, retry_delay=args.retry_delay)
        else:
            run_circuit_pin(campaign, index, record, backend, engine,
                max_rounds=args.max_rounds, retry_delay=args.retry_delay)


if __name__ == '__main__':
    main()
