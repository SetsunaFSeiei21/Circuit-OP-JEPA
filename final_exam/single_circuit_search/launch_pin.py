#!/usr/bin/env python3
"""Plan independent circuits and submit one serial search worker per circuit."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
TASK_ROOT = ROOT / 'final_exam/single_circuit_search'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from final_exam.multi_circuit.config_pin import (
    atomic_pin, digest_pin, expand_staged_grid_pin, init_model_pin, model_config_pin, read_pin,
)
from final_exam.multi_circuit.launch_pin import snapshot_pin
from final_exam.common.resume_campaign_pin import array_spec_pin, select_indices_pin

FORMAT = 'single_circuit_search_pin_v1'
DEFAULT_CIRCUITS = ['two_stage_folded_opamp', 'Opamp1']
DEFAULT_MODELS = ['mlp_pin', 'xgboost_pin', 'gat_pin', 'deepgen_supervised_pin',
                  'deepgen_op_pretrained_pin', 'gtn_pin', 'zerosim_supervised_pin',
                  'accformer_pin', 'device_op_cascade_pin']


def build_plan_pin(models, circuits, config_dir, protocol_path, seeds=None,
                   search_seed=None, smoke=False, fixed=False):
    if (not circuits or len(set(circuits)) != len(circuits) or
            any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', c) for c in circuits)):
        raise ValueError('Select distinct nonempty circuit directory names')
    if not models or len(set(models)) != len(models):
        raise ValueError('Models must be distinct and nonempty')
    protocol = read_pin(protocol_path)
    protocol['dataset']['train_circuits'] = list(circuits)
    if protocol['dataset'].get('ood_circuits'):
        raise ValueError('Single-circuit search requires an empty OOD list')
    protocol['seeds'] = list(seeds) if seeds is not None else protocol['seeds']
    protocol['search_seed'] = search_seed if search_seed is not None else protocol['search_seed']
    formal = protocol['seeds']
    if (not formal or any(type(s) is not int or not 0 <= s < 2**32
                         for s in [*formal, protocol['search_seed']]) or len(set(formal)) != len(formal)):
        raise ValueError('Use distinct nonnegative 32-bit formal seeds')
    if protocol['search_seed'] in formal:
        raise ValueError('Search seed must differ from fresh formal seeds')
    if protocol['selection'] != 'circuit_macro_val_r2':
        raise ValueError('Selection must be circuit_macro_val_r2 (one circuit per search)')
    limit = protocol['max_trials_per_model']
    if type(limit) is not int or limit < 1:
        raise ValueError('max_trials_per_model must be positive')
    if smoke:
        count = protocol['dataset'].get('max_samples_per_circuit')
        protocol['dataset']['max_samples_per_circuit'] = min(count, 100) if type(count) is int else 100
    plans = {}
    for circuit in circuits:
        individual = copy.deepcopy(protocol)
        individual['dataset']['train_circuits'] = [circuit]
        plan = {}
        for model in models:
            cfg = model_config_pin(model, config_dir, individual)
            item = (dict(config=cfg, trials=[dict(id='fixed_pin', parameters={}, config=cfg)], skipped=[])
                    if fixed else expand_staged_grid_pin(model, cfg,
                        read_pin(Path(config_dir) / 'search_spaces' / f'{model}.json')))
            count = len(item['trials']) + len(item.get('op_search', {}).get('trials', []))
            if count > limit:
                raise ValueError(f'{circuit}/{model}: OP + downstream grid exceeds max_trials_per_model')
            plan[model] = item
        plans[circuit] = plan
    return protocol, plans


def verify_campaign_pin(campaign):
    campaign = Path(campaign).resolve()
    record = read_pin(campaign / 'campaign_pin.json')
    if record.get('format') != FORMAT:
        raise ValueError('Expected a single_circuit_search campaign')
    identity = {k: v for k, v in record.items() if k != 'campaign_digest'}
    if digest_pin(identity) != record.get('campaign_digest'):
        raise ValueError('Saved campaign settings changed; create a new campaign')
    plans = read_pin(campaign / 'plan_pin.json')
    if digest_pin(plans) != record['plan_digest']:
        raise ValueError('Saved search plans changed; create a new campaign')
    for circuit in record['circuits']:
        relative = record['children'][circuit]
        if relative != f'circuits_pin/{circuit}':
            raise ValueError('Invalid circuit directory')
        child = campaign / relative
        child_record = read_pin(child / 'campaign_pin.json')
        if digest_pin(child_record) != record['child_record_digests'][circuit]:
            raise ValueError(f'Saved circuit settings changed: {circuit}')
        if digest_pin(read_pin(child / 'plan_pin.json')) != digest_pin(plans[circuit]):
            raise ValueError(f'Saved circuit plan changed: {circuit}')
    for name, expected in record['source_files'].items():
        if hashlib.sha256((campaign / 'source_pin' / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Submitted source snapshot changed: {name}')
    return record


def submit_pin(campaign, record, local, dry_run, max_concurrent, resources, indices=None):
    indices = select_indices_pin(indices, len(record['circuits']))
    array_spec = array_spec_pin(indices, len(record['circuits']), max_concurrent)
    source = campaign / 'source_pin'
    runner = ['bash', str(source / 'final_exam/single_circuit_search/run_single_pin.sh'),
              str(source), record['conda_home'], record['conda_env'], record['code_commit'],
              '--campaign', str(campaign), '--mode', record['mode']]
    if local:
        if dry_run:
            print('LOCAL: each circuit prepares data, searches all models, trains formal seeds and reports')
            return
        failures = []
        env = {**os.environ, 'JEPA_PYTHON': sys.executable}
        for index in indices:
            circuit = record['circuits'][index]
            result = subprocess.run(runner + ['--index', str(index)], env=env)
            if result.returncode:
                failures.append(circuit)
        if failures:
            raise RuntimeError(f'Circuit tasks failed: {failures}; resume the saved campaign')
        return
    hpc = Path(record['hpc_dir'])
    command = ['sbatch', '--parsable', '--job-name=single-search-pin', f'--chdir={source}',
        f'--output={hpc}/%A_%a_circuit_pin.out', f'--error={hpc}/%A_%a_circuit_pin.err',
        '--nodes=1', '--ntasks=1', f'--cpus-per-task={resources["cpus"]}',
        f'--mem={resources["mem"]}', f'--time={resources["time"]}', '--export=ALL',
        f'--array={array_spec}']
    if record['device'].startswith('cuda'):
        command.append('--gres=gpu:1')
    for key in ('account', 'partition'):
        if resources[key]:
            command.append(f'--{key}={resources[key]}')
    command += runner[1:]
    print(shlex.join(command), flush=True)
    if dry_run:
        return
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout or 'sbatch failed')
    jobid = result.stdout.strip().split(';')[0]
    if not jobid.isdigit():
        raise RuntimeError('Unexpected sbatch output: ' + result.stdout)
    submission = dict(jobs={'circuits': jobid}, mode=record['mode'], campaign=str(campaign),
        array_circuits={str(i): record['circuits'][i] for i in indices},
        models=record['models'], max_concurrent_circuits=max_concurrent,
        resources=dict(resources))
    atomic_pin(hpc / 'submission_latest_pin.json', submission)
    atomic_pin(hpc / f'submission_{time.time_ns()}_pin.json', submission)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--circuits', nargs='+', default=DEFAULT_CIRCUITS)
    parser.add_argument('--models', nargs='+', default=DEFAULT_MODELS)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--search-seed', type=int)
    parser.add_argument('--config-dir', type=Path, default=TASK_ROOT / 'configs_pin')
    parser.add_argument('--protocol', type=Path, default=TASK_ROOT / 'configs_pin/protocol_pin.json')
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'runs/raw/full_data')
    parser.add_argument('--canonical-data', type=Path, help='Optional canonical input for exactly one circuit')
    parser.add_argument('--campaign', type=Path, help='Resume an immutable parent campaign')
    parser.add_argument('--mode', choices=['all', 'search', 'train'], default='all')
    parser.add_argument('--fixed-config', action='store_true')
    parser.add_argument('--init-model')
    parser.add_argument('--max-concurrent', type=int, default=2, help='Concurrent circuit jobs')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--storage-mode', choices=['lean', 'full'], default='lean')
    parser.add_argument('--data-cache-dir', type=Path, default=TASK_ROOT / 'cache_pin/data')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--account', default=os.environ.get('SLURM_ACCOUNT', 'b_phzhwu'))
    parser.add_argument('--partition', default=os.environ.get('SLURM_PARTITION', 'ex01A800'))
    parser.add_argument('--cpus', type=int, default=8)
    parser.add_argument('--mem', default=os.environ.get('SLURM_MEM', '80G'))
    parser.add_argument('--time', default=os.environ.get('SLURM_TIME', '10-00:00:00'))
    args = parser.parse_args(argv)
    if args.init_model:
        print(*init_model_pin(args.init_model, args.config_dir), sep='\n')
        return
    if args.max_concurrent < 1 or args.cpus < 1:
        raise ValueError('Concurrency and CPU count must be positive')
    if args.fixed_config and args.mode != 'train':
        raise ValueError('--fixed-config requires --mode train')
    if args.campaign:
        campaign = args.campaign.resolve()
        record = verify_campaign_pin(campaign)
        plans = read_pin(campaign / 'plan_pin.json')
        print('Resuming saved circuits/models/seeds/configs/source; current script edits do not alter this campaign.')
    else:
        protocol, plans = build_plan_pin(args.models, args.circuits, args.config_dir, args.protocol,
                                        args.seeds, args.search_seed, args.smoke, args.fixed_config)
        if args.canonical_data and len(args.circuits) != 1:
            raise ValueError('--canonical-data requires exactly one circuit')
        tag = time.strftime('single_search_%Y%m%dT%H%M%SZ_', time.gmtime()) + uuid.uuid4().hex[:10] + '_pin'
        campaign = (TASK_ROOT / 'results_pin' / tag).resolve()
        record = dict(format=FORMAT, circuits=list(args.circuits), models=list(args.models),
            protocol=protocol, mode=args.mode, smoke=args.smoke, fixed_config=args.fixed_config,
            device=args.device, raw_root=str(args.raw_root.resolve()),
            canonical_data=str(args.canonical_data.resolve()) if args.canonical_data else None,
            log_dir=str((TASK_ROOT / 'logs_pin' / tag).resolve()),
            hpc_dir=str((TASK_ROOT / 'hpc_logs_pin' / tag).resolve()),
            conda_home=os.environ.get('JEPA_CONDA_HOME', '/share/software/anaconda3'),
            conda_env=os.environ.get('JEPA_CONDA_ENV', 'newbase'), code_commit='DRY_RUN',
            children={c: f'circuits_pin/{c}' for c in args.circuits},
            storage=dict(version=1, mode=args.storage_mode,
                data_cache_root=str(args.data_cache_dir.resolve()),
                search_checkpoints='best' if args.storage_mode == 'lean' else 'all',
                formal_checkpoints='all_final', incomplete_checkpoints='epoch_resume'))
        if not args.dry_run:
            if not args.local and shutil.which('sbatch') is None:
                raise ValueError('sbatch unavailable; use --local inside an allocation')
            if args.canonical_data:
                if not args.canonical_data.is_file():
                    raise ValueError(f'Missing canonical source: {args.canonical_data}')
            else:
                for circuit in args.circuits:
                    for filename in ('sampling_history.sqlite3', f'{circuit}.sp'):
                        path = args.raw_root / circuit / filename
                        if not path.is_file():
                            raise ValueError(f'Missing raw source: {path}')
            campaign.mkdir(parents=True, exist_ok=False)
            files, commit = snapshot_pin(campaign / 'source_pin')
            record.update(source_files=files, source_digest=digest_pin(files),
                          code_commit=commit, plan_digest=digest_pin(plans), child_record_digests={})
            for circuit in record['circuits']:
                child = campaign / record['children'][circuit]
                child.mkdir(parents=True)
                # Immutable source bytes are shared; each child keeps the existing replay layout.
                shutil.copytree(campaign / 'source_pin', child / 'source_pin', copy_function=os.link)
                individual = copy.deepcopy(protocol)
                individual['dataset']['train_circuits'] = [circuit]
                child_record = {key: copy.deepcopy(record[key]) for key in (
                    'models', 'smoke', 'fixed_config', 'device', 'raw_root', 'canonical_data',
                    'conda_home', 'conda_env', 'code_commit', 'source_files', 'source_digest', 'storage')}
                child_record.update(single_search=True, protocol=individual,
                    plan_digest=digest_pin(plans[circuit]), parent_campaign=str(campaign),
                    log_dir=str(Path(record['log_dir']) / circuit),
                    hpc_dir=record['hpc_dir'])
                atomic_pin(child / 'campaign_pin.json', child_record)
                atomic_pin(child / 'plan_pin.json', plans[circuit])
                atomic_pin(child / 'status_pin.json', dict(circuit=circuit, status='not_started'))
                record['child_record_digests'][circuit] = digest_pin(child_record)
            record['campaign_digest'] = digest_pin(record)
            atomic_pin(campaign / 'plan_pin.json', plans)
            atomic_pin(campaign / 'campaign_pin.json', record)
    counts = {c: {m: dict(downstream=len(p['trials']), op=len(p.get('op_search', {}).get('trials', [])))
                     for m, p in plan.items()} for c, plan in plans.items()}
    print(json.dumps(dict(campaign=str(campaign), circuits=record['circuits'], models=record['models'],
        grid_trials=counts, search_seed=record['protocol']['search_seed'],
        formal_seeds=record['protocol']['seeds'],
        total_search_runs=sum(v['downstream'] + v['op'] for c in counts.values() for v in c.values())
                          if args.mode != 'train' else 0,
        total_formal_runs=len(record['circuits']) * len(record['models']) * len(record['protocol']['seeds'])
                          if args.mode != 'search' else 0,
        slurm_tasks=len(record['circuits']), max_concurrent_circuits=args.max_concurrent,
        execution='one circuit per job; models/trials/seeds sequential', smoke=record['smoke']), indent=2), flush=True)
    if not args.dry_run:
        Path(record['hpc_dir']).mkdir(parents=True, exist_ok=True)
        Path(record['log_dir']).mkdir(parents=True, exist_ok=True)
    # Execution phase/resources may change on resume; stored experiment identity never does.
    execution = {**record, 'mode': args.mode}
    submit_pin(campaign, execution, args.local, args.dry_run, args.max_concurrent,
               dict(account=args.account, partition=args.partition, cpus=args.cpus, mem=args.mem, time=args.time))


if __name__ == '__main__':
    main()
