#!/usr/bin/env python3
"""Create or resume an isolated repair campaign using the original training source."""
import argparse
import copy
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from final_exam.common.resume_campaign_pin import (
    archive_latest_submission_pin, array_spec_pin, assert_no_active_jobs_pin,
    select_indices_pin, verify_resume_campaign_pin,
)
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin, read_pin

TASK_ROOTS = {kind: ROOT / 'final_exam' / folder for kind, folder in (
    ('single', 'single_circuit_search'), ('multi', 'multi_circuit'))}
CONTROLLER_NAMES = ('repair_worker_pin.py', 'repair_engine_pin.py', 'repair_run_pin.sh')


def _repair_path_pin(kind):
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    return TASK_ROOTS[kind] / 'results_pin' / f'{kind}_repair_{stamp}_{uuid.uuid4().hex[:10]}_pin'


def _metadata_pin(original, target, controller):
    return dict(version=1, original_campaign=str(original), controller_root=str(target / 'repair_code_pin'),
                controller_files=controller, controller_digest=digest_pin(controller))


def _record_pin(record, original, target, kind, controller):
    cloned = copy.deepcopy(record)
    cloned.pop('campaign_digest', None)
    cloned['log_dir'] = str(TASK_ROOTS[kind] / 'logs_pin' / target.name)
    cloned['hpc_dir'] = str(TASK_ROOTS[kind] / 'hpc_logs_pin' / target.name)
    cloned['repair_pin'] = _metadata_pin(original, target, controller)
    cloned['storage'] = {**cloned.get('storage', {}), 'version': 1, 'mode': 'full',
                         'search_checkpoints': 'all', 'formal_checkpoints': 'all_final',
                         'incomplete_checkpoints': 'epoch_resume'}
    return cloned


def _copy_source_pin(original, target, record):
    for name in record['source_files']:
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Unsafe saved source path: {name}')
        source, destination = original / 'source_pin' / relative, target / 'source_pin' / relative
        if source.is_symlink():
            raise ValueError(f'Expected regular saved source file: {source}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        destination.chmod(0o555 if os.access(source, os.X_OK) else 0o444)


def _copy_data_pin(original, target):
    """Detach metadata; only the immutable canonical dataset shares an inode."""
    root = original / 'data_pin'
    if not root.is_dir():
        return
    for source in sorted(root.rglob('*')):
        relative = source.relative_to(root)
        if any(part.startswith('.') or part.endswith(('.lock', '.tmp')) for part in relative.parts):
            continue
        if source.name in ('data_importing_pin.json', 'data_importing_pin.json.gz'):
            continue
        if source.is_dir():
            continue
        if not source.is_file():
            raise ValueError(f'Unsupported prepared data entry: {source}')
        destination = target / 'data_pin' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative.as_posix() in ('data_pin.json', 'data_pin.json.gz'):
            # No chmod or metadata changes: a hardlink shares the original inode.
            try:
                os.link(source.resolve(), destination)
            except OSError as error:
                raise ValueError('Canonical data must be hardlinked on the same filesystem: '
                                 f'{source} -> {destination}: {error}') from error
        else:
            shutil.copy2(source, destination, follow_symlinks=True)


def create_repair_campaign_pin(original, kind, record, target=None):
    original = Path(original).resolve()
    verified = verify_resume_campaign_pin(original, kind)
    if verified != record:
        raise ValueError('Original campaign metadata changed before repair creation')
    if record.get('repair_pin'):
        raise ValueError('Repair campaign already exists; resume it instead of cloning it again')
    target = Path(target).resolve() if target is not None else _repair_path_pin(kind).resolve()
    if target == original or target.is_relative_to(original):
        raise ValueError('Repair campaign must be outside the original campaign')
    controller = {name: hashlib.sha256((ROOT / 'final_exam/common' / name).read_bytes()).hexdigest()
                  for name in CONTROLLER_NAMES}
    cloned = _record_pin(record, original, target, kind, controller)
    target.mkdir(parents=True, exist_ok=False)
    try:
        code = target / 'repair_code_pin'
        code.mkdir()
        for name in CONTROLLER_NAMES:
            shutil.copy2(ROOT / 'final_exam/common' / name, code / name)
            (code / name).chmod(0o555 if name.endswith('.sh') else 0o444)
        _copy_source_pin(original, target, record)
        shutil.copy2(original / 'plan_pin.json', target / 'plan_pin.json')
        if kind == 'single':
            cloned['child_record_digests'] = {}
            for circuit in record['circuits']:
                relative = record['children'][circuit]
                old_child, child = original / relative, target / relative
                child.mkdir(parents=True)
                child_record = copy.deepcopy(read_pin(old_child / 'campaign_pin.json'))
                child_record.update(parent_campaign=str(target),
                    hpc_dir=cloned['hpc_dir'], log_dir=str(Path(cloned['log_dir']) / circuit),
                    storage=copy.deepcopy(cloned['storage']),
                    repair_pin={**cloned['repair_pin'], 'original_campaign': str(old_child)})
                shutil.copytree(target / 'source_pin', child / 'source_pin', copy_function=os.link)
                shutil.copy2(old_child / 'plan_pin.json', child / 'plan_pin.json')
                _copy_data_pin(old_child, child)
                atomic_pin(child / 'campaign_pin.json', child_record)
                atomic_pin(child / 'status_pin.json', dict(circuit=circuit, status='not_started',
                    repair=True, models=record['models'], failures=[]))
                cloned['child_record_digests'][circuit] = digest_pin(child_record)
            cloned['campaign_digest'] = digest_pin(cloned)
        else:
            _copy_data_pin(original, target)
        atomic_pin(target / 'campaign_pin.json', cloned)
        verify_repair_campaign_pin(target, kind)
    except BaseException:
        # Only this newly created destination is removed; original links are untouched.
        shutil.rmtree(target)
        raise
    return target, cloned


def verify_repair_campaign_pin(campaign, kind):
    campaign = Path(campaign).resolve()
    record = verify_resume_campaign_pin(campaign, kind)
    repair = record.get('repair_pin', {})
    if repair.get('version') != 1:
        raise ValueError('Expected a version 1 repair campaign')
    code = campaign / 'repair_code_pin'
    if Path(repair['controller_root']).resolve() != code:
        raise ValueError('Repair controller path changed')
    files = repair['controller_files']
    if set(files) != set(CONTROLLER_NAMES) or digest_pin(files) != repair['controller_digest']:
        raise ValueError('Repair controller manifest changed')
    for name, expected in files.items():
        if hashlib.sha256((code / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Repair controller changed: {name}')
    if record.get('storage', {}).get('mode') != 'full':
        raise ValueError('Repair campaigns must retain full artifacts')
    original = Path(repair['original_campaign']).resolve()
    if original == campaign or not original.is_dir():
        raise ValueError(f'Original campaign is unavailable: {original}')
    original_record = verify_resume_campaign_pin(original, kind)
    if original_record.get('repair_pin'):
        raise ValueError('Repair provenance must point to the original experiment')
    for key in ('source_digest', 'code_commit', 'plan_digest', 'models', 'protocol'):
        if record.get(key) != original_record.get(key):
            raise ValueError(f'Repair must preserve original {key}')
    if kind == 'single':
        for circuit in record['circuits']:
            child = read_pin(campaign / record['children'][circuit] / 'campaign_pin.json')
            expected = {**repair, 'original_campaign': str(original / record['children'][circuit])}
            if child.get('repair_pin') != expected or child.get('storage', {}).get('mode') != 'full':
                raise ValueError(f'Circuit repair provenance changed: {circuit}')
    return record


@contextmanager
def repair_submission_lock_pin(original, kind):
    # Original campaign directories stay read-only, even while checking/submitting.
    directory = TASK_ROOTS[kind] / 'hpc_logs_pin/repair_submission_locks_pin'
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(Path(original).resolve()).encode()).hexdigest()
    with (directory / f'{key}.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another repair submission for this original campaign is in progress') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def submit_repair_pin(campaign, record, kind, resources, *, indices=None, max_concurrent=2,
                      max_rounds=0, retry_delay=30, dry_run=False):
    campaign = Path(campaign)
    names = record['circuits' if kind == 'single' else 'models']
    indices = select_indices_pin(indices, len(names))
    array = array_spec_pin(indices, len(names), max_concurrent)
    source, code = campaign / 'source_pin', campaign / 'repair_code_pin'
    hpc, jobs = Path(record['hpc_dir']), {}
    history = hpc / f'submission_{time.time_ns()}_pin.json'

    def job(label, action, dependency=None, is_array=False):
        command = ['sbatch', '--parsable', f'--job-name={kind}-repair-{label}-pin',
            f'--chdir={source}', f'--output={hpc}/%A_%a_{label}_pin.out',
            f'--error={hpc}/%A_%a_{label}_pin.err', '--nodes=1', '--ntasks=1',
            f'--cpus-per-task={resources["cpus"]}',
            f'--mem={"8G" if label == "summary" else resources["mem"]}',
            f'--time={resources["time"]}', '--export=ALL']
        for key in ('account', 'partition'):
            if resources[key]:
                command.append(f'--{key}={resources[key]}')
        if dependency:
            command.extend(['--dependency=' + dependency, '--kill-on-invalid-dep=yes'])
        if is_array:
            command.append('--array=' + array)
            if record['device'].startswith('cuda'):
                command.append('--gres=gpu:1')
        command += [str(code / 'repair_run_pin.sh'), str(source), record['conda_home'],
            record['conda_env'], record['code_commit'], str(code / 'repair_worker_pin.py'),
            '--campaign', str(campaign), '--kind', kind, '--action', action,
            '--max-rounds', str(max_rounds), '--retry-delay', str(retry_delay)]
        print(shlex.join(command), flush=True)
        if dry_run:
            return label.upper() + '_JOBID'
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(f'{label} submission failed: ' +
                (result.stderr or result.stdout or 'sbatch failed') + f'; accepted jobs: {jobs}')
        jobid = result.stdout.strip().split(';')[0]
        if not jobid.isdigit():
            raise RuntimeError('Unexpected sbatch output: ' + result.stdout + f'; accepted jobs: {jobs}')
        jobs[label] = jobid
        mapping_key = 'array_circuits' if kind == 'single' else 'array_models'
        submitted = dict(jobs=dict(jobs), mode='repair', campaign=str(campaign),
            original_campaign=record['repair_pin']['original_campaign'], resources=dict(resources),
            max_rounds=max_rounds, retry_delay=retry_delay, max_concurrent=max_concurrent,
            **{mapping_key: {str(i): names[i] for i in indices}})
        atomic_pin(hpc / 'submission_latest_pin.json', submitted)
        atomic_pin(history, submitted)
        return jobid

    if kind == 'single':
        job('circuits', 'circuit', is_array=True)
    else:
        prepare = job('prepare', 'prepare')
        models = job('models', 'model', 'afterok:' + prepare, True)
        job('summary', 'summary', 'afterany:' + models)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['single', 'multi'], required=True)
    parser.add_argument('--campaign', type=Path, required=True,
        help='Original campaign creates an isolated repair; an existing repair resumes in place')
    parser.add_argument('--time', default=os.environ.get('SLURM_TIME'),
        help='Required wall time, or SLURM_TIME; e.g. 10-00:00:00')
    parser.add_argument('--mem', default=os.environ.get('SLURM_MEM'),
        help='Required memory, or SLURM_MEM; e.g. 150G')
    parser.add_argument('--indices', nargs='+', type=int,
        help='Original circuit indices (single) or model indices (multi); default all')
    parser.add_argument('--max-rounds', type=int, default=0,
        help='0 retries failed/missing work until complete or the allocated job ends')
    parser.add_argument('--retry-delay', type=float, default=30,
        help='Seconds between unsuccessful repair sweeps inside the allocated job')
    parser.add_argument('--cpus', type=int, default=os.environ.get('SLURM_CPUS', '8'))
    parser.add_argument('--max-concurrent', type=int, default=2)
    parser.add_argument('--account', default=os.environ.get('SLURM_ACCOUNT', 'b_phzhwu'))
    parser.add_argument('--partition', default=os.environ.get('SLURM_PARTITION', 'ex01A800'))
    parser.add_argument('--dry-run', action='store_true',
        help='Verify inputs and print commands without creating files or contacting Slurm')
    args = parser.parse_args(argv)
    try:
        for name in ('time', 'mem'):
            value = getattr(args, name)
            if not value or not value.strip() or any(c.isspace() for c in value):
                raise ValueError(f'Provide --{name} explicitly or set SLURM_{name.upper()}')
        if (args.cpus < 1 or args.max_concurrent < 1 or args.max_rounds < 0
                or not math.isfinite(args.retry_delay) or args.retry_delay < 0):
            raise ValueError('CPU/concurrency must be positive; max-rounds/retry-delay must be nonnegative')
        campaign = args.campaign.expanduser().resolve()
        record = verify_resume_campaign_pin(campaign, args.kind)
        existing = bool(record.get('repair_pin'))
        if existing:
            record = verify_repair_campaign_pin(campaign, args.kind)
            original = Path(record['repair_pin']['original_campaign'])
        else:
            original = campaign
        indices = select_indices_pin(args.indices,
            len(record['circuits' if args.kind == 'single' else 'models']))
        resources = dict(account=args.account, partition=args.partition, cpus=args.cpus,
                         mem=args.mem, time=args.time)

        def submit(target, saved):
            print(('Reusing repair campaign: ' if existing else 'New repair campaign: ') + str(target), flush=True)
            print('Original campaign (read only): ' + str(original), flush=True)
            submit_repair_pin(target, saved, args.kind, resources, indices=indices,
                max_concurrent=args.max_concurrent, max_rounds=args.max_rounds,
                retry_delay=args.retry_delay, dry_run=args.dry_run)

        if args.dry_run:
            target = campaign if existing else _repair_path_pin(args.kind).resolve()
            saved = record if existing else _record_pin(record, original, target, args.kind, {})
            submit(target, saved)
        else:
            with repair_submission_lock_pin(original, args.kind):
                assert_no_active_jobs_pin(original)
                if existing:
                    assert_no_active_jobs_pin(campaign)
                    record = verify_repair_campaign_pin(campaign, args.kind)
                    target, saved = campaign, record
                else:
                    target, saved = create_repair_campaign_pin(original, args.kind, record)
                    print('Created repair campaign: ' + str(target), flush=True)
                    assert_no_active_jobs_pin(target)
                Path(saved['hpc_dir']).mkdir(parents=True, exist_ok=True)
                Path(saved['log_dir']).mkdir(parents=True, exist_ok=True)
                archive_latest_submission_pin(saved)
                submit(target, saved)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
