#!/usr/bin/env python3
"""Manually resubmit an immutable search campaign with explicit Slurm resources."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from final_exam.common.file_lock_pin import exclusive_lock_pin


def select_indices_pin(indices, count):
    """Validate a subset without renumbering the saved circuit/model array."""
    if type(count) is not int or count < 1:
        raise ValueError('Saved campaign must contain at least one array task')
    if indices is None:
        return list(range(count))
    selected = list(indices)
    if (not selected or any(type(i) is not int or not 0 <= i < count for i in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError(f'--indices must be distinct integers between 0 and {count - 1}')
    return sorted(selected)


def array_spec_pin(indices, count, max_concurrent):
    selected = select_indices_pin(indices, count)
    if type(max_concurrent) is not int or max_concurrent < 1:
        raise ValueError('Concurrency must be positive')
    tasks = (f'0-{count - 1}' if selected == list(range(count))
             else ','.join(map(str, selected)))
    return f'{tasks}%{max_concurrent}'


@contextmanager
def submission_lock_pin(campaign):
    """Serialize manual resumes; keep the inode so other processes share it."""
    path = Path(campaign) / 'resume_submission_pin.lock'
    with exclusive_lock_pin(path, blocking=False) as acquired:
        if not acquired:
            raise RuntimeError(f'Another resume submission is in progress: {path}') from None
        yield


def assert_no_active_jobs_pin(campaign):
    """Refuse duplicate work, including pending and completing campaign jobs."""
    campaign = Path(campaign).resolve()
    if os.name == 'nt':
        raise RuntimeError('Slurm resubmission requires a cluster login node')
    import pwd
    username = pwd.getpwuid(os.getuid()).pw_name
    command = ['squeue', '--noheader', '--array', '--user', username, '--format=%i|%Z']
    try:
        result = subprocess.run(command, text=True, capture_output=True)
    except OSError as error:
        raise RuntimeError(f'Cannot check active Slurm jobs with squeue: {error}') from error
    if result.returncode:
        raise RuntimeError('Cannot check active Slurm jobs: ' +
                           (result.stderr or result.stdout or 'squeue failed').strip())
    active = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        if '|' not in line:
            raise RuntimeError('Unexpected squeue output; refusing an unchecked submission: ' + line)
        jobid, workdir = (part.strip() for part in line.split('|', 1))
        if not re.fullmatch(r'\d+(?:_\d+)?(?:\+\d+)?', jobid) or not workdir:
            raise RuntimeError('Incomplete squeue output; refusing an unchecked submission: ' + line)
        path = Path(workdir)
        if not path.is_absolute():
            raise RuntimeError('Cannot identify the working directory of active job ' + jobid +
                               '; refusing an unchecked submission: ' + workdir)
        if path.resolve().is_relative_to(campaign):
            active.append(jobid)
    if active:
        raise RuntimeError('Campaign still has active Slurm jobs: ' + ', '.join(active) +
                           '. Wait until they have ended before resuming; no jobs were submitted.')


def verify_resume_campaign_pin(campaign, kind):
    # The submission path remains stdlib-only, including for historical snapshots.
    from final_exam.multi_circuit.worker_pin import verify_snapshot_pin
    if kind == 'single':
        from final_exam.single_circuit_search.launch_pin import verify_campaign_pin
        record = verify_campaign_pin(campaign)
        for circuit in record['circuits']:
            verify_snapshot_pin(campaign / record['children'][circuit])
    else:
        record = verify_snapshot_pin(campaign)
        if record.get('single_search') or record.get('format') == 'single_circuit_search_pin_v1':
            raise ValueError('Use resume_single_pin.sh for a single_circuit_search parent campaign')
    script = ('final_exam/single_circuit_search/run_single_pin.sh' if kind == 'single'
              else 'final_exam/multi_circuit/run_multi_pin.sh')
    if not (campaign / 'source_pin' / script).is_file():
        raise ValueError(f'Saved campaign runner is missing: source_pin/{script}')
    return record


def resume_mode_pin(record, requested=None):
    if requested is not None:
        mode = requested
    else:
        latest = Path(record['hpc_dir']) / 'submission_latest_pin.json'
        submission = json.loads(latest.read_text()) if latest.is_file() else {}
        if not isinstance(submission, dict):
            raise ValueError(f'Expected a JSON object in {latest}')
        mode = submission.get('mode', record.get('mode', 'all'))
    if mode not in ('all', 'search', 'train'):
        raise ValueError(f'Invalid saved execution mode: {mode!r}; supply --mode all/search/train')
    if record.get('fixed_config') and mode != 'train':
        raise ValueError('A fixed-config campaign requires --mode train')
    return mode


def archive_latest_submission_pin(record):
    """Retain legacy latest-only metadata before the new chain overwrites it."""
    from final_exam.multi_circuit.config_pin import atomic_pin, read_pin
    hpc = Path(record['hpc_dir'])
    latest = hpc / 'submission_latest_pin.json'
    if latest.is_file():
        atomic_pin(hpc / f'submission_{time.time_ns()}_before_resume_pin.json', read_pin(latest))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', required=True, choices=['single', 'multi'])
    parser.add_argument('--campaign', required=True, type=Path,
                        help='Existing parent campaign; its source, plans and checkpoints are reused')
    parser.add_argument('--time', default=os.environ.get('SLURM_TIME'),
                        help='Required wall time, or set SLURM_TIME; e.g. 10-00:00:00')
    parser.add_argument('--mem', default=os.environ.get('SLURM_MEM'),
                        help='Required memory, or set SLURM_MEM; e.g. 150G')
    parser.add_argument('--indices', nargs='+', type=int,
                        help='Original circuit indices (single) or model indices (multi); default all')
    parser.add_argument('--mode', choices=['all', 'search', 'train'],
                        help='Default: latest submission mode, saved campaign mode, then all')
    parser.add_argument('--cpus', type=int, default=os.environ.get('SLURM_CPUS', '8'))
    parser.add_argument('--max-concurrent', type=int, default=2)
    parser.add_argument('--account', default=os.environ.get('SLURM_ACCOUNT', 'b_phzhwu'))
    parser.add_argument('--partition', default=os.environ.get('SLURM_PARTITION', 'ex01A800'))
    parser.add_argument('--dry-run', action='store_true',
                        help='Verify and print commands without creating files or contacting Slurm')
    args = parser.parse_args(argv)
    try:
        for name in ('time', 'mem'):
            value = getattr(args, name)
            if not value or not value.strip() or any(c.isspace() for c in value):
                raise ValueError(f'Provide --{name} explicitly or set SLURM_{name.upper()}')
        if args.cpus < 1 or args.max_concurrent < 1:
            raise ValueError('Concurrency and CPU count must be positive')
        campaign = args.campaign.expanduser().resolve()
        record = verify_resume_campaign_pin(campaign, args.kind)
        if record.get('repair_pin'):
            script = 'repair_single_pin.sh' if args.kind == 'single' else 'repair_multi_pin.sh'
            raise ValueError(f'This is a repair campaign; resume it with {script}')
        names = record['circuits' if args.kind == 'single' else 'models']
        indices = select_indices_pin(args.indices, len(names))
        mode = resume_mode_pin(record, args.mode)
        resources = dict(account=args.account, partition=args.partition, cpus=args.cpus,
                         mem=args.mem, time=args.time)

        def submit(mode):
            print(json.dumps(dict(campaign=str(campaign), kind=args.kind, mode=mode,
                array_tasks={str(i): names[i] for i in indices}, resources=resources,
                max_concurrent=args.max_concurrent, source=str(campaign / 'source_pin')),
                indent=2), flush=True)
            print('Reusing saved source/configs/plans. Completed trials and formal seeds are reused; '
                  'unfinished work resumes according to the saved worker/checkpoint state.', flush=True)
            if args.kind == 'single':
                from final_exam.single_circuit_search.launch_pin import submit_pin
                submit_pin(campaign, {**record, 'mode': mode}, False, args.dry_run,
                           args.max_concurrent, resources, indices=indices)
            else:
                from final_exam.multi_circuit.launch_pin import submit_pin
                submit_pin(campaign, record, mode, False, args.dry_run,
                           args.max_concurrent, resources, indices=indices)

        if args.dry_run:
            submit(mode)
        else:
            with submission_lock_pin(campaign):
                assert_no_active_jobs_pin(campaign)
                # Re-read phase metadata under the lock in case another resume
                # finished its submission between preflight and lock acquisition.
                mode = resume_mode_pin(record, args.mode)
                Path(record['hpc_dir']).mkdir(parents=True, exist_ok=True)
                Path(record['log_dir']).mkdir(parents=True, exist_ok=True)
                archive_latest_submission_pin(record)
                submit(mode)
    except (ValueError, OSError, RuntimeError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
