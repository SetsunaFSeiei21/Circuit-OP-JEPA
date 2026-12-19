"""Local Python launch helpers shared by the pin training entry points."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from device_jepa.sampling import sampling_options


def sample_count_pin(value):
    if value.lower() == 'all':
        return 'all'
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError('use a positive sample count per circuit or all')
    return int(value)


def add_scheduler_options_pin(parser, local_defaults):
    """Only the original launchers submit Slurm jobs."""
    if local_defaults is not None:
        parser.set_defaults(local=True, max_concurrent=1, cpus=1, account=None,
                            partition=None, mem=None, time=None)
        return
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--max-concurrent', type=int, default=2)
    parser.add_argument('--account', default=os.environ.get('SLURM_ACCOUNT', 'b_phzhwu'))
    parser.add_argument('--partition', default=os.environ.get('SLURM_PARTITION', 'ex01A800'))
    parser.add_argument('--cpus', type=int, default=8)
    parser.add_argument('--mem', default=os.environ.get('SLURM_MEM', '80G'))
    parser.add_argument('--time', default=os.environ.get('SLURM_TIME', '10-00:00:00'))


def parse_launch_pin(parser, argv, local_defaults=None):
    """Keep a missing CLI flag distinct from an explicit request for all samples."""
    parser.add_argument('--samples', '--max-samples-per-circuit', type=sample_count_pin,
                        help='Maximum samples per circuit before splitting. Use all for the full dataset.')
    parser.add_argument('--sampling-seed', type=int, help='Subset seed, independent of training and split seeds')
    if local_defaults is not None:
        # Apply sampling defaults only to fresh runs. A resume owns its original subset.
        parser.set_defaults(**{k: v for k, v in local_defaults.items() if k not in ('samples', 'sampling_seed')})
        parser.description = 'Run locally in the current Python environment. Edit train_local_pin.py or override with flags.'
        parser.epilog = (f"Default samples per circuit: {local_defaults['samples']}. "
                         f"Sampling seed: {local_defaults['sampling_seed']}. Device: {local_defaults['device']}.")
    args = parser.parse_args(argv)
    if getattr(args, 'campaign', None):
        if args.samples is not None or args.sampling_seed is not None:
            parser.error('A saved campaign owns its sample IDs. Omit --samples and --sampling-seed to resume.')
        return args
    if local_defaults is not None:
        if args.samples is None:
            args.samples = local_defaults['samples']
        if args.sampling_seed is None:
            args.sampling_seed = local_defaults['sampling_seed']
    if args.sampling_seed is not None and args.sampling_seed < 0:
        parser.error('--sampling-seed must be nonnegative')
    if local_defaults is not None and getattr(args, 'mode', None) == 'train' and not args.fixed_config:
        parser.error('For a new run with --mode train, add --fixed-config. To train a search winner use --campaign.')
    if args.device == 'auto' and not args.dry_run and not getattr(args, 'init_model', None):
        import torch
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return args


def apply_sampling_pin(dataset, samples=None, sampling_seed=None, smoke=False):
    """Set the budget before expanding the grid, caching inputs or opening SQLite."""
    if samples is not None:
        dataset['max_samples_per_circuit'] = None if samples == 'all' else samples
    if sampling_seed is not None:
        dataset['sampling_seed'] = sampling_seed
    cap, seed = sampling_options(dataset)
    if smoke:
        cap = min(cap or 100, 100)
        dataset['max_samples_per_circuit'] = cap
    return cap, seed


def output_path_pin(path):
    """Use extended absolute Windows paths for deep trial/attempt/checkpoint trees."""
    path = Path(path).expanduser().resolve()
    if os.name != 'nt' or str(path).startswith('\\\\?\\'):
        return path
    if str(path).startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + str(path)[2:])
    return Path('\\\\?\\' + str(path))


def link_or_copy_pin(src, dst):
    """Reuse immutable files where possible, including on local NTFS volumes."""
    try:
        os.link(src, dst)
    except OSError:
        if os.name != 'nt' or os.path.lexists(dst):
            raise
        shutil.copyfile(src, dst)
    return dst


def run_local_worker_pin(source, record, module, *args, check=False):
    """Use this interpreter and the campaign snapshot without invoking any shell."""
    env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONFAULTHANDLER': '1',
           'CIRCUIT_JEPA_ROOT': str(source), 'JEPA_PROJECT_ROOT': str(source),
           'JEPA_CODE_COMMIT': record['code_commit'], 'JEPA_PYTHON': sys.executable}
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(source), env.get('PYTHONPATH'))))
    return subprocess.run([sys.executable, '-X', 'utf8', '-u', '-m', module, *map(str, args)],
                          cwd=source, env=env, check=check)
