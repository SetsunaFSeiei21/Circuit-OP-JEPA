"""Release reproducible artifacts only after an isolated task has completed.

The final models for formal seeds, predictions, reports and training histories
remain available.  Search callers may discard a losing trial's final weights:
formal seeds are trained afresh and never start from those search weights.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import time

from final_exam.multi_circuit.config_pin import atomic_pin


_ATTEMPT = re.compile(r'attempt_[0-9]+_pin')
_BOOSTER = re.compile(r'metric_[0-9]+_pin\.ubj')
_TABLES = {f'{split}_{name}_pin.npy' for split in ('train', 'val')
           for name in ('x', 'y', 'mask')}


def _inside(path, root):
    """Validate the literal path and its parents before considering deletion."""
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if '..' in path.parts:
        raise ValueError(f'Retention refuses parent traversal: {path}')
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ValueError(f'Retention artifact is outside the task: {path}') from None
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Retention refuses symlink artifacts: {current}')
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'Retention artifact resolves outside the task: {path}')
    return path


def _training_output(path, root):
    path = _inside(path, root)
    relative = path.relative_to(root)
    if (len(relative.parts) != 2 or not _ATTEMPT.fullmatch(relative.parts[0])
            or relative.parts[1] != 'training_pin'):
        raise ValueError(f'Retention expected attempt_NNN_pin/training_pin: {path}')
    return path


def _files_under(directory, root):
    """Never follow symlink directories; reject them before unlinking anything."""
    if not directory.exists():
        return
    for current, dirs, files in os.walk(directory, followlinks=False):
        for name in dirs:
            _inside(Path(current) / name, root)
        for name in files:
            path = _inside(Path(current) / name, root)
            if path.is_file():
                yield path


def compact_completed_task_pin(campaign, task_root, *, keep_final=True):
    """Compact a completed, unlocked task and persist an auditable status.

    Must be called after ``run_task_pin`` releases its lock.  Busy/unfinished
    tasks are skipped.  Missing required artifacts or unsafe recorded paths
    fail before any deletion.  Byte counts distinguish unlinked file sizes
    from an estimate of blocks actually released (hardlinks may retain them).
    """
    if type(keep_final) is not bool:
        raise ValueError('keep_final must be a boolean')
    campaign = Path(campaign).resolve()
    literal_root = Path(task_root).absolute()
    root = _inside(literal_root, campaign)
    if root == campaign or not root.is_dir():
        raise ValueError('Retention requires an existing task directory')
    status_path = _inside(root / 'status_pin.json', root)
    if not status_path.is_file():
        return dict(action='skipped', reason='no_status')
    lock_path = _inside(root / 'task_pin.lock', root)
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(lock_path, flags, 0o600)
    with os.fdopen(descriptor, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(action='skipped', reason='busy')
        status = json.loads(status_path.read_text())
        if status.get('status') != 'complete':
            return dict(action='skipped', reason='not_complete')
        if status.get('split') not in ('val', 'test'):
            raise ValueError('Retention requires a known validation/test task')
        if not keep_final and status['split'] != 'val':
            raise ValueError('Formal final checkpoints must be retained')
        if (not isinstance(status.get('model'), str)
                or not re.fullmatch(r'[A-Za-z0-9_]+', status['model'])
                or type(status.get('seed')) is not int or status['seed'] < 0):
            raise ValueError('Invalid task model/seed for retention')

        output = _training_output(status['training_output'], root)
        model_dir = output / f'seed_{status["seed"]}_pin' / status['model']
        report_path = _inside(status['report'], root)
        predictions_path = _inside(status['predictions'], root)
        if (report_path != model_dir / f'{status["split"]}_pin.json'
                or predictions_path.parent != model_dir
                or predictions_path.suffix != '.npz'):
            raise ValueError('Task report/predictions differ from the completed model directory')
        if (not report_path.is_file() or not predictions_path.is_file()
                or predictions_path.stat().st_size == 0):
            raise ValueError('Completed task has missing report/prediction artifacts; refusing retention')
        report = json.loads(report_path.read_text())
        if not isinstance(report, dict) or report.get('split') != status['split']:
            raise ValueError('Completed task report has the wrong split')
        if report.get('predictions_file') != predictions_path.name:
            raise ValueError('Completed task report references different predictions')
        if keep_final and not any((model_dir / name).is_file() for name in
                                  ('checkpoint_pin.pt', 'checkpoint_pin.json')):
            raise ValueError('Required final checkpoint is missing; refusing retention')

        outputs = {output}
        for attempt in status.get('attempts', []):
            outputs.add(_training_output(attempt['output'], root))

        # Build and validate the entire deletion plan before touching any file.
        candidates = set()
        for attempt_output in outputs:
            for path in _files_under(attempt_output, root):
                parts = path.relative_to(attempt_output).parts
                if len(parts) < 3 or parts[0] != f'seed_{status["seed"]}_pin':
                    continue
                if parts[1] in ('stages_pin', 'shared_pin') and path.suffix == '.pt':
                    candidates.add(path)
                elif parts[1] == status['model'] and len(parts) == 3:
                    if path.name in _TABLES:
                        candidates.add(path)
                    elif (attempt_output != output or not keep_final) and (
                            path.name in ('checkpoint_pin.pt', 'checkpoint_pin.json')
                            or _BOOSTER.fullmatch(path.name)):
                        candidates.add(path)

        removed, logical_bytes, released_bytes = [], 0, 0
        for path in sorted(candidates):
            stat = path.stat()
            path.unlink()
            logical_bytes += stat.st_size
            if stat.st_nlink == 1:
                released_bytes += stat.st_blocks * 512
            removed.append(str(path.relative_to(root)))

        previous = status.get('retention', {})
        audit = dict(policy='lean_completed_task_v1', action='compacted',
                     final_checkpoint_retained=keep_final,
                     last_removed_files=removed, last_removed_bytes=logical_bytes,
                     last_released_bytes_estimate=released_bytes,
                     removed_bytes=previous.get('removed_bytes', 0) + logical_bytes,
                     released_bytes_estimate=previous.get('released_bytes_estimate', 0) + released_bytes,
                     removed_file_count=previous.get('removed_file_count', 0) + len(removed),
                     timestamp=time.time(),
                     preserved='reports, predictions, configuration, histories and cost records')
        status['retention'] = audit
        atomic_pin(status_path, status)
        return audit


def compact_completed_op_task_pin(campaign, task_root, *, keep_checkpoint=True):
    """OP search retains its validation leader, even inside shared_pin.

    Unlike performance tasks there are no prediction arrays. Incomplete OP
    attempts retain resumable weights. Reports and selection metadata survive
    pruning, so completed losing trials never need to train again.
    """
    if type(keep_checkpoint) is not bool:
        raise ValueError('keep_checkpoint must be a boolean')
    campaign = Path(campaign).resolve()
    root = _inside(Path(task_root).absolute(), campaign)
    if root == campaign or not root.is_dir():
        raise ValueError('Retention requires an existing OP task directory')
    state_path = _inside(root/'status_pin.json', root)
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(_inside(root/'task_pin.lock', root), flags, 0o600)
    with os.fdopen(descriptor, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(action='skipped', reason='busy')
        state = json.loads(state_path.read_text())
        if state.get('status') != 'complete':
            return dict(action='skipped', reason='not_complete')
        if state.get('task_kind') != 'op_pretraining' or state.get('split') != 'val':
            raise ValueError('Expected a completed validation-only OP task')
        output = _training_output(state['training_output'], root)
        report_path = _inside(state['report'], root)
        checkpoint = _inside(state['checkpoint'], root)
        if report_path != output/'op_pretraining_pin.json' or not report_path.is_file():
            raise ValueError('Completed OP report missing or outside current output')
        if keep_checkpoint and not checkpoint.is_file():
            raise ValueError('Winning OP checkpoint is missing')
        outputs = {output, *(_training_output(a['output'], root) for a in state.get('attempts', []))}
        candidates = {path for attempt in outputs for path in _files_under(attempt, root)
                      if path.suffix == '.pt' and not (keep_checkpoint and path == checkpoint)}
        removed_bytes = sum(path.stat().st_size for path in candidates)
        for path in candidates:
            path.unlink()
        previous = state.get('retention', {})
        audit = dict(policy='lean_op_search_v1', action='compacted',
            final_checkpoint_retained=keep_checkpoint,
            removed_bytes=previous.get('removed_bytes', 0) + removed_bytes,
            removed_file_count=previous.get('removed_file_count', 0) + len(candidates), timestamp=time.time())
        state['retention'] = audit
        atomic_pin(state_path, state)
        return audit
