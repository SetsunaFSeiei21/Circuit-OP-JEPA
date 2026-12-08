"""Complete a saved search in a separate campaign using its original worker.

This module deliberately imports only the standard library: the controller loads
it by filename, then supplies the worker imported from the historical snapshot.
No training implementation or configuration is taken from the current checkout.
"""
import copy
import math
from pathlib import Path
import re
import time
import uuid
import zipfile


_SAFE_NAME = re.compile(r'[A-Za-z0-9_.-]+')
_PREDICTION_ARRAYS = {'prediction.npy', 'truth.npy', 'mask.npy', 'normalized_prediction.npy',
                      'normalized_truth.npy', 'circuit_id.npy', 'sample_id.npy', 'metric_names.npy'}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_safe(value):
    """Preserve malformed-result evidence without writing non-standard JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _file(path):
    return path.is_file() and path.stat().st_size > 0


def _name(value):
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value) or value in ('.', '..'):
        raise ValueError(f'Unsafe saved task name: {value!r}')
    return value


class _Repair:
    def __init__(self, campaign, model, backend, record, original, plan, max_rounds, retry_delay):
        self.campaign, self.model, self.backend = campaign, model, backend
        self.record, self.original, self.plan = record, original, plan
        self.max_rounds, self.retry_delay = max_rounds, retry_delay
        self.ready = backend.verify_shared_pin(campaign)
        old_ready = self.read_optional(original / 'data_pin/ready_pin.json')
        self.imports_allowed = old_ready is not None and backend.digest_pin(old_ready) == backend.digest_pin(self.ready)
        self.state_root = campaign / 'repair_state_pin' / model
        self.audit_path = campaign / 'repair_reports_pin' / f'{model}.json'
        previous = self.read_optional(self.audit_path) or {}
        self.audit = dict(version=1, model=model, original_campaign=str(original),
            campaign=str(campaign), status='running', original_imports_allowed=self.imports_allowed,
            import_policy=('identical saved cohort' if self.imports_allowed else 'fresh prepared cohort; no original task imports'),
            tasks=previous.get('tasks', {}), decisions=previous.get('decisions', []),
            started_unix=previous.get('started_unix', time.time()))
        self.write_audit()

    def read_optional(self, path):
        try:
            return self.backend.read_pin(path) if path.is_file() else None
        except (OSError, ValueError, TypeError):
            return None

    def write_audit(self):
        self.audit['updated_unix'] = time.time()
        self.backend.atomic_pin(self.audit_path, self.audit)

    def decision(self, phase, value):
        path = self.state_root / f'{phase}_decision_pin.json'
        previous = self.read_optional(path)
        if previous != value:
            self.audit['decisions'].append(dict(phase=phase, previous=previous, current=value, timestamp=time.time()))
            self.backend.atomic_pin(path, value)
        self.write_audit()

    def spec(self, phase, task_id, config, seed, *, op_checkpoint=None, generation=None):
        _name(task_id)
        split = 'test' if phase == 'formal' else 'val'
        relative = (Path('training_pin') / f'seed_{seed}_pin' / self.model if phase == 'formal'
                    else Path('op_search_pin' if phase == 'op' else 'search_pin') / self.model / task_id)
        identity = dict(config=config, seed=seed, model=self.model, split=split,
            source=self.record['source_digest'], cohort=self.backend.digest_pin(self.ready), smoke=self.record['smoke'])
        if self.record.get('single_search', False):
            identity['single_search'] = True
        if phase == 'op':
            identity['task_kind'] = 'op_pretraining'
        if op_checkpoint is not None:
            identity['pretrained_op_sha256'] = self.backend.checkpoint_digest_pin(op_checkpoint)
        return dict(phase=phase, task_id=task_id, config=config, seed=seed, split=split,
            root=self.campaign / relative, original_root=self.original / relative,
            identity=self.backend.digest_pin(identity), generation=self.backend.digest_pin(generation),
            op_checkpoint=op_checkpoint, key=f'{phase}/{task_id}')

    def checkpoint_valid(self, state):
        path = Path(state.get('checkpoint', ''))
        return (_file(path) and isinstance(state.get('checkpoint_sha256'), str)
                and self.backend.checkpoint_digest_pin(path) == state['checkpoint_sha256'])

    def validate_complete(self, state, spec, *, require_op_checkpoint=False):
        """Read artifacts, not just a cached success flag; never inspect test for HPO."""
        if not isinstance(state, dict) or state.get('status') != 'complete':
            return False, 'not complete'
        if state.get('identity') != spec['identity']:
            return False, 'task identity differs'
        try:
            output = Path(state['training_output'])
            report_path = Path(state['report'])
            expected = (output / 'op_pretraining_pin.json' if spec['phase'] == 'op' else
                        output / f'seed_{spec["seed"]}_pin' / self.model / f'{spec["split"]}_pin.json')
            if report_path != expected or not _file(report_path):
                return False, 'missing or misplaced report'
            report = self.backend.read_pin(report_path)
            if not isinstance(report, dict):
                return False, 'invalid report object'
            stages = self.backend.read_pin(output / 'stages_pin.json')
            if (not isinstance(stages, list) or not stages
                    or any(not isinstance(s, dict) or not isinstance(s.get('stage_id'), str) for s in stages)):
                return False, 'missing or invalid stage records'
            if spec['phase'] == 'op':
                if (not _finite(state.get('op_val_loss')) or not _finite(report.get('score'))
                        or state['op_val_loss'] != report['score']):
                    return False, 'invalid OP validation loss'
                if (not isinstance(state.get('resolved_op_predictor'), dict)
                        or report.get('resolved_op_predictor') != state['resolved_op_predictor']
                        or report.get('checkpoint') != state.get('checkpoint')
                        or not isinstance(state.get('checkpoint_sha256'), str)):
                    return False, 'invalid OP provenance'
                if require_op_checkpoint and not self.checkpoint_valid(state):
                    return False, 'winning OP checkpoint missing or changed'
                return True, None
            if not isinstance(report, dict) or report.get('split') != spec['split']:
                return False, 'report split differs'
            if spec['phase'] == 'search' and (not _finite(state.get('macro_r2'))
                    or not _finite(report.get('macro_r2')) or state['macro_r2'] != report['macro_r2']):
                return False, 'invalid validation macro R2'
            predictions = Path(state['predictions'])
            prediction_name = report['predictions_file']
            if (not isinstance(prediction_name, str) or Path(prediction_name).name != prediction_name
                    or predictions != report_path.parent / prediction_name or not _file(predictions)):
                return False, 'missing or misplaced predictions'
            with zipfile.ZipFile(predictions) as archive:
                if not _PREDICTION_ARRAYS <= set(archive.namelist()) or archive.testzip() is not None:
                    return False, 'invalid prediction archive'
            if spec['phase'] == 'formal':
                checkpoint = report_path.parent / 'checkpoint_pin.pt'
                if not _file(checkpoint):
                    checkpoint = report_path.parent / 'checkpoint_pin.json'
                    if not _file(checkpoint):
                        return False, 'missing formal checkpoint'
                    metadata = self.backend.read_pin(checkpoint)
                    if not isinstance(metadata, dict):
                        return False, 'invalid formal checkpoint metadata'
                    metrics = metadata.get('metrics', [])
                    if not isinstance(metrics, list) or any(not isinstance(metric, dict) for metric in metrics):
                        return False, 'invalid formal XGBoost metric metadata'
                    for metric in metrics:
                        if metric.get('trained'):
                            name = metric.get('file')
                            if not isinstance(name, str) or Path(name).name != name or not _file(checkpoint.parent / name):
                                return False, 'missing formal XGBoost booster'
            return True, None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError,
                NotImplementedError, EOFError, zipfile.BadZipFile):
            return False, 'unreadable or incomplete task artifacts'

    def recoverable(self, output, spec):
        """Check small identity records before allowing the old worker to resume."""
        try:
            output = Path(output)
            names = ('run', 'config', 'preprocessing', 'cohort', 'manifest')
            values = {name: self.backend.read_pin(output / f'{name}_pin.json') for name in names}
            run = values['run']
            manifest = self.backend.read_pin(self.campaign / 'data_pin/manifest_pin.json')
            expected_cohort = {key: sorted(manifest[key]) for key in ('train', 'val', 'test', 'ood', 'labeled_train')}
            return (run.get('granularity') == 'pin' and self.model in run.get('models', [])
                    and spec['seed'] in run.get('seeds', [])
                    and bool(run.get('smoke', False)) == bool(self.record['smoke'])
                    and bool(run.get('single_search', False)) == bool(self.record.get('single_search', False))
                    and bool(run.get('joint', False)) == (not bool(self.record.get('single_search', False)))
                    and run.get('evaluation_splits') == [spec['split']]
                    and run.get('dataset_fingerprint') == self.ready.get('dataset_fingerprint')
                    and isinstance(values['config'], dict)
                    and values['preprocessing'].get('granularity') == 'pin'
                    and values['manifest'] == manifest and values['cohort'] == expected_cohort)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def clean_attempts(self, state, spec, *, fresh=False):
        if not isinstance(state.get('attempts'), list):
            state['repair_invalid_attempts'] = _json_safe(state.get('attempts'))
            state['attempts'] = []
        for i, attempt in enumerate(state['attempts']):
            if not isinstance(attempt, dict):
                attempt = dict(repair_invalid_attempt=attempt)
                state['attempts'][i] = attempt
            if fresh or not self.recoverable(attempt.get('output', ''), spec):
                original = attempt.get('repair_original_output', attempt.get('output'))
                attempt['repair_original_output'] = original
                attempt['output'] = str(spec['root'] / 'repair_no_resume_pin' / f'attempt_{i + 1:03d}_pin')
        return state

    def quarantine_rejected_resume(self, state, spec):
        attempts = state.get('attempts', [])
        if not attempts or state.get('status') != 'failed':
            return
        latest = attempts[-1]
        source = latest.get('resume_from')
        if source and not self.recoverable(latest.get('output', ''), spec):
            for i, attempt in enumerate(attempts[:-1]):
                if attempt.get('output') == source:
                    attempt['repair_original_output'] = source
                    attempt['output'] = str(spec['root'] / 'repair_no_resume_pin' / f'attempt_{i + 1:03d}_pin')
            state.setdefault('repair_resume_rejections', []).append(dict(source=source,
                reason='resume failed before producing valid run metadata; next attempt starts fresh'))
            self.backend.atomic_pin(spec['root'] / 'status_pin.json', state)

    def archive_task(self, spec, reason):
        root = spec['root']
        if root.exists():
            archive = self.state_root / 'archives_pin' / f'{spec["phase"]}_{spec["task_id"]}_{uuid.uuid4().hex}_pin'
            archive.parent.mkdir(parents=True, exist_ok=True)
            root.rename(archive)
            self.audit['decisions'].append(dict(phase=spec['phase'], task=spec['task_id'], reason=reason,
                                                archived=str(archive), timestamp=time.time()))

    def initialize(self, spec, allow_import):
        root, status_path = spec['root'], spec['root'] / 'status_pin.json'
        marker_path = root / 'repair_initialization_pin.json'
        marker = self.read_optional(marker_path)
        if marker_path.is_file() and not isinstance(marker, dict):
            raise ValueError(f'Corrupt repair initialization marker: {marker_path}')
        if marker and (marker.get('identity') != spec['identity'] or marker.get('generation') != spec['generation']):
            self.archive_task(spec, 'selected provenance changed; fresh task generation')
            marker = None
        existing = self.read_optional(status_path)
        if status_path.is_file() and not isinstance(existing, dict):
            raise ValueError(f'Corrupt repair task status: {status_path}')
        if existing is not None and existing.get('identity') != spec['identity']:
            raise ValueError(f'Corrupt repair task identity: {status_path}')
        if marker is None:
            old_path = spec['original_root'] / 'status_pin.json'
            old = self.read_optional(old_path) if allow_import and self.imports_allowed and existing is None else None
            compatible = isinstance(old, dict) and old.get('identity') == spec['identity']
            initial = _json_safe(copy.deepcopy(old)) if compatible else None
            if initial is not None:
                initial.setdefault('attempts', [])
                self.clean_attempts(initial, spec)
            marker = dict(version=1, identity=spec['identity'], generation=spec['generation'],
                original_status=str(old_path), original_imported=compatible,
                original_status_exists=old_path.is_file(),
                initial_attempt_count=len(initial.get('attempts', [])) if initial else 0,
                initialization='pending', initial_status=initial,
                import_reason=('compatible original task' if compatible else
                               'original reuse disallowed' if not allow_import or not self.imports_allowed else
                               'original task missing or incompatible'))
            self.backend.atomic_pin(marker_path, marker)
        if marker.get('initialization') == 'pending':
            if not status_path.is_file() and marker.get('initial_status') is not None:
                self.backend.atomic_pin(status_path, marker['initial_status'])
            marker.pop('initial_status', None)
            marker['initialization'] = 'complete'
            self.backend.atomic_pin(marker_path, marker)
        if not status_path.is_file():
            state = dict(identity=spec['identity'], attempts=[], status='not_started',
                         seed=spec['seed'], model=self.model, split=spec['split'])
            if spec['phase'] == 'op':
                state['task_kind'] = 'op_pretraining'
            self.backend.atomic_pin(status_path, state)
        state = self.read_optional(status_path)
        self.audit['tasks'][spec['key']] = dict(
            root=str(root), original_status=marker['original_status'],
            original_imported=marker['original_imported'], import_reason=marker['import_reason'],
            original_status_exists=marker.get('original_status_exists', marker['original_imported']),
            initial_attempt_count=marker['initial_attempt_count'],
            attempts=len((state or {}).get('attempts', [])), status=(state or {}).get('status', 'not_started'))
        return state

    def update_task(self, spec, state, reason=None):
        item = self.audit['tasks'][spec['key']]
        item.update(status=state.get('status', 'not_started'), attempts=len(state.get('attempts', [])),
                    training_output=state.get('training_output'), validation_error=reason)
        item['repair_attempts'] = max(0, item['attempts'] - item['initial_attempt_count'])
        item['disposition'] = ('reused_original' if item['original_imported'] and item['repair_attempts'] == 0
                               and state.get('status') == 'complete' else
                               'rerun' if item['original_status_exists'] else 'new')
        self.write_audit()

    def rows(self, specs, states):
        key = 'op_val_loss' if specs[0]['phase'] == 'op' else 'macro_r2'
        return [dict(trial=s['task_id'], parameters=s.get('parameters', {}),
                     status=states.get(s['task_id'], {}).get('status', 'not_started'),
                     **{key: states.get(s['task_id'], {}).get(key)}) for s in specs]

    def sweep(self, specs, *, allow_import, required_checkpoints=()):
        if not specs:
            raise ValueError(f'{self.model}: empty eligible search/formal task list')
        states = {s['task_id']: self.initialize(s, allow_import) or {} for s in specs}
        phase = specs[0]['phase']
        table = (self.campaign / ('op_search_pin' if phase == 'op' else 'search_pin') /
                 self.model / 'trials_pin.json') if phase != 'formal' else None
        rounds = 0
        while True:
            pending = []
            for spec in specs:
                state = states[spec['task_id']]
                valid, reason = self.validate_complete(state, spec,
                    require_op_checkpoint=spec['task_id'] in required_checkpoints)
                if valid:
                    self.update_task(spec, state)
                    continue
                if state.get('status') == 'complete':
                    state.update(status='failed', repair_validation_error=reason)
                    self.clean_attempts(state, spec, fresh=True)
                    self.backend.atomic_pin(spec['root'] / 'status_pin.json', state)
                elif state:
                    self.clean_attempts(state, spec)
                    self.backend.atomic_pin(spec['root'] / 'status_pin.json', state)
                pending.append(spec)
            if table:
                self.backend.atomic_pin(table, self.rows(specs, states))
            if not pending:
                return states
            if self.max_rounds and rounds >= self.max_rounds:
                detail = {s['task_id']: states[s['task_id']].get('repair_validation_error',
                          states[s['task_id']].get('error', states[s['task_id']].get('status', 'missing'))) for s in pending}
                self.audit.update(status='incomplete', pending_phase=phase, pending=detail)
                self.write_audit()
                raise RuntimeError(f'{self.model}: repair reached max_rounds={self.max_rounds}; pending {phase} tasks: {detail}')
            if rounds:
                time.sleep(self.retry_delay)
            rounds += 1
            for spec in pending:
                print(f'Repair {phase} {self.model} {spec["task_id"]}, sweep {rounds}', flush=True)
                extra = {'op_pretrain_only': True} if phase == 'op' else {}
                if spec['op_checkpoint'] is not None:
                    extra['pretrained_op_checkpoint'] = spec['op_checkpoint']
                # Identity/config errors are fatal. Process failures are represented
                # by the original worker's failed status and retried next sweep.
                state = self.backend.run_task_pin(self.campaign, self.model, spec['seed'], spec['config'],
                    spec['root'], spec['split'], **extra)
                states[spec['task_id']] = state
                self.quarantine_rejected_resume(state, spec)
                valid, reason = self.validate_complete(state, spec,
                    require_op_checkpoint=spec['task_id'] in required_checkpoints)
                if state.get('status') == 'complete' and not valid:
                    state.update(status='failed', repair_validation_error=reason)
                    self.clean_attempts(state, spec, fresh=True)
                    self.backend.atomic_pin(spec['root'] / 'status_pin.json', state)
                self.update_task(spec, state, reason)
                if table:
                    self.backend.atomic_pin(table, self.rows(specs, states))

    def phase_specs(self, phase, trials, *, checkpoint=None, generation=None):
        ids = [t['id'] for t in trials]
        if len(ids) != len(set(ids)):
            raise ValueError(f'{self.model}: duplicate saved {phase} trial IDs')
        specs = []
        for trial in trials:
            spec = self.spec(phase, trial['id'], trial['config'], self.record['protocol']['search_seed'],
                             op_checkpoint=checkpoint, generation=generation)
            spec['parameters'] = trial['parameters']
            specs.append(spec)
        return specs

    def run(self):
        selected_op, op_changed, op_provenance = None, False, None
        if 'op_search' in self.plan:
            op_specs = self.phase_specs('op', self.plan['op_search']['trials'])
            states = self.sweep(op_specs, allow_import=True)
            while True:
                winner = min(op_specs, key=lambda s: (states[s['task_id']]['op_val_loss'], s['task_id']))
                state = states[winner['task_id']]
                if self.checkpoint_valid(state):
                    break
                states = self.sweep(op_specs, allow_import=True, required_checkpoints={winner['task_id']})
            selected_op = dict(model=self.model, trial=winner['task_id'],
                op_predictor=state['resolved_op_predictor'], validation_loss=state['op_val_loss'],
                selection='OP validation only; normalized field MSE',
                search_seed=self.record['protocol']['search_seed'], checkpoint=state['checkpoint'],
                checkpoint_sha256=state['checkpoint_sha256'], source_digest=self.record['source_digest'],
                search_summary=dict(policy='all_eligible_trials_complete_finite_validation',
                                    total_trials=len(op_specs), successful_trials=len(op_specs), excluded_trial_ids=[]))
            old_op = self.read_optional(self.original / 'selected_op_pin' / f'{self.model}.json') or {}
            op_provenance = dict(op_predictor=selected_op['op_predictor'],
                checkpoint_sha256=selected_op['checkpoint_sha256'], source_digest=selected_op['source_digest'],
                search_seed=selected_op['search_seed'])
            old_provenance = {key: old_op.get(key) for key in op_provenance}
            op_changed = self.backend.digest_pin(old_provenance) != self.backend.digest_pin(op_provenance)
            self.audit.update(op_changed=op_changed, original_op_trial=old_op.get('trial'), op_trial=selected_op['trial'])
            self.decision('op', dict(provenance=op_provenance, changed_from_original=op_changed))
            self.backend.atomic_pin(self.campaign / 'selected_op_pin' / f'{self.model}.json', selected_op)
        else:
            self.audit['op_changed'] = False
        candidates, skipped = [], []
        for trial in self.plan['trials']:
            config = (self.backend.with_selected_op_pin(self.model, trial, selected_op['op_predictor'])
                      if selected_op else copy.deepcopy(trial['config']))
            if config is None:
                skipped.append(dict(trial=trial['id'], parameters=trial['parameters'],
                    reason='DeepGEN downstream encoder differs from selected pretrained encoder'))
            else:
                candidates.append({**trial, 'config': config})
        self.backend.atomic_pin(self.campaign / 'search_pin' / self.model / 'conditional_skipped_pin.json', skipped)
        if not candidates:
            raise ValueError(f'{self.model}: no downstream candidate matches selected OP encoder')
        specs = self.phase_specs('search', candidates,
            checkpoint=selected_op['checkpoint'] if selected_op else None, generation=op_provenance)
        states = self.sweep(specs, allow_import=not op_changed)
        winner = min(specs, key=lambda s: (-states[s['task_id']]['macro_r2'], s['task_id']))
        selection = dict(model=self.model, config=winner['config'], trial=winner['task_id'],
            validation_macro_r2=states[winner['task_id']]['macro_r2'], selection='validation only',
            search_seed=self.record['protocol']['search_seed'], source_digest=self.record['source_digest'],
            configuration_digest=self.backend.digest_pin(winner['config']),
            search_summary=dict(policy='all_eligible_trials_complete_finite_validation',
                total_trials=len(specs), successful_trials=len(specs), excluded_trial_ids=[]))
        if selected_op:
            selection['op_selection'] = dict(trial=selected_op['trial'], validation_loss=selected_op['validation_loss'],
                config_path=str(self.campaign / 'selected_op_pin' / f'{self.model}.json'),
                formal_seed_policy='retrain OP and downstream from scratch per seed')
        old = self.read_optional(self.original / 'selected_pin' / f'{self.model}.json') or {}
        old_config = old.get('config')
        config_changed = (not isinstance(old_config, dict)
            or self.backend.digest_pin(old_config) != selection['configuration_digest']
            or old.get('configuration_digest') != self.backend.digest_pin(old_config)
            or old.get('source_digest') != self.record['source_digest'])
        reuse_formal = self.imports_allowed and not op_changed and not config_changed
        self.audit.update(configuration_changed=config_changed, formal_reuse_allowed=reuse_formal,
            new_best=op_changed or config_changed,
            original_downstream_trial=old.get('trial'), downstream_trial=selection['trial'],
            configuration_digest=selection['configuration_digest'])
        self.decision('downstream', dict(configuration_digest=selection['configuration_digest'],
            op_provenance=op_provenance, changed_from_original=config_changed,
            formal_reuse_allowed=reuse_formal))
        self.backend.atomic_pin(self.campaign / 'selected_pin' / f'{self.model}.json', selection)
        seeds = self.record['protocol']['seeds']
        if (not seeds or len(seeds) != len(set(seeds))
                or any(type(seed) is not int or seed < 0 for seed in seeds)):
            raise ValueError('Saved formal seeds must be distinct nonnegative integers')
        formal = [self.spec('formal', f'seed_{seed}_pin', selection['config'], seed,
                           generation=op_provenance) for seed in seeds]
        self.sweep(formal, allow_import=reuse_formal)
        self.audit.update(status='complete', completed_unix=time.time(), selected_op=selected_op,
            selected=selection, formal_seeds=seeds)
        self.audit['task_counts'] = {kind: sum(item.get('disposition') == kind for item in self.audit['tasks'].values())
                                    for kind in ('reused_original', 'rerun', 'new')}
        self.audit.pop('pending', None)
        self.audit.pop('pending_phase', None)
        self.write_audit()
        return self.audit


def repair_model_pin(campaign, index, backend, *, max_rounds=0, retry_delay=30):
    """Repair every planned trial, then reuse or freshly train the saved seeds.

    ``max_rounds=0`` retries failed task sweeps until complete. A positive limit
    applies per phase invocation and raises with pending task IDs. Selection is
    never locked from a partial grid. Original artifacts are only read.
    """
    if type(max_rounds) is not int or max_rounds < 0:
        raise ValueError('max_rounds must be a nonnegative integer')
    if not _finite(retry_delay) or retry_delay < 0:
        raise ValueError('retry_delay must be finite and nonnegative')
    campaign = Path(campaign).resolve()
    record = backend.read_pin(campaign / 'campaign_pin.json')
    original = Path(record['repair_pin']['original_campaign']).resolve()
    if campaign == original or campaign.is_relative_to(original) or original.is_relative_to(campaign):
        raise ValueError('Repair and original campaigns must have separate directories')
    if record.get('storage', {}).get('mode') != 'full':
        raise ValueError('Repair requires full storage; retention must never touch original artifacts')
    original_record = backend.read_pin(original / 'campaign_pin.json')
    for key in ('source_digest', 'protocol', 'smoke'):
        if record.get(key) != original_record.get(key):
            raise ValueError(f'Repair must preserve original {key}')
    if bool(record.get('single_search', False)) != bool(original_record.get('single_search', False)):
        raise ValueError('Repair must preserve original single/joint protocol')
    plan = backend.read_pin(campaign / 'plan_pin.json')
    if backend.digest_pin(plan) != backend.digest_pin(backend.read_pin(original / 'plan_pin.json')):
        raise ValueError('Repair must use the complete original grid/configuration plan')
    if hasattr(backend, 'verify_snapshot_pin'):
        backend.verify_snapshot_pin(campaign)
    if type(index) is not int or not 0 <= index < len(record['models']):
        raise ValueError('Invalid saved model index')
    model = _name(record['models'][index])
    if model not in original_record['models'] or model not in plan:
        raise ValueError('Repair model is absent from the original campaign')
    with backend.lock_pin(campaign / 'locks_pin' / f'{model}.lock'):
        repair = _Repair(campaign, model, backend, record, original, plan[model], max_rounds, retry_delay)
        try:
            return repair.run()
        except BaseException as error:
            repair.audit.update(status='incomplete', error=f'{type(error).__name__}: {error}')
            repair.write_audit()
            raise
