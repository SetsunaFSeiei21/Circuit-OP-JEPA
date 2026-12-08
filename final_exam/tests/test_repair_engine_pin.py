"""Repair locked HPO using the real worker state protocol and isolated fit fixtures."""
import copy
import contextlib
import io
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from final_exam.common import repair_engine_pin as repair
from final_exam.multi_circuit import worker_pin as worker
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin, read_pin


SEEDS = [17, 29, 43, 102, 2026, 3407]


def file_bytes(root):
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob('*') if path.is_file()}


class SavedRun:
    """Historical worker output, including absolute references into the original."""

    def __init__(self, root, monkeypatch, *, op=False, seeds=SEEDS):
        self.original = root / 'original_pin'
        self.campaign = root / 'repair_pin'
        self.model = 'device_op_cascade_pin' if op else 'mlp_pin'
        self.op = op
        self.seeds = list(seeds)
        self.calls = []
        self.failures = set()
        self.scores = {'op': {'a': .2, 'b': .5, 'c': .7},
                       'val': {'a': .8, 'b': .5, 'c': .6}}
        self.remaining_failures = {}
        self.interrupt_after = None
        self.checkpoint_suffix = ''
        base = dict(model={'ffn_dim': 8}, op_predictor={'candidate': 'a'})
        trials, op_trials = [], []
        for index, key in enumerate('abc'):
            cfg = copy.deepcopy(base)
            cfg['model']['ffn_dim'] = 8 * (index + 1)
            trials.append(dict(id=f'trial_{key}_pin',
                parameters={'model.ffn_dim': cfg['model']['ffn_dim']}, config=cfg))
            op_cfg = copy.deepcopy(base)
            op_cfg['op_predictor']['candidate'] = key
            op_trials.append(dict(id=f'trial_{key}_pin',
                parameters={'op_predictor.candidate': key}, config=op_cfg))
        item = dict(config=base, trials=trials)
        if op:
            item['op_search'] = dict(trials=op_trials)
        self.plan = {self.model: item}
        self.record = dict(models=[self.model], protocol=dict(search_seed=11, seeds=self.seeds),
            source_files={}, source_digest=digest_pin({}), plan_digest=digest_pin(self.plan),
            single_search=True, smoke=True, fixed_config=False, device='cpu',
            log_dir=str(root / 'original_logs_pin'), storage={'mode': 'full'})
        atomic_pin(self.original / 'campaign_pin.json', self.record)
        atomic_pin(self.original / 'plan_pin.json', self.plan)
        atomic_pin(self.original / 'data_pin/ready_pin.json', {'artifact_digests': {}})
        monkeypatch.setattr(worker.subprocess, 'run', self.fit)

    def fit(self, command, **kwargs):
        task_path = Path(command[-1])
        task = read_pin(task_path)
        phase = 'op' if task.get('op_pretrain_only') else task['split']
        key = str(task['seed']) if phase == 'test' else task_path.parent.parent.name[6:-4]
        task['config_value'] = read_pin(task['config'])
        self.calls.append((phase, key, task))
        if self.interrupt_after == len(self.calls):
            raise KeyboardInterrupt('simulated scheduler interruption')
        output = Path(task['output'])
        output.mkdir(parents=True, exist_ok=True)
        # A failed attempt has enough metadata to resume if its identity still matches.
        for name in ('run', 'config', 'preprocessing', 'cohort', 'manifest'):
            atomic_pin(output / f'{name}_pin.json', task['config_value'] if name == 'config' else {})
        pair = (phase, key)
        remaining = self.remaining_failures.get(pair, 0)
        if pair in self.failures or remaining:
            if remaining:
                self.remaining_failures[pair] -= 1
            kwargs['stdout'].write('simulated failed fit\n')
            return SimpleNamespace(returncode=1)
        directory = output / f'seed_{task["seed"]}_pin' / self.model
        directory.mkdir(parents=True)
        checkpoint = directory / 'checkpoint_pin.pt'
        checkpoint.write_bytes((f'checkpoint {phase} {key} '
            + json.dumps(task['config_value'], sort_keys=True) + self.checkpoint_suffix).encode())
        atomic_pin(output / 'stages_pin.json', [dict(stage_id=f'{self.model}/fixture',
            wall_seconds=1., optimizer_steps=1, seed=task['seed'])])
        if phase == 'op':
            report = dict(score=self.scores[phase][key], checkpoint=str(checkpoint),
                          resolved_op_predictor=task['config_value']['op_predictor'])
            report_path = output / 'op_pretraining_pin.json'
        else:
            predictions = directory / f'{phase}_predictions_pin.npz'
            np.savez_compressed(predictions, prediction=np.array([[1.], [2.]]),
                truth=np.array([[1.], [2.]]), mask=np.ones((2, 1), dtype=bool),
                normalized_prediction=np.array([[1.], [2.]]),
                normalized_truth=np.array([[1.], [2.]]),
                circuit_id=np.asarray(['synthetic_0', 'synthetic_0']),
                sample_id=np.asarray(['sample_a', 'sample_b']), metric_names=np.asarray(['gain']))
            report = dict(split=phase,
                macro_r2=self.scores[phase][key] if phase == 'val' else .7,
                predictions_file=predictions.name)
            report_path = directory / f'{phase}_pin.json'
        report_path.write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    def root(self, phase, key, *, original=False):
        campaign = self.original if original else self.campaign
        if phase == 'test':
            return campaign / 'training_pin' / f'seed_{key}_pin' / self.model
        directory = 'op_search_pin' if phase == 'op' else 'search_pin'
        return campaign / directory / self.model / f'trial_{key}_pin'

    def state(self, phase, key, *, original=False):
        return read_pin(self.root(phase, key, original=original) / 'status_pin.json')

    def selected(self, *, op=False, original=False):
        campaign = self.original if original else self.campaign
        return read_pin(campaign / ('selected_op_pin' if op else 'selected_pin') / f'{self.model}.json')

    def historical_task(self, phase, key, *, failed=False):
        seed = int(key) if phase == 'test' else 11
        if phase == 'test':
            cfg = self.selected(original=True)['config']
        else:
            items = self.plan[self.model]['op_search']['trials'] if phase == 'op' else self.plan[self.model]['trials']
            cfg = copy.deepcopy(next(t['config'] for t in items if t['id'] == f'trial_{key}_pin'))
        options = {'op_pretrain_only': True} if phase == 'op' else {}
        if self.op and phase == 'val':
            selected = self.selected(op=True, original=True)
            cfg['op_predictor'] = selected['op_predictor']
            options['pretrained_op_checkpoint'] = selected['checkpoint']
        if failed:
            self.failures.add((phase, str(key)))
        result = worker.run_task_pin(self.original, self.model, seed, cfg,
            self.root(phase, key, original=True), 'val' if phase == 'op' else phase, **options)
        self.failures.discard((phase, str(key)))
        return result

    def historical_selection(self, key='a', *, op=False):
        if op:
            state = self.state('op', key, original=True)
            selected = dict(model=self.model, trial=f'trial_{key}_pin',
                op_predictor=state['resolved_op_predictor'], validation_loss=state['op_val_loss'],
                checkpoint=state['checkpoint'], checkpoint_sha256=state['checkpoint_sha256'],
                source_digest=self.record['source_digest'], search_seed=11)
        else:
            trial = next(t for t in self.plan[self.model]['trials'] if t['id'] == f'trial_{key}_pin')
            cfg = copy.deepcopy(trial['config'])
            if self.op:
                selected_op = self.selected(op=True, original=True)
                cfg['op_predictor'] = selected_op['op_predictor']
            selected = dict(model=self.model, trial=trial['id'], config=cfg,
                configuration_digest=digest_pin(cfg), validation_macro_r2=self.scores['val'][key],
                source_digest=self.record['source_digest'], search_seed=11,
                search_summary=dict(total_trials=3, successful_trials=2,
                    excluded_trial_ids=['trial_b_pin']))
            if self.op:
                selected['op_selection'] = dict(trial=selected_op['trial'],
                    config_path=str(self.original / 'selected_op_pin' / f'{self.model}.json'))
        atomic_pin(self.original / ('selected_op_pin' if op else 'selected_pin') / f'{self.model}.json', selected)

    def baseline(self, *, formal=(17,), failed_formal=(29,), missing_trial='c'):
        if self.op:
            for key in 'abc':
                self.historical_task('op', key, failed=key == 'b')
            self.historical_selection(op=True)
        for key in 'abc':
            if key != missing_trial:
                self.historical_task('val', key, failed=key == 'b')
        self.historical_selection()
        for seed in formal:
            self.historical_task('test', str(seed))
        for seed in failed_formal:
            self.historical_task('test', str(seed), failed=True)
        self.start_repair()

    def start_repair(self):
        self.campaign.mkdir(exist_ok=True)
        shutil.copy2(self.original / 'plan_pin.json', self.campaign / 'plan_pin.json')
        shutil.copytree(self.original / 'data_pin', self.campaign / 'data_pin', dirs_exist_ok=True)
        record = copy.deepcopy(self.record)
        record.update(repair_pin={'original_campaign': str(self.original)},
                      log_dir=str(self.campaign.parent / 'repair_logs_pin'))
        atomic_pin(self.campaign / 'campaign_pin.json', record)
        self.before = file_bytes(self.original)
        self.calls.clear()

    def run(self, rounds=1):
        return repair.repair_model_pin(self.campaign, 0, worker, max_rounds=rounds, retry_delay=0)

    def phases(self, phase):
        return [key for kind, key, _ in self.calls if kind == phase]

    def unchanged_original(self):
        assert file_bytes(self.original) == self.before


def test_unchanged_winner_repairs_excluded_and_absent_trials_then_only_missing_saved_seeds(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline()
    audit = run.run()
    assert run.phases('val') == ['b', 'c']
    assert run.phases('test') == [str(seed) for seed in SEEDS if seed != 17]
    assert run.selected()['trial'] == 'trial_a_pin'
    assert audit['status'] == 'complete'
    assert audit['formal_reuse_allowed'] is True
    assert run.state('test', 17)['training_output'] == run.state('test', 17, original=True)['training_output']
    assert all('pretrained_op_checkpoint' not in task for phase, _, task in run.calls if phase == 'test')
    run.unchanged_original()
    calls = list(run.calls)
    run.run()
    assert run.calls == calls
    run.unchanged_original()


def test_new_hpo_winner_retrains_every_saved_formal_seed_from_scratch(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline(formal=SEEDS, failed_formal=())
    run.scores['val']['b'] = .95
    audit = run.run()
    assert run.selected()['trial'] == 'trial_b_pin'
    assert run.phases('test') == [str(seed) for seed in SEEDS]
    assert all(task['resume_from'] is None for phase, _, task in run.calls if phase == 'test')
    assert audit['configuration_changed'] is True and audit['formal_reuse_allowed'] is False
    run.unchanged_original()


def test_changed_op_winner_retrains_all_downstream_and_all_formal_in_order(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch, op=True)
    run.baseline(formal=SEEDS, failed_formal=(), missing_trial=None)
    run.scores['op']['b'] = .01
    audit = run.run()
    assert run.phases('op') == ['b']
    assert run.phases('val') == ['a', 'b', 'c']
    assert run.phases('test') == [str(seed) for seed in SEEDS]
    assert [phase for phase, _, _ in run.calls] == ['op'] + ['val'] * 3 + ['test'] * 6
    assert run.selected()['config']['model'] == run.selected(original=True)['config']['model']
    assert run.selected(op=True)['trial'] == 'trial_b_pin'
    assert audit['op_changed'] is True and audit['formal_reuse_allowed'] is False
    for phase, _, task in run.calls:
        if phase == 'val':
            assert task['pretrained_op_checkpoint'] == run.selected(op=True)['checkpoint']
            assert task['resume_from'] is None
        elif phase == 'test':
            assert 'pretrained_op_checkpoint' not in task and task['resume_from'] is None
    run.unchanged_original()


@pytest.mark.parametrize('phase', ['op', 'val'])
def test_every_hpo_trial_must_finish_before_dependent_phase_and_resume_retries(tmp_path, monkeypatch, phase):
    run = SavedRun(tmp_path, monkeypatch, op=phase == 'op')
    run.baseline()
    run.failures.add((phase, 'b'))
    with pytest.raises(RuntimeError):
        run.run()
    assert not run.phases('test')
    if phase == 'op':
        assert not run.phases('val')
    run.unchanged_original()
    run.failures.clear()
    before = len(run.calls)
    audit = run.run(rounds=2)
    assert audit['status'] == 'complete'
    repaired = [(kind, key) for kind, key, _ in run.calls[before:]]
    assert repaired.count((phase, 'b')) == 1
    run.unchanged_original()


def test_unlimited_retry_recovers_transient_fit_failure_without_repeating_completed_tasks(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch, seeds=[5, 7])
    run.baseline(formal=(5,), failed_formal=())
    run.remaining_failures[('val', 'b')] = 2
    audit = run.run(rounds=0)
    assert run.phases('val').count('b') == 3
    assert run.phases('val').count('c') == 1
    assert run.phases('test') == ['7']
    assert audit['status'] == 'complete'
    run.unchanged_original()


@pytest.mark.parametrize('invalid', [None, True, '.8', float('nan'), float('inf'), -float('inf')])
def test_complete_state_with_nonfinite_or_non_numeric_validation_is_retrained(tmp_path, monkeypatch, invalid):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline()
    path = run.root('val', 'a', original=True) / 'status_pin.json'
    state = read_pin(path)
    state['macro_r2'] = invalid
    path.write_text(json.dumps(state))
    run.before = file_bytes(run.original)
    run.run()
    assert 'a' in run.phases('val')
    assert run.state('val', 'a')['macro_r2'] == .8
    run.unchanged_original()


@pytest.mark.parametrize('artifact', ['report', 'predictions', 'stages', 'corrupt_predictions', 'checkpoint'])
def test_incomplete_success_artifacts_are_repaired_instead_of_reported_complete(tmp_path, monkeypatch, artifact):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline()
    state = run.state('test', 17, original=True)
    if artifact in ('report', 'predictions'):
        Path(state[artifact]).unlink()
    elif artifact == 'stages':
        (Path(state['training_output']) / 'stages_pin.json').unlink()
    elif artifact == 'checkpoint':
        (Path(state['report']).parent / 'checkpoint_pin.pt').unlink()
    else:
        Path(state['predictions']).write_bytes(b'not an NPZ archive')
    run.before = file_bytes(run.original)
    run.run()
    assert run.phases('test') == [str(seed) for seed in SEEDS]
    run.unchanged_original()


def test_pruned_losing_op_checkpoint_does_not_retrain_valid_completed_trial(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch, op=True)
    run.baseline()
    state = run.state('op', 'c', original=True)
    Path(state['checkpoint']).unlink()
    state['retention'] = dict(policy='lean_op_search_v1', final_checkpoint_retained=False)
    atomic_pin(run.root('op', 'c', original=True) / 'status_pin.json', state)
    run.before = file_bytes(run.original)
    audit = run.run()
    assert run.phases('op') == ['b']
    assert audit['op_changed'] is False
    assert run.phases('test') == [str(seed) for seed in SEEDS if seed != 17]
    run.unchanged_original()


def test_missing_winning_op_checkpoint_is_recovered_before_any_downstream_use(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch, op=True)
    run.baseline()
    Path(run.state('op', 'a', original=True)['checkpoint']).unlink()
    run.checkpoint_suffix = ' recreated bytes'
    run.before = file_bytes(run.original)
    audit = run.run(rounds=2)
    assert 'a' in run.phases('op')
    assert Path(run.selected(op=True)['checkpoint']).is_file()
    assert audit['op_changed'] is True
    assert run.phases('val') == ['a', 'b', 'c']
    assert run.phases('test') == [str(seed) for seed in SEEDS]
    run.unchanged_original()


def test_interrupted_repair_resumes_without_retraining_completed_candidates(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline()
    run.interrupt_after = 2
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert run.phases('val') == ['b', 'c']
    run.interrupt_after = None
    audit = run.run()
    assert run.phases('val') == ['b', 'c', 'c']
    assert audit['status'] == 'complete'
    run.unchanged_original()


def test_interruption_before_later_trial_keeps_all_published_trial_statuses_readable(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline()
    run.interrupt_after = 1
    with pytest.raises(KeyboardInterrupt):
        run.run()
    rows = read_pin(run.campaign / 'search_pin' / run.model / 'trials_pin.json')
    assert {row['trial'] for row in rows} == {f'trial_{key}_pin' for key in 'abc'}
    for row in rows:
        state_path = run.campaign / 'search_pin' / run.model / row['trial'] / 'status_pin.json'
        assert state_path.is_file(), 'partial summaries require status for every published trial'
        assert read_pin(state_path)['status'] in {'not_started', 'running', 'failed', 'complete'}
    assert run.state('val', 'c')['status'] == 'not_started'
    assert not run.phases('test')
    from final_exam.multi_circuit.summarize_pin import export_pin
    export_pin(run.campaign)
    summary = read_pin(run.campaign / 'reports_pin/summary_pin.json')
    assert len(summary['SearchTrials']) == 3
    assert len(summary['RunStatus']) == len(SEEDS)
    assert {row['status'] for row in summary['RunStatus']} == {'not_started'}
    assert (run.campaign / 'reports_pin/summary_pin.xlsx').is_file()
    run.unchanged_original()


def test_validation_ties_are_resolved_by_trial_id_not_plan_order(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    run.plan[run.model]['trials'].reverse()
    run.record['plan_digest'] = digest_pin(run.plan)
    atomic_pin(run.original / 'plan_pin.json', run.plan)
    atomic_pin(run.original / 'campaign_pin.json', run.record)
    run.baseline()
    run.scores['val'].update(b=.8, c=.8)
    run.run()
    assert run.selected()['trial'] == 'trial_a_pin'
    run.unchanged_original()


def test_changed_trial_with_identical_config_reuses_formal_success(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    trials = run.plan[run.model]['trials']
    trials[1]['config'] = copy.deepcopy(trials[0]['config'])
    run.record['plan_digest'] = digest_pin(run.plan)
    atomic_pin(run.original / 'plan_pin.json', run.plan)
    atomic_pin(run.original / 'campaign_pin.json', run.record)
    run.baseline()
    run.scores['val']['b'] = .95
    audit = run.run()
    assert run.selected()['trial'] == 'trial_b_pin'
    assert audit['configuration_changed'] is False
    assert run.phases('test') == [str(seed) for seed in SEEDS if seed != 17]
    run.unchanged_original()


def test_recovered_identical_op_bytes_do_not_invalidate_downstream_or_formal(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch, op=True)
    run.baseline()
    old_checkpoint = run.selected(op=True, original=True)['checkpoint']
    Path(old_checkpoint).unlink()
    run.before = file_bytes(run.original)
    audit = run.run()
    assert run.selected(op=True)['checkpoint'] != old_checkpoint
    assert audit['op_changed'] is False
    assert run.phases('val') == ['b', 'c']
    assert run.phases('test') == [str(seed) for seed in SEEDS if seed != 17]
    run.unchanged_original()


@pytest.mark.parametrize('phase', ['op', 'val'])
@pytest.mark.parametrize('invalid', [None, True, '.8', float('nan'), float('inf')])
def test_invalid_validation_report_is_retrained_even_when_cached_state_is_finite(tmp_path, monkeypatch, phase, invalid):
    run = SavedRun(tmp_path, monkeypatch, op=phase == 'op')
    run.baseline()
    state = run.state(phase, 'a', original=True)
    path = Path(state['report'])
    report = read_pin(path)
    report['score' if phase == 'op' else 'macro_r2'] = invalid
    path.write_text(json.dumps(report))
    run.before = file_bytes(run.original)
    run.run()
    assert 'a' in run.phases(phase)
    run.unchanged_original()


@pytest.mark.parametrize('phase', ['op', 'val'])
def test_malformed_report_container_is_repaired(tmp_path, monkeypatch, phase):
    run = SavedRun(tmp_path, monkeypatch, op=phase == 'op')
    run.baseline()
    Path(run.state(phase, 'a', original=True)['report']).write_text('[]')
    run.before = file_bytes(run.original)
    run.run()
    assert 'a' in run.phases(phase)
    run.unchanged_original()


def test_incomplete_budget_audit_never_publishes_a_partial_winner(tmp_path, monkeypatch):
    run = SavedRun(tmp_path, monkeypatch)
    run.baseline()
    run.failures.add(('val', 'b'))
    with pytest.raises(RuntimeError, match='max_rounds=1'):
        run.run()
    audit = read_pin(run.campaign / 'repair_reports_pin' / f'{run.model}.json')
    assert audit['status'] == 'incomplete'
    assert audit['pending_phase'] == 'search'
    assert 'trial_b_pin' in audit['pending']
    assert not (run.campaign / 'selected_pin' / f'{run.model}.json').exists()
    assert not (run.campaign / 'training_pin').exists()
    run.unchanged_original()


@pytest.mark.parametrize('op_changed', [False, True])
def test_resuming_changed_winner_repair_preserves_its_completed_formal_seeds(tmp_path, monkeypatch, op_changed):
    run = SavedRun(tmp_path, monkeypatch, op=op_changed)
    run.baseline(formal=SEEDS, failed_formal=())
    if op_changed:
        run.scores['op']['b'] = .01
    else:
        run.scores['val']['b'] = .95
    run.failures.add(('test', '29'))
    with pytest.raises(RuntimeError, match='formal'):
        run.run()
    assert run.phases('test') == [str(seed) for seed in SEEDS]
    completed = file_bytes(run.root('test', 17))
    calls = len(run.calls)
    run.failures.clear()
    audit = run.run()
    assert [(phase, key) for phase, key, _ in run.calls[calls:]] == [('test', '29')]
    assert file_bytes(run.root('test', 17)) == completed
    assert audit['status'] == 'complete' and audit['formal_reuse_allowed'] is False
    assert audit['formal_seeds'] == SEEDS
    run.unchanged_original()


@pytest.mark.parametrize('resume_fails', [False, True])
def test_failed_formal_attempt_with_matching_saved_metadata_is_resumable_without_original_writes(tmp_path, monkeypatch, resume_fails):
    run = SavedRun(tmp_path, monkeypatch)
    manifest = dict(train=['train_1'], val=['val_1'], test=['test_1'], ood=[], labeled_train=['train_1'])
    atomic_pin(run.original / 'data_pin/manifest_pin.json', manifest)
    atomic_pin(run.original / 'data_pin/ready_pin.json', dict(dataset_fingerprint='saved_data',
        artifact_digests={'manifest_pin.json': digest_pin(manifest)}))
    run.baseline()
    failed = run.state('test', 29, original=True)
    output = Path(failed['attempts'][-1]['output'])
    atomic_pin(output / 'run_pin.json', dict(granularity='pin', models=[run.model], seeds=[29],
        smoke=True, single_search=True, joint=False, evaluation_splits=['test'],
        dataset_fingerprint='saved_data'))
    atomic_pin(output / 'preprocessing_pin.json', {'granularity': 'pin'})
    atomic_pin(output / 'manifest_pin.json', manifest)
    atomic_pin(output / 'cohort_pin.json', {key: sorted(value) for key, value in manifest.items()})
    run.before = file_bytes(run.original)
    if resume_fails:
        # First replay exits before producing usable run metadata. Retrying the
        # same checkpoint indefinitely would waste the repair job's allocation.
        run.remaining_failures[('test', '29')] = 1
    run.run(rounds=2)
    tasks = [task for phase, seed, task in run.calls if phase == 'test' and seed == '29']
    assert tasks[0]['resume_from'] == str(output)
    assert all(Path(task['output']).is_relative_to(run.campaign) for task in tasks)
    if resume_fails:
        assert len(tasks) == 2 and tasks[1]['resume_from'] is None
        state = run.state('test', 29)
        assert state['repair_resume_rejections']
    else:
        assert len(tasks) == 1
    run.unchanged_original()


def test_real_cpu_mlp_repair_reuses_complete_formal_and_trains_missing_hpo_and_seed(tmp_path, monkeypatch):
    """Execute actual models/optimizers and then validate their saved artifacts."""
    import torch
    from final_exam.tests.test_run_pin import tiny_inputs

    torch.set_num_threads(1)
    _, cfg, data_path, _ = tiny_inputs(tmp_path)
    cfg['final_exam_pin']['model_overrides'] = {}
    model = 'mlp_pin'
    original, campaign = tmp_path / 'original_pin', tmp_path / 'repair_pin'
    trials = [dict(id=f'trial_{key}_pin', parameters={}, config=copy.deepcopy(cfg)) for key in 'ab']
    plan = {model: dict(config=cfg, trials=trials)}
    record = dict(single_search=True, models=[model], protocol=dict(dataset=cfg['dataset'],
        normalization=cfg['normalization'], search_seed=11, seeds=[17, 29],
        selection='circuit_macro_val_r2', baseline=model), source_files={}, source_digest=digest_pin({}),
        plan_digest=digest_pin(plan), canonical_data=str(data_path), code_commit='fixture',
        smoke=True, fixed_config=False, device='cpu', raw_root='', storage={'mode': 'full'},
        log_dir=str(tmp_path / 'original_logs_pin'), hpc_dir=str(tmp_path / 'original_hpc_pin'))
    atomic_pin(original / 'campaign_pin.json', record)
    atomic_pin(original / 'plan_pin.json', plan)
    calls = []

    def train(command, **kwargs):
        task_path = Path(command[-1])
        task = read_pin(task_path)
        calls.append(task)
        with contextlib.redirect_stdout(kwargs['stdout']), contextlib.redirect_stderr(kwargs['stdout']):
            worker.fit_task_pin(task_path)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(worker.subprocess, 'run', train)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        worker.prepare_pin(original)
        winner = worker.run_task_pin(original, model, 11, cfg,
            original / 'search_pin' / model / 'trial_a_pin', 'val')
        atomic_pin(original / 'selected_pin' / f'{model}.json', dict(model=model, config=cfg,
            trial='trial_a_pin', validation_macro_r2=winner['macro_r2'], search_seed=11,
            source_digest=record['source_digest'], configuration_digest=digest_pin(cfg)))
        formal = worker.run_task_pin(original, model, 17, cfg,
            original / 'training_pin/seed_17_pin' / model, 'test')
        campaign.mkdir()
        shutil.copy2(original / 'plan_pin.json', campaign / 'plan_pin.json')
        shutil.copytree(original / 'data_pin', campaign / 'data_pin')
        repair_record = copy.deepcopy(record)
        repair_record.update(repair_pin={'original_campaign': str(original)},
                             log_dir=str(tmp_path / 'repair_logs_pin'))
        atomic_pin(campaign / 'campaign_pin.json', repair_record)
        before = file_bytes(original)
        calls.clear()
        audit = repair.repair_model_pin(campaign, 0, worker, max_rounds=1, retry_delay=0)
    assert audit['status'] == 'complete' and audit['formal_reuse_allowed'] is True
    assert [(task['split'], task['seed']) for task in calls] == [('val', 11), ('test', 29)]
    reused = read_pin(campaign / 'training_pin/seed_17_pin' / model / 'status_pin.json')
    assert reused['training_output'] == formal['training_output']
    trained = read_pin(campaign / 'training_pin/seed_29_pin' / model / 'status_pin.json')
    assert Path(trained['training_output']).is_relative_to(campaign)
    assert all(task['resume_from'] is None for task in calls)
    assert file_bytes(original) == before
    calls.clear()
    repair.repair_model_pin(campaign, 0, worker, max_rounds=1, retry_delay=0)
    assert not calls
    assert file_bytes(original) == before
