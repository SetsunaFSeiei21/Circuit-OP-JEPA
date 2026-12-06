"""Exercise both search entry points with isolated fit subprocess outcomes.

Training is replaced by small report/checkpoint fixtures; the real task state,
selection, retention, formal-seed scheduling and resume code all execute.
"""
import contextlib
import copy
import io
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from final_exam.multi_circuit import worker_pin as worker
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin, read_pin
from final_exam.single_circuit_search import worker_pin as single_worker
from final_exam.single_circuit_search.launch_pin import FORMAT


class SearchRun:
    def __init__(self, root, *, single=False, op=False, lean=True):
        self.single = single
        self.parent = root / 'campaign_pin'
        self.campaign = self.parent / 'circuits_pin/A' if single else self.parent
        self.model = 'device_op_cascade_pin' if op else 'mlp_pin'
        self.fits = []
        self.console = io.StringIO()
        self.failures = {'op': {'trial_a_pin'}, 'val': {'trial_a_pin'}, 'test': set()}
        self.scores = {'op': dict(trial_a_pin=.01, trial_b_pin=.3, trial_c_pin=.1),
                       'val': dict(trial_a_pin=.99, trial_b_pin=.4, trial_c_pin=.8)}
        base = dict(model={'ffn_dim': 8}, op_predictor={'candidate': 'base'})
        trials, op_trials = [], []
        for index, letter in enumerate('abc'):
            cfg = copy.deepcopy(base)
            cfg['model']['ffn_dim'] = 8 * (index + 1)
            trial = f'trial_{letter}_pin'
            trials.append(dict(id=trial, parameters={'model.ffn_dim': cfg['model']['ffn_dim']}, config=cfg))
            cfg = copy.deepcopy(base)
            cfg['op_predictor']['candidate'] = letter
            op_trials.append(dict(id=trial, parameters={'op_predictor.candidate': letter}, config=cfg))
        item = dict(config=base, trials=trials)
        if op:
            item['op_search'] = dict(trials=op_trials)
        plan = {self.model: item}
        record = dict(models=[self.model], protocol=dict(search_seed=11, seeds=[17, 29]),
                      source_files={}, source_digest=digest_pin({}), plan_digest=digest_pin(plan),
                      smoke=True, fixed_config=False, device='cpu', single_search=single,
                      log_dir=str(root / 'logs_pin'), storage={'mode': 'lean' if lean else 'full'})
        atomic_pin(self.campaign / 'campaign_pin.json', record)
        atomic_pin(self.campaign / 'plan_pin.json', plan)
        atomic_pin(self.campaign / 'data_pin/ready_pin.json', {'artifact_digests': {}})
        if single:
            parent_plan = {'A': plan}
            parent_record = dict(format=FORMAT, models=[self.model], circuits=['A'],
                                 children={'A': 'circuits_pin/A'}, source_files={},
                                 child_record_digests={'A': digest_pin(record)},
                                 plan_digest=digest_pin(parent_plan))
            parent_record['campaign_digest'] = digest_pin(parent_record)
            atomic_pin(self.parent / 'campaign_pin.json', parent_record)
            atomic_pin(self.parent / 'plan_pin.json', parent_plan)

    def fit(self, command, **kwargs):
        task_path = Path(command[-1])
        task = read_pin(task_path)
        phase = 'op' if task.get('op_pretrain_only') else task['split']
        candidate = str(task['seed']) if phase == 'test' else task_path.parent.parent.name
        self.fits.append((phase, candidate, task))
        if candidate in self.failures[phase]:
            kwargs['stdout'].write('simulated failed fit\n')
            return SimpleNamespace(returncode=-4 if phase == 'op' else 1)
        output = Path(task['output'])
        directory = output / f'seed_{task["seed"]}_pin' / self.model
        directory.mkdir(parents=True)
        checkpoint = directory / 'checkpoint_pin.pt'
        checkpoint.write_bytes(f'checkpoint fixture {phase} {candidate}'.encode())
        atomic_pin(output / 'stages_pin.json', [])
        if phase == 'op':
            report = dict(score=self.scores[phase][candidate], checkpoint=str(checkpoint),
                          resolved_op_predictor=read_pin(task['config'])['op_predictor'])
            report_path = output / 'op_pretraining_pin.json'
        else:
            predictions = directory / f'{phase}_predictions_pin.npz'
            predictions.write_bytes(b'nonempty predictions fixture')
            report = dict(split=phase, macro_r2=self.scores[phase][candidate] if phase == 'val' else .7,
                          predictions_file=predictions.name)
            report_path = directory / f'{phase}_pin.json'
        # Deliberately permit NaN here to exercise rejection of malformed fit reports.
        report_path.write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    def run(self, mode='all'):
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(self.console))
            stack.enter_context(contextlib.redirect_stderr(self.console))
            stack.enter_context(patch.object(worker.subprocess, 'run', side_effect=self.fit))
            if self.single:
                stack.enter_context(patch.object(single_worker, 'prepare_pin'))
                stack.enter_context(patch('final_exam.multi_circuit.summarize_pin.export_pin'))
                stack.enter_context(patch('final_exam.single_circuit_search.summarize_pin.export_pin'))
                single_worker.run_circuit_pin(self.parent, 0, mode)
            else:
                worker.model_worker_pin(self.campaign, 0, mode)

    def selection_path(self, op=False):
        return self.campaign / ('selected_op_pin' if op else 'selected_pin') / f'{self.model}.json'

    def trials(self, op=False):
        return read_pin(self.campaign / ('op_search_pin' if op else 'search_pin') / self.model / 'trials_pin.json')


class PartialSearchTests(unittest.TestCase):
    def make_run(self, **kwargs):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return SearchRun(Path(temporary.name), **kwargs)

    def test_partial_failures_select_best_and_train_all_formal_seeds_in_both_entry_points(self):
        for single, op, lean in itertools.product((False, True), repeat=3):
            with self.subTest(single=single, op=op, lean=lean):
                run = self.make_run(single=single, op=op, lean=lean)
                run.run()
                selected = read_pin(run.selection_path())
                self.assertEqual(selected['trial'], 'trial_c_pin')
                self.assertEqual(selected['validation_macro_r2'], .8)
                self.assertEqual(selected['config']['model']['ffn_dim'], 24)
                self.assertEqual(selected['search_summary']['total_trials'], 3)
                self.assertEqual(selected['search_summary']['successful_trials'], 2)
                self.assertEqual(selected['search_summary']['excluded_trial_ids'], ['trial_a_pin'])
                self.assertEqual([row['status'] for row in run.trials()], ['failed', 'complete', 'complete'])
                formal = [task for phase, _, task in run.fits if phase == 'test']
                self.assertEqual([task['seed'] for task in formal], [17, 29])
                self.assertTrue(all('pretrained_op_checkpoint' not in task for task in formal))
                self.assertIn('selection uses 2/3 trials', run.console.getvalue())
                if single:
                    self.assertEqual(read_pin(run.campaign / 'status_pin.json')['status'], 'complete')
                if op:
                    selected_op = read_pin(run.selection_path(op=True))
                    self.assertEqual(selected_op['trial'], 'trial_c_pin')
                    self.assertEqual(selected_op['validation_loss'], .1)
                    self.assertEqual(selected_op['search_summary']['excluded_trial_ids'], ['trial_a_pin'])
                    self.assertEqual(selected['config']['op_predictor'], selected_op['op_predictor'])
                    self.assertTrue(Path(selected_op['checkpoint']).is_file())
                before = list(run.fits)
                run.run()
                self.assertEqual(run.fits, before, 'resume must not retrain excluded or completed tasks')

    def test_all_failed_phase_stops_dependent_training(self):
        for single, phase in itertools.product((False, True), ('op', 'val')):
            with self.subTest(single=single, phase=phase):
                run = self.make_run(single=single, op=phase == 'op')
                run.failures[phase] = {f'trial_{letter}_pin' for letter in 'abc'}
                with self.assertRaises(RuntimeError):
                    run.run()
                self.assertEqual([kind for kind, _, _ in run.fits], [phase] * 3)
                self.assertFalse(run.selection_path().exists())
                self.assertFalse(run.selection_path(op=True).exists())
                self.assertTrue(all(row['status'] == 'failed' for row in run.trials(op=phase == 'op')))
                if single:
                    self.assertEqual(read_pin(run.campaign / 'status_pin.json')['status'], 'failed')

    def test_invalid_scores_are_failed_and_excluded_in_both_stages(self):
        for op, invalid in itertools.product((False, True), (None, float('nan'), float('inf'), -float('inf'), True, '.9')):
            with self.subTest(op=op, invalid=invalid):
                run = self.make_run(op=op)
                phase = 'op' if op else 'val'
                run.failures[phase].clear()
                run.scores[phase]['trial_a_pin'] = invalid
                run.run()
                self.assertEqual(run.trials(op=op)[0]['status'], 'failed')
                self.assertEqual(read_pin(run.selection_path(op=op))['trial'], 'trial_c_pin')

    def test_no_valid_score_cannot_select_a_winner(self):
        for op in (False, True):
            with self.subTest(op=op):
                run = self.make_run(op=op)
                phase = 'op' if op else 'val'
                run.failures[phase].clear()
                run.scores[phase] = dict(trial_a_pin=None, trial_b_pin=float('nan'), trial_c_pin=float('inf'))
                with self.assertRaisesRegex(RuntimeError, 'no successful .* trials'):
                    run.run()
                self.assertFalse(run.selection_path().exists())
                self.assertFalse(any(kind == 'test' for kind, _, _ in run.fits))

    def test_negative_and_zero_r2_are_valid_and_ties_use_trial_id(self):
        for single, values in itertools.product((False, True), ((-.3, -.3), (0., -.1))):
            with self.subTest(single=single, values=values):
                run = self.make_run(single=single)
                run.scores['val'].update(trial_b_pin=values[0], trial_c_pin=values[1])
                run.run('search')
                self.assertEqual(read_pin(run.selection_path())['trial'], 'trial_b_pin')
                self.assertFalse(any(kind == 'test' for kind, _, _ in run.fits))

    def test_locked_op_survives_all_downstream_failures_and_resume(self):
        for single in (False, True):
            with self.subTest(single=single):
                run = self.make_run(single=single, op=True)
                run.failures['val'] = {f'trial_{letter}_pin' for letter in 'abc'}
                with self.assertRaises(RuntimeError):
                    run.run()
                locked = run.selection_path(op=True).read_bytes()
                self.assertFalse(run.selection_path().exists())
                run.fits.clear()
                run.failures['op'].clear()  # This better OP candidate must not be retried after locking.
                run.failures['val'] = {'trial_a_pin'}
                run.run()
                self.assertTrue(all(phase != 'op' for phase, _, _ in run.fits))
                self.assertEqual(run.selection_path(op=True).read_bytes(), locked)
                self.assertEqual(read_pin(run.selection_path())['config']['op_predictor']['candidate'], 'c')

    def test_formal_failure_resume_keeps_selection_and_retries_only_failed_seed(self):
        for single in (False, True):
            with self.subTest(single=single):
                run = self.make_run(single=single, op=True)
                run.failures['test'] = {'29'}
                with self.assertRaises(RuntimeError):
                    run.run()
                selected = run.selection_path().read_bytes()
                run.fits.clear()
                run.failures['test'].clear()
                run.failures['val'].clear()  # Failed trial A now has a better score, but is already excluded.
                run.run()
                self.assertEqual([(phase, candidate) for phase, candidate, _ in run.fits], [('test', '29')])
                self.assertEqual(run.selection_path().read_bytes(), selected)
                self.assertEqual(run.trials()[0]['status'], 'failed')

    def test_locked_configuration_and_op_checkpoint_integrity_remain_enforced(self):
        run = self.make_run()
        run.run('search')
        selected = read_pin(run.selection_path())
        selected['config']['model']['ffn_dim'] += 1
        atomic_pin(run.selection_path(), selected)
        with self.assertRaisesRegex(ValueError, 'Locked configuration'):
            run.run('search')
        run = self.make_run(op=True)
        run.failures['val'] = {f'trial_{letter}_pin' for letter in 'abc'}
        with self.assertRaises(RuntimeError):
            run.run()
        selected_op = read_pin(run.selection_path(op=True))
        Path(selected_op['checkpoint']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint missing or changed'):
            run.run()


if __name__ == '__main__':
    unittest.main()
