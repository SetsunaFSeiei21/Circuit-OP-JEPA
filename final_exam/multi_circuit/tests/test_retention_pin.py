"""Completed-task retention never removes continuation or reporting evidence."""
import fcntl
import json
from pathlib import Path
import tempfile
import unittest

from final_exam.multi_circuit.retention_pin import compact_completed_task_pin


class TestRetentionPin(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.campaign = Path(self.temporary.name) / 'campaign_pin'
        self.root = self.campaign / 'search_pin' / 'mlp_pin' / 'trial_test_pin'
        self.output = self.root / 'attempt_002_pin' / 'training_pin'
        self.old_output = self.root / 'attempt_001_pin' / 'training_pin'
        self.directory = self.output / 'seed_11_pin' / 'mlp_pin'
        self.report = self.directory / 'val_pin.json'
        self.predictions = self.directory / 'val_predictions_pin.npz'
        self.put(self.report, json.dumps(dict(split='val', predictions_file=self.predictions.name)))
        self.put(self.predictions, b'npz stand-in')
        for output in (self.output, self.old_output):
            self.put(output / 'seed_11_pin/mlp_pin/checkpoint_pin.pt', b'final')
            self.put(output / 'seed_11_pin/stages_pin/mlp_pin/best_pin.pt', b'best')
            self.put(output / 'seed_11_pin/stages_pin/mlp_pin/last_pin.pt', b'last-optimizer')
            self.put(output / 'seed_11_pin/shared_pin/op_predictor_pin/checkpoint_pin.pt', b'op')
            self.put(output / 'seed_11_pin/mlp_pin/train_x_pin.npy', b'table')
            self.put(output / 'seed_11_pin/mlp_pin/val_x_pin.npy', b'table')
            self.put(output / 'stages_pin.json', '[]')
            self.put(output / 'preprocessing_pin.json', '{}')
            self.put(output / 'seed_11_pin/stages_pin/mlp_pin/history_pin.json', '[]')
            self.put(output / 'seed_11_pin/mlp_pin/custom.pt', b'unknown')
        self.status = dict(status='complete', split='val', seed=11, model='mlp_pin',
                           report=str(self.report), predictions=str(self.predictions),
                           training_output=str(self.output), macro_r2=.5, identity='immutable',
                           attempts=[{'output': str(self.old_output)}, {'output': str(self.output)}])
        self.write_status()

    @staticmethod
    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value.encode() if isinstance(value, str) else value)

    def write_status(self):
        self.put(self.root / 'status_pin.json', json.dumps(self.status))

    def test_keep_final_and_all_reporting_artifacts(self):
        result = compact_completed_task_pin(self.campaign, self.root)
        self.assertGreater(result['last_removed_bytes'], 0)
        self.assertTrue((self.directory / 'checkpoint_pin.pt').is_file())
        self.assertTrue((self.directory / 'custom.pt').is_file())
        self.assertTrue(self.report.is_file())
        self.assertTrue(self.predictions.is_file())
        self.assertTrue((self.output / 'stages_pin.json').is_file())
        self.assertTrue((self.output / 'preprocessing_pin.json').is_file())
        self.assertTrue((self.output / 'seed_11_pin/stages_pin/mlp_pin/history_pin.json').is_file())
        self.assertFalse((self.directory / 'train_x_pin.npy').exists())
        self.assertFalse((self.output / 'seed_11_pin/stages_pin/mlp_pin/last_pin.pt').exists())
        self.assertFalse((self.old_output / 'seed_11_pin/mlp_pin/checkpoint_pin.pt').exists())
        status = json.loads((self.root / 'status_pin.json').read_text())
        self.assertEqual(status['identity'], 'immutable')
        self.assertEqual(status['macro_r2'], .5)
        again = compact_completed_task_pin(self.campaign, self.root)
        self.assertEqual(again['last_removed_bytes'], 0)
        self.assertEqual(again['removed_bytes'], result['removed_bytes'])

    def test_losing_search_final_removed_but_status_still_complete(self):
        compact_completed_task_pin(self.campaign, self.root, keep_final=False)
        self.assertFalse((self.directory / 'checkpoint_pin.pt').exists())
        state = json.loads((self.root / 'status_pin.json').read_text())
        self.assertEqual(state['status'], 'complete')
        self.assertTrue(Path(state['report']).is_file())
        self.assertTrue(Path(state['predictions']).is_file())
        again = compact_completed_task_pin(self.campaign, self.root, keep_final=False)
        self.assertEqual(again['last_removed_bytes'], 0)

    def test_formal_final_cannot_be_discarded(self):
        self.status['split'] = 'test'
        self.write_status()
        with self.assertRaisesRegex(ValueError, 'Formal final'):
            compact_completed_task_pin(self.campaign, self.root, keep_final=False)
        self.assertTrue((self.directory / 'checkpoint_pin.pt').exists())

    def test_running_failed_and_busy_tasks_remain_untouched(self):
        for state in ('running', 'failed'):
            self.status['status'] = state
            self.write_status()
            audit = compact_completed_task_pin(self.campaign, self.root)
            self.assertEqual(audit['reason'], 'not_complete')
            self.assertTrue((self.output / 'seed_11_pin/stages_pin/mlp_pin/last_pin.pt').is_file())
        self.status['status'] = 'complete'
        self.write_status()
        with (self.root / 'task_pin.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            audit = compact_completed_task_pin(self.campaign, self.root)
            self.assertEqual(audit['reason'], 'busy')
        self.assertTrue((self.directory / 'train_x_pin.npy').is_file())

    def test_missing_report_or_predictions_blocks_cleanup(self):
        self.predictions.unlink()
        with self.assertRaisesRegex(ValueError, 'missing report/prediction'):
            compact_completed_task_pin(self.campaign, self.root)
        self.assertTrue((self.directory / 'train_x_pin.npy').is_file())

    def test_required_final_missing_blocks_cleanup(self):
        (self.directory / 'checkpoint_pin.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'Required final checkpoint'):
            compact_completed_task_pin(self.campaign, self.root)
        self.assertTrue((self.output / 'seed_11_pin/stages_pin/mlp_pin/last_pin.pt').is_file())

    def test_other_seed_and_metadata_are_not_cleanup_targets(self):
        other = self.output / 'seed_17_pin/stages_pin/mlp_pin/last_pin.pt'
        self.put(other, b'different task')
        compact_completed_task_pin(self.campaign, self.root)
        self.assertEqual(other.read_bytes(), b'different task')

    def test_hardlinked_file_not_counted_as_immediately_reclaimed(self):
        external = self.campaign / 'retained_copy.npy'
        source = self.directory / 'train_x_pin.npy'
        external.hardlink_to(source)
        compact_completed_task_pin(self.campaign, self.root)
        self.assertFalse(source.exists())
        self.assertEqual(external.read_bytes(), b'table')

    def test_outside_attempt_or_symlink_rejected_before_deletion(self):
        outside = self.campaign / 'other' / 'attempt_001_pin' / 'training_pin'
        self.status['attempts'].append({'output': str(outside)})
        self.write_status()
        with self.assertRaisesRegex(ValueError, 'outside the task'):
            compact_completed_task_pin(self.campaign, self.root)
        self.assertTrue((self.directory / 'train_x_pin.npy').is_file())
        self.status['attempts'].pop()
        self.write_status()
        target = self.campaign / 'external.pt'
        self.put(target, b'protected')
        (self.output / 'seed_11_pin/stages_pin/mlp_pin/alien.pt').symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            compact_completed_task_pin(self.campaign, self.root)
        self.assertEqual(target.read_bytes(), b'protected')
        self.assertTrue((self.directory / 'train_x_pin.npy').is_file())

    def test_xgboost_boosters_only_pruned_for_losing_search(self):
        self.put(self.directory / 'checkpoint_pin.json', '{}')
        self.put(self.directory / 'metric_0_pin.ubj', b'booster')
        self.put(self.directory / 'metric_notes_pin.ubj', b'custom')
        compact_completed_task_pin(self.campaign, self.root)
        self.assertTrue((self.directory / 'metric_0_pin.ubj').is_file())
        compact_completed_task_pin(self.campaign, self.root, keep_final=False)
        self.assertFalse((self.directory / 'metric_0_pin.ubj').exists())
        self.assertFalse((self.directory / 'checkpoint_pin.json').exists())
        self.assertTrue((self.directory / 'metric_notes_pin.ubj').is_file())


if __name__ == '__main__':
    unittest.main()
