"""All requested seeds, sample deviations, incomplete tasks and pooled reports."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from final_exam.op_test.summarize import aggregate, summarize


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class OPSummaryTests(unittest.TestCase):
    def fixture(self, root):
        _write(root/'run.json', dict(models=['op_device_baseline', 'op_device_lasd_v7'],
            seeds=[17, 29, 43], circuits=['A', 'B'], mode='joint', status='running'))

    def task(self, root, model, seed, score):
        path = root/'training'/f'seed_{seed}'/model
        metric = dict(count=4, mae=1., rmse=2., r2=score,
                      normalized_mse=.04, normalized_rmse=.2)
        for split in ('val', 'test'):
            _write(path/f'report_{split}.json', dict(model=model, seed=seed, split=split,
                metrics={'id': metric}, circuits={name: {'metrics': {'id': {**metric, 'r2': -1., 'count': 2}}}
                                                for name in ('A', 'B')}))
        _write(path/'cost.json', dict(parameters=100, trainable_parameters=100,
                                    seconds=10.+seed, epochs=3, optimizer_steps=30))
        (path/'checkpoint.pt').write_bytes(b'test checkpoint marker')
        return path

    def test_all_seeds_sample_std_and_true_pooled_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            for model in ('op_device_baseline', 'op_device_lasd_v7'):
                for seed, score in ((17, .1), (29, .5), (43, .9)):
                    self.task(root, model, seed, score)
            report = summarize(root)
            self.assertTrue(report['complete'])
            self.assertEqual(report['completed_tasks'], 6)
            pooled = next(row for row in report['pooled'] if row['split'] == 'test')
            self.assertEqual(pooled['seeds'], [17, 29, 43])
            self.assertEqual(pooled['r2_seed_count'], 3)
            self.assertAlmostEqual(pooled['r2_mean'], .5)
            self.assertAlmostEqual(pooled['r2_std'], .4)
            self.assertEqual(report['per_circuit'][0]['r2_mean'], -1.)
            self.assertEqual(report['per_circuit'][0]['r2_std'], 0.)
            self.assertEqual(report['costs'][0]['parameters_mean'], 100.)
            self.assertTrue((root/'summary.json').is_file())
            with (root/'summary_pooled.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)

    def test_incomplete_tasks_and_single_seed_std_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            self.task(root, 'op_device_baseline', 17, .7)
            interrupted = self.task(root, 'op_device_lasd_v7', 29, .8)
            (interrupted/'report_test.json').unlink()
            report = summarize(root)
            self.assertFalse(report['complete'])
            self.assertEqual(report['completed_tasks'], 1)
            self.assertEqual(report['total_tasks'], 6)
            self.assertIsNotNone(report['partial_run_warning'])
            self.assertIsNone(report['pooled'][0]['r2_std'])
            self.assertEqual(report['pooled'][0]['missing_seeds'], [29, 43])
            self.assertEqual({item['model'] for item in report['seed_details']}, {'op_device_baseline'})
            missing = next(task for task in report['tasks'] if task['model'] == 'op_device_lasd_v7' and task['seed'] == 29)
            self.assertIn('report_test.json', missing['missing_artifacts'])

    def test_report_identity_and_circuit_coverage_cannot_silently_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            folder = self.task(root, 'op_device_baseline', 17, .7)
            report = json.loads((folder/'report_test.json').read_text())
            report['seed'] = 29
            _write(folder/'report_test.json', report)
            with self.assertRaisesRegex(ValueError, 'identity'):
                summarize(root)
            report['seed'] = 17
            del report['circuits']['B']
            _write(folder/'report_test.json', report)
            with self.assertRaisesRegex(ValueError, 'circuit coverage'):
                summarize(root)

    def test_duplicate_seed_rows_fail_and_null_r2_not_coerced_to_zero(self):
        row = dict(view='pooled', circuit='__pooled__', model='op_device_baseline',
                   seed=17, split='test', field='id', count=2, mae=1., rmse=1., r2=None,
                   normalized_mse=1., normalized_rmse=1.)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            aggregate([row, copy.deepcopy(row)], [17])
        item = aggregate([row], [17])[0]
        self.assertIsNone(item['r2_mean'])
        self.assertIsNone(item['r2_std'])
        self.assertEqual(item['r2_seed_count'], 0)


if __name__ == '__main__':
    unittest.main()
