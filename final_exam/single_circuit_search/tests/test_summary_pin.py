"""Independent circuit selection and honest all-seed reporting in one workbook."""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest

from openpyxl import load_workbook

from final_exam.single_circuit_search.summarize_pin import collect_pin, export_pin


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class SingleCircuitSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'campaign_pin'
        self.parent = dict(format='single_circuit_search_pin_v1', circuits=['a', 'b'],
            models=['device_op_cascade_pin'], source_digest='source', smoke=True,
            protocol=dict(seeds=[17, 29], search_seed=11, baseline='device_op_cascade_pin'),
            children={c: f'circuits_pin/{c}' for c in ('a', 'b')})
        write(self.root / 'campaign_pin.json', self.parent)

    def child(self, circuit, values, *, worker_status='complete'):
        child = self.root / self.parent['children'][circuit]
        protocol = dict(self.parent['protocol'], dataset=dict(train_circuits=[circuit], ood_circuits=[]))
        record = dict(protocol=protocol, models=self.parent['models'],
                      single_search=True, source_digest='source')
        write(child / 'campaign_pin.json', record)
        write(child / 'status_pin.json', dict(status=worker_status,
                                            error='preparation failed' if worker_status == 'failed' else None))
        model = self.parent['models'][0]
        rows = [dict(view='PerCircuit', circuit=circuit, model=model, seed=seed,
                     metric='gain', count=10, mae=value, rmse=value, r2=value,
                     normalized_rmse=value) for seed, value in values.items()]
        report = dict(protocol=protocol, source_digest='source',
            SeedDetails=rows + [dict(row, view='PooledTest', circuit='ALL') for row in rows],
            RunStatus=[dict(model=model, seed=seed, status='complete') for seed in values],
            BestConfigs=[dict(model=model, trial=f'{circuit}_best', configuration_digest=f'{circuit}_config',
                              validation_macro_r2=.5)],
            OPBestConfigs=[dict(model=model, trial=f'{circuit}_op_best', validation_loss=.1,
                                checkpoint_sha256=f'{circuit}_weights')],
            SearchTrials=[dict(model=model, trial=f'{circuit}_trial', macro_r2=.5)],
            OPSearchTrials=[dict(model=model, trial=f'{circuit}_op_trial', op_val_loss=.1)],
            TrainingCost=[dict(model=model, stage_id='same_stage_name', phase='formal', seconds=2., seed=17)])
        write(child / 'reports_pin/summary_pin.json', report)
        return child, report

    def test_two_independent_configurations_never_pool_circuits(self):
        self.child('a', {17: .2, 29: .4})
        self.child('b', {17: .7, 29: .9})
        result = export_pin(self.root)
        self.assertEqual(result['status'], 'complete')
        rows = {row['circuit']: row for row in result['PerCircuit']}
        self.assertEqual(set(rows), {'a', 'b'})
        self.assertAlmostEqual(rows['a']['r2_mean'], .3)
        self.assertAlmostEqual(rows['b']['r2_mean'], .8)
        self.assertAlmostEqual(rows['a']['r2_std'], .02 ** .5)
        self.assertEqual(len(result['SeedDetails']), 4)  # pooled child aliases are excluded
        self.assertEqual({(r['circuit'], r['configuration_digest']) for r in result['BestConfigs']},
                         {('a', 'a_config'), ('b', 'b_config')})
        self.assertEqual({(r['circuit'], r['checkpoint_sha256']) for r in result['OPBestConfigs']},
                         {('a', 'a_weights'), ('b', 'b_weights')})
        self.assertEqual(len(result['TrainingCost']), 2)  # same stage name in different circuits
        book = load_workbook(self.root / 'reports_pin/summary_pin.xlsx', read_only=True)
        self.addCleanup(book.close)
        self.assertIn('CircuitStatus', book.sheetnames)
        self.assertNotIn('PooledTest', book.sheetnames)
        self.assertEqual(book['PerCircuit'].max_row, 3)

    def test_missing_seed_and_failed_circuit_stay_visible(self):
        self.child('a', {17: .2})
        self.child('b', {29: .9}, worker_status='failed')
        result = export_pin(self.root)
        self.assertEqual(result['status'], 'incomplete')
        states = {row['circuit']: row for row in result['CircuitStatus']}
        self.assertEqual(states['a']['status'], 'incomplete')
        self.assertEqual(states['b']['status'], 'failed')
        self.assertEqual(states['b']['error'], 'preparation failed')
        self.assertEqual(states['a']['completed_formal_runs'], 1)
        self.assertEqual(states['b']['missing_formal_runs'], 1)
        for row in result['PerCircuit']:
            self.assertEqual(row['completed_seeds'], 1)
            self.assertIsNone(row['r2_std'])
        tasks = {(r['circuit'], r['seed']): r for r in result['RunStatus']}
        self.assertEqual(tasks[('a', 29)]['status'], 'not_started')
        self.assertEqual(tasks[('b', 17)]['status'], 'not_started')

    def test_all_metrics_do_not_hide_running_worker_or_export_failure(self):
        self.child('a', {17: .2, 29: .4}, worker_status='running')
        self.child('b', {17: .7, 29: .9}, worker_status='failed_export')
        result = collect_pin(self.root)
        self.assertEqual(result['status'], 'incomplete')
        states = {row['circuit']: row['status'] for row in result['CircuitStatus']}
        self.assertEqual(states, {'a': 'running', 'b': 'failed'})

    def test_not_started_children_and_completed_status_without_metrics(self):
        empty = collect_pin(self.root)
        self.assertTrue(all(row['status'] == 'not_started' for row in empty['CircuitStatus']))
        child, report = self.child('a', {})
        report['RunStatus'] = [dict(model=self.parent['models'][0], seed=s, status='complete')
                               for s in self.parent['protocol']['seeds']]
        write(child / 'reports_pin/summary_pin.json', report)
        result = collect_pin(self.root)
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['CircuitStatus'][0]['completed_formal_runs'], 0)
        self.assertTrue(all(r['report_status'] == 'missing_metrics'
                            for r in result['RunStatus'] if r['circuit'] == 'a'))

    def test_idempotent_export_does_not_touch_children(self):
        self.child('a', {17: .2, 29: .4})
        self.child('b', {17: .7, 29: .9})
        snapshots = {p: p.read_bytes() for p in (self.root / 'circuits_pin').rglob('*') if p.is_file()}
        first = export_pin(self.root)
        second = export_pin(self.root)
        self.assertEqual(first, second)
        for path, content in snapshots.items():
            self.assertEqual(path.read_bytes(), content)

    def test_concurrent_circuit_completions_can_both_refresh_summary(self):
        self.child('a', {17: .2, 29: .4})
        self.child('b', {17: .7, 29: .9})
        barrier = threading.Barrier(2)
        def publish():
            barrier.wait(timeout=5)
            return export_pin(self.root)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(publish) for _ in range(2)]
            results = [future.result(timeout=10) for future in futures]
        self.assertEqual(results[0], results[1])
        saved = json.loads((self.root / 'reports_pin/summary_pin.json').read_text())
        self.assertEqual(saved['status'], 'complete')

    def test_foreign_or_duplicate_metric_identity_is_rejected_before_replacement(self):
        child, report = self.child('a', {17: .2, 29: .4})
        self.child('b', {17: .7, 29: .9})
        export_pin(self.root)
        original = (self.root / 'reports_pin/summary_pin.json').read_bytes()
        for mutation in ('circuit', 'duplicate', 'seed', 'nonfinite'):
            invalid = copy.deepcopy(report)
            if mutation == 'circuit':
                invalid['SeedDetails'][0]['circuit'] = 'b'
            elif mutation == 'duplicate':
                invalid['SeedDetails'].append(invalid['SeedDetails'][0])
            elif mutation == 'seed':
                invalid['SeedDetails'][0]['seed'] = 43
            else:
                invalid['SeedDetails'][0]['r2'] = float('nan')
            write(child / 'reports_pin/summary_pin.json', invalid)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                export_pin(self.root)
            self.assertEqual((self.root / 'reports_pin/summary_pin.json').read_bytes(), original)

    def test_child_protocol_source_and_parent_path_identity(self):
        child, report = self.child('a', {17: .2})
        original = json.loads((child / 'campaign_pin.json').read_text())
        for field, value in (('source_digest', 'other_source'), ('single_search', False),
                             ('models', ['another_model'])):
            changed = {**original, field: value}
            write(child / 'campaign_pin.json', changed)
            with self.subTest(field=field), self.assertRaises(ValueError):
                collect_pin(self.root)
        write(child / 'campaign_pin.json', original)
        wrong = copy.deepcopy(report)
        wrong['protocol']['seeds'] = [17]
        write(child / 'reports_pin/summary_pin.json', wrong)
        with self.assertRaisesRegex(ValueError, 'protocol/source'):
            collect_pin(self.root)
        parent = copy.deepcopy(self.parent)
        parent['children']['a'] = '../outside'
        write(self.root / 'campaign_pin.json', parent)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            collect_pin(self.root)


if __name__ == '__main__':
    unittest.main()
