"""Physical device counts, masks, transforms, pooled R2 and bounded evaluation."""
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from device_jepa.data import build_manifest, is_op_target, synthetic_dataset, transform_value
from experiments.op_transfer.models import OPPredictor, design_encoder, fit_op_support
from final_exam.op_test.data import OPDataContext
from final_exam.op_test.evaluate import RegressionAccumulator, evaluate


class _Prediction(torch.nn.Module):
    def forward(self, batch):
        return batch['prediction'], batch['supported']


class _Context:
    def __init__(self, rows, predictions, *, stats=None, names=('id',)):
        self.rows = {'val': rows, 'test': rows}
        self.prep = dict(feature_spec={'op_names': list(names)}, op=stats or dict(
            mean=[0.]*len(names), std=[1.]*len(names), count=[10]*len(names)))
        self.predictions = predictions
        self.edit = None

    def batches(self, split, batch_size, seed=None, op=True):
        self.assert_op = op
        for start in range(0, len(self.rows[split]), batch_size):
            rows = self.rows[split][start:start+batch_size]
            width = max(len(row['devices']) for row in rows)
            names = self.prep['feature_spec']['op_names']
            shape = (len(rows), width, len(names))
            batch = dict(op=torch.full(shape, 999., dtype=torch.float32),
                         prediction=torch.full(shape, float('nan'), dtype=torch.float64),
                         op_mask=torch.zeros(shape, dtype=torch.bool),
                         supported=torch.ones(shape, dtype=torch.bool),
                         device_mask=torch.zeros(shape[:2], dtype=torch.bool),
                         op_target_mask=torch.ones(shape[:2], dtype=torch.bool),
                         _sample_ids=[row['sample_id'] for row in rows],
                         _circuit_ids=[row['circuit_id'] for row in rows], _device_ids=[])
            for bi, row in enumerate(rows):
                devices = sorted(row['devices'], key=lambda d: d['device_id'])
                batch['_device_ids'].append([d['device_id'] for d in devices])
                for di, device in enumerate(devices):
                    batch['device_mask'][bi, di] = True
                    for j, name in enumerate(names):
                        truth = device.get('op', {}).get(name)
                        if truth is not None:
                            batch['op_mask'][bi, di, j] = True
                        prediction = self.predictions.get((row['sample_id'], device['device_id'], name))
                        if prediction is not None:
                            batch['prediction'][bi, di, j] = prediction
            if self.edit:
                self.edit(batch)
            yield batch


def _row(sid, circuit, values):
    return dict(sample_id=sid, circuit_id=circuit,
                devices=[dict(device_id=f'M{i}', device_type='nmos', op={'id': value})
                         for i, value in enumerate(values)])


class OPEvaluationTests(unittest.TestCase):
    def fixture(self):
        rows = [_row('A1', 'A', [0., 1.]), _row('B1', 'B', [10., 11.])]
        predictions = {('A1', 'M0', 'id'): 0., ('A1', 'M1', 'id'): 0.,
                       ('B1', 'M0', 'id'): 10., ('B1', 'M1', 'id'): 10.}
        return _Context(rows, predictions)

    def test_pooled_r2_is_computed_from_observations_and_matches_batching(self):
        ctx, model = self.fixture(), _Prediction()
        first = evaluate(model, ctx, 'test', batch_size=1)
        second = evaluate(model, ctx, 'test', batch_size=2)
        self.assertEqual(first, second)
        self.assertTrue(model.training)
        self.assertEqual(first['count'], 2)
        self.assertEqual(first['metrics']['id']['count'], 4)
        self.assertAlmostEqual(first['metrics']['id']['mae'], .5)
        self.assertAlmostEqual(first['metrics']['id']['rmse'], math.sqrt(.5))
        self.assertAlmostEqual(first['metrics']['id']['r2'], 1-2/101)
        self.assertAlmostEqual(first['circuits']['A']['metrics']['id']['r2'], -1)
        self.assertAlmostEqual(first['circuits']['B']['metrics']['id']['r2'], -1)
        self.assertAlmostEqual(first['normalized_mse'], .5)

    def test_canonical_truth_and_compressed_prediction_identity(self):
        ctx = self.fixture()
        ctx.rows['test'][0]['devices'].reverse()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'predictions.jsonl.gz'
            evaluate(_Prediction(), ctx, 'test', predictions_path=path)
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                records = [json.loads(line) for line in stream]
        self.assertEqual(len(records), 4)
        self.assertEqual(records[0]['device_id'], 'M0')
        self.assertEqual(records[0]['truth'], 0.)
        self.assertEqual(records[1]['truth'], 1.)
        self.assertEqual(records[1]['truth_normalized'], 1.)
        self.assertEqual(records[1]['prediction'], 0.)
        # ctx.batches deliberately fills normalized training targets with 999.
        self.assertNotEqual(records[1]['truth_normalized'], 999.)

    def test_padding_eligibility_support_and_missing_values(self):
        rows = [_row('A1', 'A', [2., 5.]), _row('B1', 'B', [None])]
        ctx = _Context(rows, {('A1', 'M0', 'id'): 2.})
        def edit(batch):
            batch['supported'][0, 1] = False
        ctx.edit = edit
        report = evaluate(_Prediction(), ctx, 'test')
        item = report['metrics']['id']
        self.assertEqual(item['count'], 1)
        self.assertEqual(item['observed_count'], 2)
        self.assertEqual(item['unsupported_count'], 1)
        self.assertIsNone(item['r2'])
        self.assertEqual(item['rmse'], 0.)
        self.assertEqual(report['circuits']['B']['metrics']['id']['count'], 0)
        self.assertIsNone(report['circuits']['B']['normalized_mse'])
        rows[0]['devices'][1]['op_target'] = False
        ctx.edit = lambda batch: batch['op_target_mask'].__setitem__((0, 1), False)
        self.assertEqual(evaluate(_Prediction(), ctx, 'test')['metrics']['id']['observed_count'], 1)

    def test_context_untrained_heldout_field_retains_canonical_coverage(self):
        torch.set_num_threads(1)
        dataset = synthetic_dataset(12)
        dataset['samples'] = [row for row in dataset['samples']
                              if row['circuit_id'] in ('synthetic_0', 'synthetic_1')]
        cfg = dict(model=dict(dim=8, heads=2, encoder_layers=2, cross_layers=1,
                              ffn_dim=16, decoder_layers=1, decoder_ffn_dim=16,
                              dropout=0., max_devices=32, terminal_bias=True),
                   dataset=dict(train_circuits=['synthetic_0', 'synthetic_1'],
                                ood_circuits=[], split_ratios=[.6, .2, .2], split_seed=17))
        manifest = build_manifest(dataset, config=cfg['dataset'])
        train = set(manifest['train'])
        for row in dataset['samples']:
            for device in row['devices']:
                device['op']['vds'] = None if row['sample_id'] in train else 1e300
        manifest = build_manifest(dataset, config=cfg['dataset'])
        with tempfile.TemporaryDirectory() as tmp:
            ctx = OPDataContext(dataset, manifest, cfg, 'cpu', Path(tmp))
            field = ctx.prep['feature_spec']['op_names'].index('vds')
            self.assertEqual(ctx.prep['op']['count'][field], 0)
            model = OPPredictor(design_encoder(cfg['model'], ctx.prep), ctx.prep,
                                fit_op_support(ctx.rows['train'], ctx.prep))
            with patch('final_exam.op_test.evaluate.transform_value', wraps=transform_value) as transform:
                report = evaluate(model, ctx, 'test', batch_size=3,
                                  predictions_path=Path(tmp)/'predictions.jsonl.gz')
            self.assertTrue(all(call.args[2] != field for call in transform.call_args_list))
            expected = sum(is_op_target(device) for row in ctx.rows['test'] for device in row['devices'])
            item = report['metrics']['vds']
            self.assertGreater(expected, 0)
            self.assertEqual(item['observed_count'], expected)
            self.assertEqual(item['unsupported_count'], expected)
            self.assertEqual(item['count'], 0)
            self.assertFalse(item['trained_field'])
            self.assertIsNone(item['rmse'])
            self.assertIsNone(item['normalized_mse'])
            for circuit, payload in report['circuits'].items():
                count = sum(is_op_target(device) for row in ctx.rows['test']
                            if row['circuit_id'] == circuit for device in row['devices'])
                self.assertEqual(payload['metrics']['vds']['observed_count'], count)
                self.assertEqual(payload['metrics']['vds']['unsupported_count'], count)
            with gzip.open(Path(tmp)/'predictions.jsonl.gz', 'rt') as stream:
                self.assertTrue(all(json.loads(line)['field'] != 'vds' for line in stream))

    def test_asinh_transform_and_constant_r2(self):
        stats = dict(mean=[.4], std=[2.], count=[3], kind=['asinh'], asinh_scale=[1e-6])
        rows = [_row('A1', 'A', [3e-7, 3e-7])]
        value = transform_value(3e-7, stats, 0)
        ctx = _Context(rows, {('A1', 'M0', 'id'): value, ('A1', 'M1', 'id'): value}, stats=stats)
        result = evaluate(_Prediction(), ctx, 'test')['metrics']['id']
        self.assertLess(result['rmse'], 1e-20)
        self.assertIsNone(result['r2'])

    def test_selected_nonfinite_fails_without_partial_prediction_artifact(self):
        ctx, model = self.fixture(), _Prediction()
        ctx.predictions[('B1', 'M1', 'id')] = float('nan')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'predictions.jsonl.gz'
            with self.assertRaisesRegex(ValueError, 'Nonfinite OP prediction'):
                evaluate(model, ctx, 'test', batch_size=1, predictions_path=path)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertTrue(model.training)

    def test_device_order_is_checked(self):
        ctx = self.fixture()
        ctx.edit = lambda batch: batch['_device_ids'][0].reverse()
        with self.assertRaisesRegex(ValueError, 'device order'):
            evaluate(_Prediction(), ctx, 'test')

    def test_streaming_r2_preserves_tiny_values_and_large_offsets(self):
        for truth, prediction, expected in (
                ([1e16, 1e16+2], [1e16, 1e16], -1.),
                ([1e-300, 2e-300], [0., 0.], -9.),
                ([0., 0., 1e-300], [0., 0., 0.], -.5),
                ([1., 2., 100., 200.], [2., 3., 99., 200.], 1-3/27052.75)):
            acc = RegressionAccumulator()
            for y, p in zip(truth, prediction):
                acc.update([y], [p])
            self.assertAlmostEqual(acc.result()['r2'], expected)


if __name__ == '__main__':
    unittest.main()
