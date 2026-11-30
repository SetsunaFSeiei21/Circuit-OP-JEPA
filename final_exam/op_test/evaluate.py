"""Streaming, physical-unit OP evaluation on physical devices, never on pins.

Truth is read from canonical records instead of inverse-transforming float32
training targets. Circuit metrics and pooled metrics use independent accumulators;
pooled R2 is computed from all valid device observations, not from circuit R2s.
"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

import torch

from device_jepa.data import is_op_target, transform_value
from device_jepa.tensors import denormalize


class RegressionAccumulator:
    """Mergeable batches with bounded memory and scale-safe squared sums."""

    def __init__(self):
        self.count = 0
        self.mae = 0.
        self.error_scale = 0.
        self.error_squares = 0.
        self.target_exponent = None
        self.target_anchor = 0.
        self.target_mean = 0.
        self.target_m2 = 0.

    def update(self, truth, prediction):
        truth, prediction = list(truth), list(prediction)
        if len(truth) != len(prediction):
            raise ValueError('OP target/prediction count mismatch')
        if not truth:
            return
        if any(not math.isfinite(v) for v in (*truth, *prediction)):
            raise ValueError('Nonfinite OP prediction or observed target')
        errors = [p-y for p, y in zip(prediction, truth)]
        if any(not math.isfinite(e) for e in errors):
            raise ValueError('Physical OP error exceeds finite reporting range')
        n, previous = len(truth), self.count
        total = previous + n
        batch_mae = math.fsum(abs(e)/n for e in errors)
        self.mae = (previous/total)*self.mae + (n/total)*batch_mae
        scale = max(self.error_scale, max(map(abs, errors)))
        if scale:
            self.error_squares = (self.error_squares * (self.error_scale/scale)**2
                                  + math.fsum((e/scale)**2 for e in errors))
        self.error_scale = scale
        # Power-of-two scaling preserves representable small differences on top
        # of a large common offset. Anchor before computing the running mean.
        exponents = [math.frexp(abs(y))[1] for y in truth if y != 0.]
        if self.target_exponent is not None:
            exponents.append(self.target_exponent)
        exponent = max(exponents) if exponents else 0
        if previous and self.target_exponent is not None:
            exponent = max(exponent, self.target_exponent)
            shift = self.target_exponent-exponent
            self.target_anchor = math.ldexp(self.target_anchor, shift)
            self.target_mean = math.ldexp(self.target_mean, shift)
            self.target_m2 = math.ldexp(self.target_m2, 2*shift)
        elif not previous:
            self.target_anchor = math.ldexp(truth[0], -exponent)
        offsets = [math.ldexp(y, -exponent)-self.target_anchor for y in truth]
        mean = math.fsum(y/n for y in offsets)
        m2 = math.fsum((y-mean)**2 for y in offsets)
        delta = mean-self.target_mean
        self.target_m2 += m2 + delta*delta*previous*n/total
        self.target_mean += delta*n/total
        self.target_exponent = exponent if exponents else None
        self.count = total

    def result(self):
        if not self.count:
            return dict(count=0, mae=None, rmse=None, r2=None)
        rmse = self.error_scale*math.sqrt(self.error_squares/self.count)
        r2 = None
        if self.count > 1 and self.target_m2 > 0:
            try:
                scaled_error = math.ldexp(self.error_scale, -self.target_exponent)
                ratio = scaled_error*math.sqrt(self.error_squares/self.target_m2)
                r2 = 1-ratio*ratio
            except OverflowError as exc:
                raise ValueError('OP R2 exceeds finite reporting range') from exc
            if not math.isfinite(r2):
                raise ValueError('OP R2 exceeds finite reporting range')
        return dict(count=self.count, mae=self.mae, rmse=rmse, r2=r2)


class _FieldAccumulator:
    def __init__(self, names):
        self.names = names
        self.physical = {name: RegressionAccumulator() for name in names}
        self.normalized = {name: RegressionAccumulator() for name in names}
        self.observed = {name: 0 for name in names}

    def result(self, trained):
        metrics, mse = {}, []
        for j, name in enumerate(self.names):
            item = self.physical[name].result()
            normalized = self.normalized[name].result()
            error = normalized['rmse']
            normalized_mse = None if error is None else error*error
            if normalized_mse is not None:
                if not math.isfinite(normalized_mse):
                    raise ValueError('Normalized OP MSE exceeds finite reporting range')
                mse.append(normalized_mse)
            item.update(normalized_mse=normalized_mse, normalized_rmse=error,
                        observed_count=self.observed[name],
                        unsupported_count=self.observed[name]-item['count'],
                        trained_field=bool(trained[j]))
            metrics[name] = item
        return dict(metrics=metrics, normalized_mse=math.fsum(v/len(mse) for v in mse) if mse else None)


@contextmanager
def _prediction_writer(path):
    if path is None:
        yield None
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(temporary, 'wt', encoding='utf-8') as stream:
            yield stream
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def evaluate(model, ctx, split, *, batch_size=32, predictions_path=None):
    """Evaluate every supported observed OP field with canonical device identity.

    Returns pooled ``metrics`` and per-circuit ``circuits``. ``count`` denotes
    circuit samples; each field's count denotes valid physical-device labels.
    Optional JSONL contains only scored observations, with exact canonical truth.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be positive')
    rows = ctx.rows[split]
    lookup = {row['sample_id']: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError('Evaluation requires unique canonical sample IDs')
    names = list(ctx.prep['feature_spec']['op_names'])
    if len(set(names)) != len(names):
        raise ValueError('Duplicate OP field names')
    stats = ctx.prep['op']
    trained = [count > 0 for count in stats['count']]
    if len(trained) != len(names):
        raise ValueError('OP statistics and field names disagree')
    pooled = _FieldAccumulator(names)
    circuits = {name: _FieldAccumulator(names) for name in sorted({row['circuit_id'] for row in rows})}
    sample_counts = {name: 0 for name in circuits}
    seen = set()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), _prediction_writer(predictions_path) as output:
            for batch in ctx.batches(split, batch_size, op=True):
                prediction, supported = model(batch)
                shape = prediction.shape
                observed = batch['op_mask']
                eligible = batch['op_target_mask'] & batch['device_mask']
                if (prediction.ndim != 3 or shape[-1] != len(names)
                        or observed.shape != shape or supported.shape != shape
                        or eligible.shape != shape[:2]
                        or observed.dtype != torch.bool or supported.dtype != torch.bool
                        or eligible.dtype != torch.bool):
                    raise ValueError('OP evaluation schema or mask dtype mismatch')
                observed = observed & eligible.unsqueeze(-1)
                mask = observed & supported
                if not bool(torch.isfinite(prediction[mask]).all()):
                    raise ValueError('Nonfinite OP prediction for an observed supported target')
                # Mask before inverse transforms so arbitrary unsupported/padded
                # placeholders never influence valid output or numerical checks.
                safe = torch.where(mask, prediction, 0.)
                decoded = denormalize(safe, stats).cpu().double()
                normalized = safe.cpu().double()
                masks = mask.cpu()
                ids = batch.get('_sample_ids', batch.get('sample_ids'))
                if ids is None or len(ids) != shape[0]:
                    raise ValueError('OP evaluation batch requires canonical sample IDs')
                device_ids = batch.get('_device_ids', batch.get('device_ids'))
                circuit_ids = batch.get('_circuit_ids')
                for bi, sample_id in enumerate(ids):
                    if sample_id not in lookup or sample_id in seen:
                        raise ValueError('OP evaluation sample missing or repeated: '+str(sample_id))
                    seen.add(sample_id)
                    row = lookup[sample_id]
                    circuit = row['circuit_id']
                    if circuit_ids is not None and circuit_ids[bi] != circuit:
                        raise ValueError('OP evaluation circuit metadata mismatch')
                    devices = sorted(row['devices'], key=lambda item: item['device_id'])
                    if device_ids is not None and list(device_ids[bi]) != [d['device_id'] for d in devices]:
                        raise ValueError('OP evaluation device order differs from canonical order')
                    if len(devices) > shape[1] or bool(masks[bi, len(devices):].any()):
                        raise ValueError('OP evaluation device axis/padding mismatch')
                    sample_counts[circuit] += 1
                    group = circuits[circuit]
                    for j, name in enumerate(names):
                        # The resident context deliberately removes globally
                        # untrained fields before normalization/float32 casts.
                        # Coverage must nevertheless disclose these held-out
                        # labels, without transforming their potentially huge
                        # raw values. Count canonical eligible observations.
                        count = sum(is_op_target(device)
                                    and device.get('op', {}).get(name) is not None
                                    and math.isfinite(float(device['op'][name]))
                                    for device in devices)
                        pooled.observed[name] += count
                        group.observed[name] += count
                        ys, ps, yn, pn = [], [], [], []
                        for di in masks[bi, :, j].nonzero(as_tuple=False).flatten().tolist():
                            raw = devices[di].get('op', {}).get(name)
                            if (not is_op_target(devices[di]) or raw is None
                                    or not math.isfinite(float(raw))):
                                raise ValueError('Observed OP mask contradicts canonical truth')
                            truth = float(raw)
                            estimate = float(decoded[bi, di, j])
                            target_normalized = transform_value(truth, stats, j)
                            prediction_normalized = float(normalized[bi, di, j])
                            ys.append(truth)
                            ps.append(estimate)
                            yn.append(target_normalized)
                            pn.append(prediction_normalized)
                            if output is not None:
                                output.write(json.dumps(dict(sample_id=sample_id, circuit_id=circuit,
                                    device_id=devices[di]['device_id'], field=name,
                                    truth=truth, prediction=estimate, truth_normalized=target_normalized,
                                    prediction_normalized=prediction_normalized), allow_nan=False,
                                    ensure_ascii=False, separators=(',', ':'))+'\n')
                        for accumulator in (pooled, group):
                            accumulator.physical[name].update(ys, ps)
                            accumulator.normalized[name].update(yn, pn)
            if seen != set(lookup):
                raise ValueError('OP evaluation did not visit the complete saved split')
    finally:
        model.train(was_training)
    return dict(format='op_test_report_v1', split=split, count=len(seen), fields=names,
                inference_uses_true_op=False, truth_used_for='scoring_only',
                physical_units='canonical OP field units',
                normalized_error_space='saved train-fitted OP transform and standardization',
                pooling='all valid physical-device observations within each field',
                **pooled.result(trained), circuits={name: dict(count=sample_counts[name],
                    **value.result(trained)) for name, value in sorted(circuits.items())})
