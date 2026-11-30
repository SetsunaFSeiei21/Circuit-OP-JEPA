"""All-seed OP summaries; callable after every task and on interrupted runs.

This module uses the standard library only. Reported deviations are sample SDs
across independently trained seeds, never across circuits or device observations.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import tempfile


STATISTICS = ('mae', 'rmse', 'r2', 'normalized_mse', 'normalized_rmse')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.'+path.name+'.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='') as output:
            output.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _csv(path, rows, fallback):
    columns = list(dict.fromkeys(key for row in rows for key in row)) or fallback
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                         else value for key, value in row.items()})
    _atomic(path, '\ufeff'+output.getvalue())


def _mean_std(values):
    values = [float(value) for value in values if value is not None]
    if any(not math.isfinite(value) for value in values):
        raise ValueError('Nonfinite OP summary statistic')
    return (statistics.mean(values) if values else None,
            statistics.stdev(values) if len(values) > 1 else None, len(values))


def aggregate(rows, requested_seeds):
    """Aggregate per-seed measurements without selecting or ranking seeds."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['view'], row['circuit'], row['model'], row['split'], row['field'])].append(row)
    result = []
    for key, items in sorted(grouped.items()):
        view, circuit, model, split, field = key
        seeds = [row['seed'] for row in items]
        if len(seeds) != len(set(seeds)):
            raise ValueError('Duplicate OP seed reports in one aggregation group')
        if any(seed not in requested_seeds for seed in seeds):
            raise ValueError('Unexpected OP seed outside saved run settings')
        value = dict(view=view, circuit=circuit, model=model, split=split, field=field,
                     requested_seed_count=len(requested_seeds), completed_seed_count=len(seeds),
                     seeds=sorted(seeds), missing_seeds=[seed for seed in requested_seeds if seed not in seeds],
                     valid_count_min=min(row['count'] for row in items),
                     valid_count_max=max(row['count'] for row in items))
        for statistic in STATISTICS:
            mean, std, n = _mean_std([row.get(statistic) for row in items])
            value.update({statistic+'_mean': mean, statistic+'_std': std,
                          statistic+'_seed_count': n,
                          statistic+'_mean_std': ('NA' if mean is None else
                              f'{mean:.6g} ± {std:.6g}' if std is not None else f'{mean:.6g} ± NA')})
        result.append(value)
    return result


def summarize(run_dir):
    """Read saved completed tasks and write JSON plus numeric CSV tables.

    A task is complete only when both evaluation reports, cost and selected
    checkpoint exist. Interrupted tasks remain explicit and never contribute a
    validation-only seed to a test comparison.
    """
    root = Path(run_dir).resolve()
    record = _read(root/'run.json')
    models, seeds = record['models'], record['seeds']
    if not models or not seeds or len(set(models)) != len(models) or len(set(seeds)) != len(seeds):
        raise ValueError('Saved OP run requires distinct nonempty models and seeds')
    if any(type(seed) is not int for seed in seeds):
        raise ValueError('Saved OP seeds must be integers')
    details, tasks, cost_details = [], [], []
    expected = ('report_val.json', 'report_test.json', 'cost.json', 'checkpoint.pt')
    for seed in seeds:
        for model in models:
            folder = root/'training'/f'seed_{seed}'/model
            missing = [name for name in expected if not (folder/name).is_file()]
            task = dict(model=model, seed=seed, status='incomplete' if missing else 'complete',
                        missing_artifacts=missing, directory=str(folder.relative_to(root)))
            status_path = folder/'status.json'
            if status_path.is_file():
                task['recorded_status'] = _read(status_path).get('status')
                if task['recorded_status'] in ('failed', 'running'):
                    task['status'] = 'incomplete'
            tasks.append(task)
            if task['status'] != 'complete':
                continue
            cost = _read(folder/'cost.json')
            cost_details.append(dict(model=model, seed=seed, parameters=cost.get('parameters'),
                trainable_parameters=cost.get('trainable_parameters'), seconds=cost.get('seconds'),
                epochs=cost.get('epochs'), optimizer_steps=cost.get('optimizer_steps')))
            for split in ('val', 'test'):
                report = _read(folder/f'report_{split}.json')
                if (report.get('split') != split or report.get('model', model) != model
                        or report.get('seed', seed) != seed):
                    raise ValueError('OP report identity differs from saved task: '+str(folder))
                circuits = report['circuits']
                if set(circuits) != set(record['circuits']):
                    raise ValueError('OP report circuit coverage differs from saved run')
                for view, circuit, payload in [('pooled', '__pooled__', report)] + [
                        ('per_circuit', name, item) for name, item in sorted(circuits.items())]:
                    for field, metric in payload['metrics'].items():
                        details.append(dict(view=view, circuit=circuit, model=model, seed=seed,
                            split=split, field=field, count=metric['count'],
                            **{key: metric.get(key) for key in STATISTICS}))
    aggregated = aggregate(details, seeds)
    costs = []
    for model in models:
        items = [item for item in cost_details if item['model'] == model]
        item = dict(model=model, completed_seed_count=len(items), requested_seed_count=len(seeds))
        for key in ('parameters', 'trainable_parameters', 'seconds', 'epochs', 'optimizer_steps'):
            mean, std, count = _mean_std([value.get(key) for value in items])
            item.update({key+'_mean': mean, key+'_std': std, key+'_seed_count': count})
        costs.append(item)
    complete = all(task['status'] == 'complete' for task in tasks)
    result = dict(format='op_test_summary_v1', mode=record.get('mode'),
        models=models, seeds=seeds, circuits=record['circuits'], complete=complete,
        completed_tasks=sum(task['status'] == 'complete' for task in tasks), total_tasks=len(tasks),
        seed_policy='all completed requested seeds; no best/worst seed selection',
        std_policy='sample standard deviation across seeds (ddof=1); null for fewer than two values',
        pooled_policy='each seed pools valid physical-device observations before computing metrics',
        partial_run_warning=None if complete else 'Some requested tasks are incomplete; compare seed coverage explicitly.',
        per_circuit=[row for row in aggregated if row['view'] == 'per_circuit'],
        pooled=[row for row in aggregated if row['view'] == 'pooled'],
        costs=costs, tasks=tasks, seed_details=details, cost_seed_details=cost_details)
    _atomic(root/'summary.json', json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    for name, rows, fallback in (
            ('per_circuit', result['per_circuit'], ['circuit', 'model', 'split', 'field']),
            ('pooled', result['pooled'], ['model', 'split', 'field']),
            ('seed_details', details, ['model', 'seed', 'split', 'circuit', 'field']),
            ('costs', costs, ['model', 'completed_seed_count']),
            ('tasks', tasks, ['model', 'seed', 'status'])):
        _csv(root/f'summary_{name}.csv', rows, fallback)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    report = summarize(args.run)
    print(f'OP summary: {report["completed_tasks"]}/{report["total_tasks"]} tasks complete')
    print(args.run.resolve()/'summary.json')


if __name__ == '__main__':
    main()
