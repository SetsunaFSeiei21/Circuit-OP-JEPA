"""Readable OP evaluation logs, also available for saved runs without PyTorch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _number(value):
    # Significant digits preserve small currents/conductances; undefined R2 is
    # explicitly NA instead of being confused with a measured zero.
    return 'NA' if value is None else format(value, '.7g')


def _table(group):
    columns = ('field', 'count', 'MAE', 'RMSE', 'R2', 'norm_MSE', 'norm_RMSE',
               'observed', 'unsupported')
    rows = [columns]
    for field, metric in group['metrics'].items():
        rows.append((field, str(metric['count']),
                     *(_number(metric.get(key)) for key in
                       ('mae', 'rmse', 'r2', 'normalized_mse', 'normalized_rmse')),
                     str(metric.get('observed_count', 'NA')),
                     str(metric.get('unsupported_count', 'NA'))))
    widths = [max(len(row[i]) for row in rows) for i in range(len(columns))]
    return ['  '.join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                     for i, value in enumerate(row)) for row in rows]


def format_report(report, report_path=None):
    """Format saved numbers only; pooled metrics are never averaged from circuits."""
    lines = [f"[OP REPORT] model={report['model']} seed={report['seed']} "
             f"split={report['split']}"]
    if report_path is not None:
        lines.append('report=' + str(report_path))
    selection = report.get('selection')
    if selection:
        lines.append('validation_selection=' + json.dumps(selection, ensure_ascii=False,
                                                          sort_keys=True))
    lines.append('MAE/RMSE: canonical physical units; normalized errors: saved train-fitted '
                 'transforms; count: valid device labels; NA: unavailable/undefined.')
    circuits = report.get('circuits', {})
    label = 'pooled'
    if len(circuits) == 1:
        label += ' circuit=' + next(iter(circuits))
    groups = [(label, report)]
    if len(circuits) > 1:
        groups.extend(('circuit=' + name, group) for name, group in sorted(circuits.items()))
    for label, group in groups:
        lines.append(f"[{label}] samples={group['count']} "
                     f"normalized_mse={_number(group.get('normalized_mse'))}")
        lines.extend(_table(group))
    lines.append('[END OP REPORT]')
    return '\n'.join(lines)


def print_report(report, report_path=None):
    print(format_report(report, report_path), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', nargs='+', type=Path, required=True,
                        help='One or more saved experiment roots containing training/')
    parser.add_argument('--splits', nargs='+', choices=['val', 'test'], default=['test'])
    parser.add_argument('--models', nargs='+', help='Optional saved model names')
    parser.add_argument('--seeds', nargs='+', type=int, help='Optional saved training seeds')
    args = parser.parse_args(argv)
    reports = []
    for root in args.run:
        root = root.expanduser().resolve()
        if not (root / 'training').is_dir():
            parser.error('Missing training directory: ' + str(root / 'training'))
        found = 0
        for split in dict.fromkeys(args.splits):
            for path in sorted((root / 'training').glob(f'seed_*/*/report_{split}.json')):
                report = json.loads(path.read_text(encoding='utf-8'))
                if args.models is not None and report['model'] not in args.models:
                    continue
                if args.seeds is not None and report['seed'] not in args.seeds:
                    continue
                reports.append((path, report))
                found += 1
        if not found:
            parser.error('No matching saved OP reports in ' + str(root))
    for path, report in reports:
        print_report(report, path)


if __name__ == '__main__':
    main()
