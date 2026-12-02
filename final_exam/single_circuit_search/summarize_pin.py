"""Combine independent circuit reports without pooling circuits or choosing seeds.

The parent workbook is a view of saved child reports. Every configuration,
metric, training cost and status retains its circuit identity. Means and sample
standard deviations are recomputed over completed formal seeds within a single
circuit/model/metric; missing tasks remain visible.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile


FORMAT_PIN = 'single_circuit_search_pin_v1'
TABLES_PIN = ('SearchTrials', 'OPSearchTrials', 'BestConfigs', 'OPBestConfigs',
              'ConditionalSkips', 'TrainingCost')


def read_pin(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@contextmanager
def report_lock_pin(path):
    """Concurrent circuit completions serialize their short report updates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def child_path_pin(campaign, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('Child campaign paths must be relative to the parent campaign')
    child = (campaign / relative).resolve()
    if child == campaign or not child.is_relative_to(campaign):
        raise ValueError('Child campaign path escapes the parent campaign')
    return child


def _identities_pin(record):
    if record.get('format') != FORMAT_PIN:
        raise ValueError('Expected a single-circuit search parent campaign')
    circuits, models = record.get('circuits'), record.get('models')
    seeds = record.get('protocol', {}).get('seeds')
    for label, values in (('circuits', circuits), ('models', models)):
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f'Parent {label} must be distinct nonempty names')
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Parent formal seeds must be distinct nonnegative 32-bit integers')
    children = record.get('children')
    if not isinstance(children, dict) or set(children) != set(circuits):
        raise ValueError('Parent children must cover exactly the selected circuits')
    return circuits, models, seeds


def collect_pin(campaign):
    """Validate child identities and build a circuit-preserving report payload."""
    from final_exam.multi_circuit.summarize_pin import aggregate_pin, paired_pin

    campaign = Path(campaign).resolve()
    record = read_pin(campaign / 'campaign_pin.json')
    circuits, models, seeds = _identities_pin(record)
    tables = {name: [] for name in TABLES_PIN}
    details, statuses, circuit_statuses = [], [], []
    seen_paths = set()
    expected = {(model, seed) for model in models for seed in seeds}
    for circuit in circuits:
        child = child_path_pin(campaign, record['children'][circuit])
        if child in seen_paths:
            raise ValueError('Different circuits cannot share one child campaign')
        seen_paths.add(child)
        child_record_path = child / 'campaign_pin.json'
        report_path = child / 'reports_pin/summary_pin.json'
        state_path = child / 'status_pin.json'
        worker_state = read_pin(state_path) if state_path.is_file() else {}
        saved = {}
        if child_record_path.is_file():
            child_record = read_pin(child_record_path)
            protocol = child_record.get('protocol', {})
            if (not child_record.get('single_search')
                    or protocol.get('dataset', {}).get('train_circuits') != [circuit]
                    or child_record.get('models') != models
                    or protocol.get('seeds') != seeds):
                raise ValueError(f'{circuit}: child circuit/model/seed identity differs from its parent')
            if child_record.get('source_digest') != record.get('source_digest'):
                raise ValueError(f'{circuit}: child source snapshot differs from its parent')
            if report_path.is_file():
                saved = read_pin(report_path)
                if (saved.get('protocol') != protocol
                        or saved.get('source_digest') != child_record.get('source_digest')):
                    raise ValueError(f'{circuit}: saved report has incompatible protocol/source identity')
        elif report_path.exists():
            raise ValueError(f'{circuit}: report exists without a child campaign identity')

        states = {}
        for row in saved.get('RunStatus', []):
            key = (row['model'], row['seed'])
            if key not in expected or key in states:
                raise ValueError(f'{circuit}: unexpected or duplicate formal task status: {key}')
            states[key] = row
        circuit_details, seen_rows = [], set()
        for row in saved.get('SeedDetails', []):
            # A one-circuit child also has pooled/macro aliases. Those are not
            # additional observations and must not be appended to this table.
            if row.get('view') != 'PerCircuit':
                continue
            task = (row['model'], row['seed'])
            key = (*task, row['metric'])
            if (row.get('circuit') != circuit or task not in expected
                    or not isinstance(row['metric'], str) or not row['metric']
                    or key in seen_rows):
                raise ValueError(f'{circuit}: unexpected or duplicate formal metric identity')
            if states.get(task, {}).get('status') != 'complete':
                raise ValueError(f'{circuit}: formal metrics need a completed task status')
            if type(row.get('count')) is not int or row['count'] < 0:
                raise ValueError(f'{circuit}: metric count must be a nonnegative integer')
            for statistic in ('mae', 'rmse', 'r2', 'normalized_rmse'):
                value = row.get(statistic)
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError(f'{circuit}: nonfinite formal metric {statistic}')
            seen_rows.add(key)
            circuit_details.append(dict(row, child_campaign=str(child)))
        details.extend(circuit_details)
        reported = {(row['model'], row['seed']) for row in circuit_details}
        complete_tasks = set()
        for model in models:
            for seed in seeds:
                key = model, seed
                state = states.get(key, {'model': model, 'seed': seed, 'status': 'not_started'})
                if state['status'] == 'complete' and key in reported:
                    complete_tasks.add(key)
                statuses.append(dict(state, circuit=circuit, child_campaign=str(child),
                    reported_metrics=key in reported,
                    report_status=('missing_metrics' if state['status'] == 'complete' and key not in reported
                                   else 'available' if key in reported else 'pending')))
        worker_status = worker_state.get('status', 'not_started')
        if worker_status in ('failed', 'failed_export') or any(row.get('status') == 'failed' for row in states.values()):
            status = 'failed'
        elif worker_status == 'running':
            status = 'running'
        elif worker_status == 'complete' and complete_tasks == expected:
            status = 'complete'
        elif saved or worker_status != 'not_started':
            status = 'incomplete'
        else:
            status = 'not_started'
        circuit_statuses.append(dict(circuit=circuit, status=status, worker_status=worker_status,
            expected_formal_runs=len(expected), completed_formal_runs=len(complete_tasks),
            missing_formal_runs=len(expected - complete_tasks), report_available=bool(saved),
            child_campaign=str(child), report_path=str(report_path), error=worker_state.get('error')))

        for table in TABLES_PIN:
            seen_winners = set()
            for row in saved.get(table, []):
                if row.get('model') not in models or row.get('circuit', circuit) != circuit:
                    raise ValueError(f'{circuit}: {table} contains a foreign model/circuit')
                if table in ('BestConfigs', 'OPBestConfigs'):
                    if row['model'] in seen_winners:
                        raise ValueError(f'{circuit}: duplicate {table} winner')
                    seen_winners.add(row['model'])
                tables[table].append(dict(row, circuit=circuit, child_campaign=str(child)))

    summaries = aggregate_pin(details)
    baseline = record['protocol'].get('baseline', 'device_op_cascade_pin')
    return dict(format=FORMAT_PIN, status=('complete' if all(row['status'] == 'complete'
                    for row in circuit_statuses) else 'incomplete'),
        PerCircuit=summaries, SeedDetails=details, RunStatus=statuses,
        CircuitStatus=circuit_statuses, PairedComparison=paired_pin(details, baseline),
        **tables, protocol=record['protocol'], circuits=circuits, models=models,
        source_digest=record.get('source_digest'), smoke=record.get('smoke', False),
        aggregation='Independent models/configurations per circuit; sample standard deviation '
                    'over completed formal seeds only; no pooling or averaging across circuits.')


def export_pin(campaign):
    """Atomically refresh the parent JSON/workbook; never modify child artifacts."""
    from openpyxl import Workbook
    from final_exam.multi_circuit.summarize_pin import sheet_pin

    campaign = Path(campaign).resolve()
    directory = campaign / 'reports_pin'
    with report_lock_pin(directory / 'report_pin.lock'):
        result = collect_pin(campaign)
        book = Workbook()
        book.remove(book.active)
        for name in ('PerCircuit', 'SeedDetails', 'CircuitStatus', 'RunStatus', *TABLES_PIN,
                     'PairedComparison'):
            sheet_pin(book, name, result[name])
        sheet_pin(book, 'Protocol', [dict(setting=name, value=value)
            for name, value in result['protocol'].items()] + [
                dict(setting='status', value=result['status']),
                dict(setting='aggregation', value=result['aggregation']),
                dict(setting='source_digest', value=result['source_digest']),
                dict(setting='smoke', value=result['smoke']),
                dict(setting='selection', value='OP validation loss first, then within-circuit '
                     'equal-metric validation R2; fresh formal OP weights for each seed'),
                dict(setting='incomplete', value='Missing and failed model/seed tasks are retained '
                     'in RunStatus. Partial means are not completed all-seed results.'),
            ])
        # Finish both serializations before publishing either derived artifact.
        with tempfile.TemporaryDirectory(prefix='.summary-', dir=directory) as temporary:
            temporary = Path(temporary)
            json_path = temporary / 'summary_pin.json'
            json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                                 encoding='utf-8')
            workbook_path = temporary / 'summary_pin.xlsx'
            book.save(workbook_path)
            os.replace(json_path, directory / 'summary_pin.json')
            os.replace(workbook_path, directory / 'summary_pin.xlsx')
        print(f'Combined workbook: {directory / "summary_pin.xlsx"}', flush=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path, help='Parent campaign directory')
    parser.add_argument('--campaign', type=Path)
    args = parser.parse_args(argv)
    if (args.source is None) == (args.campaign is None):
        parser.error('Supply a parent campaign path, either positionally or with --campaign')
    export_pin(args.campaign or args.source)


if __name__ == '__main__':
    main()
