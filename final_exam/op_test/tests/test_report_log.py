"""Readable OP metrics, with saved-report replay independent of training imports."""
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from final_exam.op_test.report_log import format_report, main, print_report


def report(*, model='op_device_baseline', seed=17, split='test', circuit='amp_a'):
    metrics = {
        'id': dict(count=6, observed_count=8, unsupported_count=2, trained_field=True,
                   mae=1.25e-9, rmse=2.5e-9, r2=.875,
                   normalized_mse=.0625, normalized_rmse=.25),
        'cgg': dict(count=0, observed_count=3, unsupported_count=3, trained_field=False,
                    mae=None, rmse=None, r2=None,
                    normalized_mse=None, normalized_rmse=None),
    }
    return dict(format='op_test_report_v1', model=model, seed=seed, split=split,
                count=3, fields=list(metrics), normalized_mse=.0625, metrics=metrics,
                circuits={circuit: dict(count=3, normalized_mse=.0625,
                                        metrics=deepcopy(metrics))})


def metric_lines(text, field):
    return [line for line in text.splitlines()
            if line.replace('|', ' ').split()[:1] == [field]]


def numbers(text):
    return [float(value) for value in re.findall(
        r'(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', text)]


def save(run, value):
    path = (run / 'training' / f'seed_{value["seed"]}' / value['model'] /
            f'report_{value["split"]}.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def snapshot(run):
    return {str(p.relative_to(run)): p.read_bytes() for p in run.rglob('*') if p.is_file()}


def test_single_circuit_preserves_small_physical_errors_and_undefined_metrics(capsys):
    value = report()
    before = deepcopy(value)
    text = format_report(value, report_path='/saved/report_test.json')
    assert 'op_device_baseline' in text and '17' in text
    assert 'test' in text.lower() and 'amp_a' in text
    assert '/saved/report_test.json' in text
    # A single-circuit report must not print the same values twice.
    assert len(metric_lines(text, 'id')) == 1
    actual = numbers(metric_lines(text, 'id')[0])
    for expected in (6, 1.25e-9, 2.5e-9, .875, .0625, .25):
        assert any(number == pytest.approx(expected, rel=1e-5, abs=0) for number in actual)
    empty = metric_lines(text, 'cgg')
    assert len(empty) == 1 and empty[0].count('NA') >= 5
    assert value == before
    print_report(value, report_path='/saved/report_test.json')
    assert capsys.readouterr().out.strip() == text.strip()


def test_joint_report_keeps_pooled_and_circuit_metrics_distinct():
    value = report()
    value['circuits']['amp_b'] = deepcopy(value['circuits']['amp_a'])
    value['circuits']['amp_a']['metrics']['id']['r2'] = -.5
    value['circuits']['amp_b']['metrics']['id']['r2'] = -.25
    value['count'] = 6
    text = format_report(value)
    assert 'pooled' in text.lower()
    assert 'amp_a' in text and 'amp_b' in text
    lines = metric_lines(text, 'id')
    assert len(lines) == 3
    for expected in (.875, -.5, -.25):
        assert any(expected in numbers(line) for line in lines)


def test_cli_defaults_to_test_and_reads_multiple_runs_without_modification(tmp_path, capsys):
    first, second = tmp_path/'first', tmp_path/'second'
    save(first, report())
    save(first, report(split='val'))
    save(second, report(model='op_device_lasd_v9', seed=29, circuit='amp_b'))
    before = snapshot(tmp_path)
    main(['--run', str(first), str(second)])
    text = capsys.readouterr().out
    assert 'op_device_baseline' in text and 'op_device_lasd_v9' in text
    assert 'amp_a' in text and 'amp_b' in text
    assert not re.search(r'\bval\b', text.lower())
    assert len(metric_lines(text, 'id')) == 2
    assert snapshot(tmp_path) == before


def test_cli_filters_models_seeds_and_allows_validation_report(tmp_path, capsys):
    for model in ('op_device_baseline', 'op_device_lasd_v7'):
        for seed in (17, 29):
            for split in ('val', 'test'):
                save(tmp_path, report(model=model, seed=seed, split=split))
    main(['--run', str(tmp_path), '--models', 'op_device_lasd_v7', '--seeds', '29',
          '--splits', 'val', 'test'])
    text = capsys.readouterr().out
    assert 'op_device_baseline' not in text
    assert 'op_device_lasd_v7' in text
    assert 'seed_17' not in text
    assert re.search(r'\bval\b', text.lower())
    assert re.search(r'\btest\b', text.lower())
    assert len(metric_lines(text, 'id')) == 2


@pytest.mark.parametrize('filters', [[], ['--models', 'missing_model']])
def test_cli_fails_explicitly_when_no_saved_reports_match(tmp_path, filters):
    (tmp_path/'training').mkdir()
    if filters:
        save(tmp_path, report())
    with pytest.raises(SystemExit) as error:
        main(['--run', str(tmp_path), *filters])
    assert error.value.code not in (None, 0)


def test_saved_report_cli_does_not_import_training_or_numeric_libraries(tmp_path):
    save(tmp_path, report())
    root = Path(__file__).resolve().parents[3]
    script = '''
import builtins
import sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'numpy'} or name in {
        'final_exam.op_test.run', 'final_exam.op_test.evaluate',
        'final_exam.op_test.models', 'final_exam.op_test.data'}:
        raise AssertionError('Unexpected training dependency: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from final_exam.op_test.report_log import main
main(['--run', sys.argv[1]])
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], cwd=root,
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'op_device_baseline' in result.stdout
