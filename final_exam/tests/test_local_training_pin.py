"""The local PIN entrypoints must work from an unpacked project outside a shell."""
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from device_jepa.sampling import select_sample_ids


ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    'single_circuit_pin': ['--circuit', 'TinyA'],
    'single_circuit_search': ['--circuits', 'TinyA'],
    'multi_circuit': ['--circuits', 'TinyA', 'TinyB'],
}


def _run(root, task, raw, *extra):
    # Absolute Python path, unrelated working directory, no git/bash/sbatch.
    script = root / 'final_exam' / task / 'train_local_pin.py'
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8',
           'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    for key in ('PYTHONPATH', 'JEPA_PYTHON', 'JEPA_CODE_COMMIT', 'SLURM_JOB_ID'):
        env.pop(key, None)
    if os.name != 'nt':
        env['PATH'] = str(raw.parent / 'no tools')
    return subprocess.run([sys.executable, str(script), *TASKS[task], '--models', 'mlp_pin',
                           '--seeds', '17', '--raw-root', str(raw), '--device', 'cpu', *extra],
                          cwd=raw.parent, env=env, capture_output=True, text=True, encoding='utf-8',
                          errors='replace', timeout=180)


@pytest.mark.parametrize('task', TASKS)
def test_local_preview_without_database_or_scheduler(task, tmp_path):
    result = _run(ROOT, task, tmp_path / 'not downloaded', '--samples', '1234',
                  '--sampling-seed', '79', '--dry-run')
    assert result.returncode == 0, result.stdout + result.stderr
    summary, _ = json.JSONDecoder().raw_decode(result.stdout.lstrip())
    assert summary['max_samples_per_circuit'] == 1234
    assert summary['sampling_seed'] == 79
    assert summary['device'] == 'cpu'
    assert 'sbatch ' not in result.stdout
    assert not list(tmp_path.iterdir())


def test_local_rejects_zero_sample_budget(tmp_path):
    result = _run(ROOT, 'single_circuit_pin', tmp_path / 'missing', '--samples', '0', '--dry-run')
    assert result.returncode == 2
    assert 'positive' in result.stderr


@pytest.mark.parametrize('args, expected', [(['--samples', 'all'], None),
                                            (['--samples', '2000', '--smoke'], 100)])
def test_local_search_full_dataset_or_smoke_cap(tmp_path, args, expected):
    result = _run(ROOT, 'multi_circuit', tmp_path / 'missing', *args, '--dry-run')
    assert result.returncode == 0, result.stdout + result.stderr
    summary, _ = json.JSONDecoder().raw_decode(result.stdout.lstrip())
    assert summary['max_samples_per_circuit'] == expected


@pytest.mark.parametrize('task', ['single_circuit_search', 'multi_circuit'])
def test_local_resume_does_not_replace_the_saved_subset(task, tmp_path):
    result = _run(ROOT, task, tmp_path / 'missing', '--campaign', str(tmp_path),
                  '--samples', '100', '--dry-run')
    assert result.returncode == 2
    assert '--samples' in result.stderr and 'resume' in result.stderr


@pytest.mark.parametrize('task', ['single_circuit_search', 'multi_circuit'])
def test_lasd_op_and_performance_receive_same_subset_before_grid_expansion(task):
    from importlib import import_module
    launch = import_module(f'final_exam.{task}.launch_pin')
    config = ROOT / 'final_exam' / task / 'configs_pin'
    model = 'lasd_graph_layer_headwise_detach_pin_v10'
    circuits = ['TinyA', 'TinyB']
    protocol, plans = launch.build_plan_pin(
        [model], circuits, config, config / 'protocol_pin.json', [17], 11,
        samples=321, sampling_seed=70)
    datasets = [(protocol['dataset'], circuits)]
    groups = [(plans, circuits)] if task == 'multi_circuit' else [(plans[c], [c]) for c in circuits]
    for plan, expected_circuits in groups:
        item = plan[model]
        assert item['op_search']['trials'] and item['trials']
        for trial in [item, *item['op_search']['trials'], *item['trials']]:
            datasets.append((trial['config']['dataset'], expected_circuits))
    for dataset, expected_circuits in datasets:
        assert dataset['train_circuits'] == expected_circuits
        assert dataset['max_samples_per_circuit'] == 321
        assert dataset['sampling_seed'] == 70


@pytest.mark.parametrize('task', TASKS)
def test_local_defaults_without_torch_or_raw_files(task, tmp_path):
    script = ROOT / 'final_exam' / task / 'train_local_pin.py'
    preview = subprocess.check_output([sys.executable, '-S', str(script), '--dry-run'],
                                      cwd=tmp_path, text=True, encoding='utf-8')
    summary, _ = json.JSONDecoder().raw_decode(preview.lstrip())
    assert summary['max_samples_per_circuit'] == 1000
    assert summary['sampling_seed'] == 17
    assert summary['device'] == 'auto'
    assert summary.get('formal_seeds', summary.get('seeds')) == [17]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('task', ['single_circuit_search', 'multi_circuit'])
def test_local_fixed_config_resume_stays_in_train_mode(task, tmp_path, monkeypatch, capsys):
    from importlib import import_module
    launch = import_module(f'final_exam.{task}.launch_pin')
    dataset = dict(train_circuits=['A', 'B'], max_samples_per_circuit=200, sampling_seed=98)
    saved = dict(fixed_config=True, protocol=dict(dataset=dataset, seeds=[29], search_seed=11),
                 circuits=['A', 'B'], models=['mlp_pin'], device='cpu', smoke=False)
    model_plan = {'mlp_pin': {'trials': [{}]}}
    plans = model_plan
    if task == 'single_circuit_search':
        plans = {c: model_plan for c in saved['circuits']}
        monkeypatch.setattr(launch, 'verify_campaign_pin', lambda _: saved)
    (tmp_path / 'campaign_pin.json').write_text(json.dumps(saved))
    (tmp_path / 'plan_pin.json').write_text(json.dumps(plans))
    monkeypatch.setattr(launch, 'submit_pin', lambda *args: None)
    launch.main(['--dry-run', '--campaign', str(tmp_path)], local_defaults={
        'samples': 1000, 'sampling_seed': 17, 'device': 'auto', 'mode': 'all'})
    output = capsys.readouterr().out
    summary, _ = json.JSONDecoder().raw_decode(output[output.index('{'):])
    assert summary['total_search_runs'] == 0
    assert summary['max_samples_per_circuit'] == 200 and summary['sampling_seed'] == 98
    assert summary['formal_seeds'] == [29] and summary['device'] == 'cpu'


def _make_raw(raw, circuit):
    from tests.test_adapter import fixture as make_raw_fixture

    directory = raw / circuit
    directory.mkdir(parents=True)
    make_raw_fixture(directory, circuit)
    # Replicate only the fully labelled row, vary width and all performance
    # labels so both circuit-level validation R² scores are defined.
    offset = 0.5 if circuit == 'TinyB' else 0.0
    with closing(sqlite3.connect(directory / 'sampling_history.sqlite3')) as db:
        for table in ('samples', 'dc_operating_points', 'dc_device_operating_points'):
            rows = db.execute(f'SELECT * FROM {table} WHERE sample_id = 2').fetchall()
            db.execute(f'DELETE FROM {table}')
            for sid in range(1, 41):
                for original in rows:
                    row = [sid, *original[1:]]
                    if table == 'samples':
                        row[1:4] = [f'design-{sid}', json.dumps([sid + offset, 0.5, 3, 1e-6]),
                                    json.dumps([10 + sid, 1e6 * sid, 3 + sid])]
                    db.execute(f'INSERT INTO {table} VALUES ({",".join("?" for _ in row)})', row)
        db.execute('UPDATE dc_device_operating_points SET w_um=sample_id+?', (offset,))
        db.execute("UPDATE dc_device_operating_points SET saturation_margin_v=-0.1 WHERE device_name='XN'")
        db.commit()


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.mark.skipif(os.environ.get('RUN_LOCAL_PIN_E2E') != '1',
                    reason='Set RUN_LOCAL_PIN_E2E=1 to train three CPU smoke experiments')
def test_local_raw_sqlite_training_from_unpacked_sources(tmp_path):
    root, raw = tmp_path / '本地 PIN', tmp_path / '电路 data'
    for folder in ('device_jepa', 'experiments', 'final_exam', 'scripts', 'configs'):
        shutil.copytree(ROOT / folder, root / folder,
                        ignore=shutil.ignore_patterns('*.sh', '__pycache__', '.pytest_cache', 'tests',
                                                     'results*', 'logs*', 'hpc_logs*', 'cache*'))
    shutil.copyfile(ROOT / 'pyproject.toml', root / 'pyproject.toml')
    for circuit in ('TinyA', 'TinyB'):
        _make_raw(raw, circuit)
    originals = {p: p.read_bytes() for p in raw.rglob('*.sqlite3')}
    for task in TASKS:
        path = root / 'final_exam' / task
        if task != 'single_circuit_pin':
            # Only one candidate, keeping the real selection + formal seed steps.
            (path / 'configs_pin/search_spaces/mlp_pin.json').write_text(
                '{"grid":{"model.ffn_dim":[16]}}', encoding='utf-8')
        result = _run(root, task, raw, '--samples', '30', '--sampling-seed', '79', '--smoke')
        assert result.returncode == 0, result.stdout + result.stderr
        output, = (path / 'results_pin').iterdir()
        if task == 'single_circuit_pin':
            assert _read(output / 'run_pin.json')['status'] == 'complete'
            manifest = _read(output / 'training_pin/manifest_pin.json')
        else:
            assert (output / 'reports_pin/summary_pin.xlsx').is_file()
            attempts = set(output.rglob('attempt_*_pin'))
            resumed = _run(root, task, raw, '--campaign', str(output))
            assert resumed.returncode == 0, resumed.stdout + resumed.stderr
            assert attempts and attempts == set(output.rglob('attempt_*_pin'))
            if task == 'single_circuit_search':
                output = output / 'circuits_pin/TinyA'
            assert (output / 'selected_pin/mlp_pin.json').is_file()
            assert _read(output / 'training_pin/seed_17_pin/mlp_pin/status_pin.json')['status'] == 'complete'
            manifest = _read(output / 'data_pin/manifest_pin.json')
        selected = manifest['sampling']['circuits']
        assert set(selected) == ({'TinyA', 'TinyB'} if task == 'multi_circuit' else {'TinyA'})
        assert len(manifest['train']) + len(manifest['val']) + len(manifest['test']) == 30 * len(selected)
        for name, record in selected.items():
            ids = [f'{name}:{i}' for i in range(1, 41)]
            assert record['source_count'] == 40
            assert record['selected_ids'] == select_sample_ids(ids, name, 30, 79)
    for source, original in originals.items():
        assert source.read_bytes() == original
