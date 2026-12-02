"""Exercise the real shell, frozen source, fit subprocesses and replayed campaign."""
import json
import os
from pathlib import Path
import subprocess
import sys

from final_exam.single_circuit_search import launch_pin as launch
from final_exam.tests.test_run_pin import tiny_inputs


def test_local_snapshot_search_formal_reports_and_idempotent_resume(tmp_path, monkeypatch):
    _, cfg, data, _ = tiny_inputs(tmp_path)
    cfg['final_exam_pin']['model_overrides'] = {}
    configs = tmp_path / 'configs_pin'
    (configs / 'models').mkdir(parents=True)
    (configs / 'search_spaces').mkdir()
    (configs / 'models/mlp_pin.json').write_text(json.dumps(cfg))
    (configs / 'search_spaces/mlp_pin.json').write_text(json.dumps(
        {'grid': {'op_transfer.lr': [0.001, 0.002]}}))
    protocol = json.loads((launch.TASK_ROOT / 'configs_pin/protocol_pin.json').read_text())
    protocol['dataset']['split_ratios'] = [.6, .2, .2]
    protocol['seeds'] = [17]
    (configs / 'protocol_pin.json').write_text(json.dumps(protocol))
    task_root = tmp_path / 'task_pin'
    monkeypatch.setattr(launch, 'TASK_ROOT', task_root)
    monkeypatch.setenv('JEPA_CONDA_HOME', '')
    monkeypatch.setenv('JEPA_CONDA_ENV', '')
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('MKL_NUM_THREADS', '1')
    launch.main(['--circuits', 'synthetic_0', '--models', 'mlp_pin',
        '--canonical-data', str(data), '--config-dir', str(configs),
        '--protocol', str(configs / 'protocol_pin.json'),
        '--local', '--device', 'cpu', '--smoke'])
    campaign, = (task_root / 'results_pin').iterdir()
    record = launch.verify_campaign_pin(campaign)
    child = campaign / record['children']['synthetic_0']
    report = json.loads((campaign / 'reports_pin/summary_pin.json').read_text())
    assert report['status'] == 'complete'
    assert len(report['SearchTrials']) == 2
    assert len(report['BestConfigs']) == 1
    assert report['CircuitStatus'][0]['completed_formal_runs'] == 1
    assert {row['circuit'] for row in report['SeedDetails']} == {'synthetic_0'}
    assert {row['seed'] for row in report['SeedDetails']} == {17}
    assert (campaign / 'reports_pin/summary_pin.xlsx').is_file()
    assert (child / 'reports_pin/summary_pin.xlsx').is_file()
    assert not list((child / 'search_pin').rglob('test_predictions_pin.npz'))
    attempts = sorted(child.rglob('attempt_*_pin'))
    assert len(attempts) == 3
    checkpoints = {p: p.stat().st_mtime_ns for p in child.rglob('checkpoint_pin.pt')}
    assert checkpoints

    # The original input config/grid may change; resuming must use the saved plan.
    (configs / 'models/mlp_pin.json').write_text('{}')
    launch.main(['--campaign', str(campaign), '--local'])
    assert sorted(child.rglob('attempt_*_pin')) == attempts
    assert all(p.stat().st_mtime_ns == timestamp for p, timestamp in checkpoints.items())
    assert json.loads((child / 'status_pin.json').read_text())['status'] == 'complete'
    # This is the documented positional shell entry point, not only the Python API.
    result = subprocess.run(['bash', str(Path(__file__).resolve().parents[1] / 'summarize_pin.sh'),
        str(campaign)], capture_output=True, text=True, env={**os.environ,
        'JEPA_PYTHON': sys.executable})
    assert result.returncode == 0, result.stderr
