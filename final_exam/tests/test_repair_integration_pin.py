"""Real CPU repair through a frozen training snapshot and isolated controller."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from device_jepa.data import synthetic_dataset
from final_exam.tests.test_run_pin import tiny_inputs
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin, expand_staged_grid_pin, read_pin
from final_exam.multi_circuit.launch_pin import snapshot_pin
from final_exam.multi_circuit.worker_pin import prepare_pin, model_worker_pin


def original_campaign(tmp_path, kind):
    data, cfg, data_path, _ = tiny_inputs(tmp_path)
    if kind == 'multi':
        data = synthetic_dataset(16)
        data['samples'] = [r for r in data['samples'] if r['circuit_id'] in ('synthetic_0', 'synthetic_1')]
        for row in data['samples']:
            row['devices'] = row['devices'][:4]
        data_path.write_text(json.dumps(data))
    circuits = sorted({r['circuit_id'] for r in data['samples']})
    cfg['dataset']['train_circuits'] = circuits
    cfg['final_exam_pin']['models'] = ['mlp_pin']
    cfg['final_exam_pin']['model_overrides'] = {}
    cfg['op_transfer']['epochs'] = {key: 1 for key in cfg['op_transfer']['epochs']}
    cfg['op_transfer']['torch_threads'] = 1
    plan = {'mlp_pin': expand_staged_grid_pin('mlp_pin', cfg,
        {'grid': {'model.ffn_dim': [8, 16]}})}
    origin = tmp_path / 'original_pin'
    files, commit = snapshot_pin(origin / 'source_pin')
    # Simulate a historical snapshot that has no new repair implementation.
    for name in list(files):
        if Path(name).name.startswith('repair_'):
            (origin / 'source_pin' / name).unlink()
            del files[name]
    protocol = dict(dataset=cfg['dataset'], normalization=cfg['normalization'],
        search_seed=11, seeds=[17, 29], selection='circuit_macro_val_r2', baseline='mlp_pin')
    record = dict(protocol=protocol, models=['mlp_pin'], source_files=files,
        source_digest=digest_pin(files), code_commit=commit,
        canonical_data=str(data_path), smoke=True, fixed_config=False, device='cpu',
        conda_home='', conda_env='', raw_root='',
        log_dir=str(tmp_path / 'original_logs_pin'), hpc_dir=str(tmp_path / 'original_hpc_pin'),
        storage={'mode': 'full'})
    if kind == 'multi':
        child = origin
        record['plan_digest'] = digest_pin(plan)
        atomic_pin(origin / 'plan_pin.json', plan)
    else:
        circuit = circuits[0]
        child = origin / 'circuits_pin' / circuit
        import shutil
        shutil.copytree(origin / 'source_pin', child / 'source_pin', copy_function=os.link)
        child_record = copy.deepcopy(record)
        child_record.update(single_search=True, parent_campaign=str(origin), plan_digest=digest_pin(plan))
        atomic_pin(child / 'campaign_pin.json', child_record)
        atomic_pin(child / 'plan_pin.json', plan)
        record.update(format='single_circuit_search_pin_v1', mode='all', circuits=circuits,
            children={circuit: f'circuits_pin/{circuit}'},
            child_record_digests={circuit: digest_pin(child_record)},
            plan_digest=digest_pin({circuit: plan}))
        record['campaign_digest'] = digest_pin(record)
        atomic_pin(origin / 'plan_pin.json', {circuit: plan})
    atomic_pin(origin / 'campaign_pin.json', record)
    prepare_pin(child)
    model_worker_pin(child, 0, 'all')
    selected = read_pin(child / 'selected_pin/mlp_pin.json')
    loser = next(t for t in plan['mlp_pin']['trials'] if t['id'] != selected['trial'])
    # A failed result with a surviving completed checkpoint can be recovered.
    for status_path in (child / 'search_pin/mlp_pin' / loser['id'] / 'status_pin.json',
                        child / 'training_pin/seed_29_pin/mlp_pin/status_pin.json'):
        state = read_pin(status_path)
        state.update(status='failed', error='simulated interrupted result publication')
        atomic_pin(status_path, state)
    return origin, child, record, selected


def checksums(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_saved_snapshot_repair_fills_trial_and_seed_without_changing_original(tmp_path, kind):
    from final_exam.common.repair_campaign_pin import create_repair_campaign_pin
    origin, old_child, record, old_selected = original_campaign(tmp_path, kind)
    before = checksums(origin)
    repaired, new_record = create_repair_campaign_pin(origin, kind, record, target=tmp_path / 'repair_pin')
    child = repaired if kind == 'multi' else repaired / new_record['children']['synthetic_0']
    assert (child / 'data_pin/ready_pin.json').read_bytes() == (old_child / 'data_pin/ready_pin.json').read_bytes()
    controller = Path(new_record['repair_pin']['controller_root']) / 'repair_worker_pin.py'
    # A hostile ambient PYTHONPATH must not replace the frozen training backend.
    poison = tmp_path / 'poison' / 'final_exam'
    poison.mkdir(parents=True)
    (poison / '__init__.py').write_text("raise RuntimeError('loaded wrong training source')\n")
    env = {**os.environ, 'PYTHONPATH': str(poison.parent)}
    actions = ['circuit'] if kind == 'single' else ['prepare', 'model', 'summary']
    for action in actions:
        command = [sys.executable, str(controller), '--campaign', str(repaired), '--kind', kind,
                   '--action', action, '--index', '0', '--max-rounds', '2', '--retry-delay', '0']
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    selected = read_pin(child / 'selected_pin/mlp_pin.json')
    assert selected['configuration_digest'] == old_selected['configuration_digest']
    assert all(t['status'] == 'complete' for t in read_pin(child / 'search_pin/mlp_pin/trials_pin.json'))
    reused = read_pin(child / 'training_pin/seed_17_pin/mlp_pin/status_pin.json')
    retried = read_pin(child / 'training_pin/seed_29_pin/mlp_pin/status_pin.json')
    assert reused['status'] == retried['status'] == 'complete'
    assert Path(reused['training_output']).is_relative_to(origin)
    assert Path(retried['training_output']).is_relative_to(repaired)
    assert (repaired / 'reports_pin/summary_pin.xlsx').is_file()
    assert checksums(origin) == before
