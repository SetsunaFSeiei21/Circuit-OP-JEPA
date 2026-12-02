"""Independent per-circuit plans and one bounded Slurm array, without training."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from final_exam.single_circuit_search import launch_pin as launch


REPO = Path(__file__).resolve().parents[3]
CONFIGS = REPO / 'final_exam/single_circuit_search/configs_pin'
FORMAL_SEEDS = [17, 29, 43, 102, 2026, 3407]


def protocol_file(tmp_path, **overrides):
    value = json.loads((CONFIGS / 'protocol_pin.json').read_text())
    value.update(overrides)
    path = tmp_path / 'protocol_pin.json'
    path.write_text(json.dumps(value))
    return path


def build(tmp_path, circuits=('A', 'B'), models=('mlp_pin',), **kwargs):
    protocol = protocol_file(tmp_path)
    return launch.build_plan_pin(list(models), list(circuits), CONFIGS, protocol, **kwargs)


def submission_record(tmp_path, device='cuda'):
    campaign = tmp_path / 'campaign_pin'
    record = dict(format='single_circuit_search_pin_v1', circuits=['A', 'B'],
        models=['mlp_pin', 'device_op_cascade_pin'],
        protocol=dict(search_seed=11, seeds=FORMAL_SEEDS),
        children={'A': 'circuits_pin/A', 'B': 'circuits_pin/B'}, mode='all',
        device=device, code_commit='fixture', conda_home='', conda_env='',
        hpc_dir=str(tmp_path / 'hpc_logs_pin'), log_dir=str(tmp_path / 'logs_pin'))
    return campaign, record


def test_shared_model_grid_produces_independent_single_circuit_plans(tmp_path):
    before = {p: p.read_bytes() for p in CONFIGS.rglob('*.json')}
    protocol, plans = build(tmp_path)
    assert protocol['seeds'] == FORMAL_SEEDS
    assert protocol['search_seed'] == 11
    assert set(plans) == {'A', 'B'}
    left, right = plans['A']['mlp_pin'], plans['B']['mlp_pin']
    assert [x['parameters'] for x in left['trials']] == [x['parameters'] for x in right['trials']]
    for circuit, item in [('A', left), ('B', right)]:
        assert item['config']['dataset']['train_circuits'] == [circuit]
        assert item['config']['dataset']['ood_circuits'] == []
        assert all(t['config']['dataset']['train_circuits'] == [circuit] for t in item['trials'])
    left['trials'][0]['config']['model']['ffn_dim'] = 12345
    assert right['trials'][0]['config']['model']['ffn_dim'] != 12345
    assert all(p.read_bytes() == content for p, content in before.items())


def test_one_circuit_is_valid_and_smoke_only_caps_that_cohort(tmp_path):
    protocol, plans = build(tmp_path, circuits=('A',), smoke=True)
    assert set(plans) == {'A'}
    assert protocol['dataset']['max_samples_per_circuit'] == 100
    assert all(t['config']['dataset']['max_samples_per_circuit'] == 100
               for t in plans['A']['mlp_pin']['trials'])


def test_op_and_downstream_grids_are_separate_per_circuit(tmp_path):
    model = 'lasd_graph_layer_headwise_detach_pin_v10'
    _, plans = build(tmp_path, models=(model,))
    for circuit in ('A', 'B'):
        plan = plans[circuit][model]
        assert len(plan['op_search']['trials']) == 4
        assert len(plan['trials']) == 12
        for trial in plan['op_search']['trials'] + plan['trials']:
            assert trial['config']['dataset']['train_circuits'] == [circuit]
    plans['A'][model]['op_search']['trials'][0]['config']['op_predictor']['training']['lr'] = 1.
    assert plans['B'][model]['op_search']['trials'][0]['config']['op_predictor']['training']['lr'] != 1.


@pytest.mark.parametrize('circuits,models,seeds,search_seed', [
    ([], ['mlp_pin'], FORMAL_SEEDS, 11),
    (['A', 'A'], ['mlp_pin'], FORMAL_SEEDS, 11),
    (['../A'], ['mlp_pin'], FORMAL_SEEDS, 11),
    (['A'], [], FORMAL_SEEDS, 11),
    (['A'], ['mlp_pin', 'mlp_pin'], FORMAL_SEEDS, 11),
    (['A'], ['mlp_pin'], [17, 17], 11),
    (['A'], ['mlp_pin'], [-1], 11),
    (['A'], ['mlp_pin'], [11, 17], 11),
])
def test_invalid_identity_or_seed_plan_is_rejected(tmp_path, circuits, models, seeds, search_seed):
    with pytest.raises(ValueError):
        launch.build_plan_pin(models, circuits, CONFIGS, protocol_file(tmp_path), seeds, search_seed)


def test_search_budget_counts_both_op_and_downstream_trials(tmp_path):
    protocol = protocol_file(tmp_path, max_trials_per_model=15)
    with pytest.raises(ValueError, match='budget|max_trials|grid'):
        launch.build_plan_pin(['lasd_graph_layer_headwise_detach_pin_v10'], ['A'],
                              CONFIGS, protocol)


def test_one_slurm_array_element_per_circuit_not_per_model_or_trial(tmp_path):
    campaign, record = submission_record(tmp_path)
    calls = []
    def fake(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, '12345;cluster\n', '')
    with patch.object(launch.subprocess, 'run', side_effect=fake):
        launch.submit_pin(campaign, record, False, False, 2,
            dict(cpus=8, mem='80G', time='10-00:00:00', account='b_phzhwu', partition='ex01A800'))
    assert len(calls) == 1
    command = calls[0]
    assert command[0] == 'sbatch'
    assert '--array=0-1%2' in command
    assert '--gres=gpu:1' in command and '--mem=80G' in command
    assert not any(x.startswith('--dependency=') for x in command)
    assert '--chdir=' + str(campaign / 'source_pin') in command
    assert str(campaign / 'source_pin/final_exam/single_circuit_search/run_single_pin.sh') in command
    saved = json.loads((Path(record['hpc_dir']) / 'submission_latest_pin.json').read_text())
    assert saved['array_circuits'] == {'0': 'A', '1': 'B'}
    assert '12345' in json.dumps(saved)


def test_cpu_submission_does_not_reserve_gpu_and_failure_is_not_success(tmp_path):
    campaign, record = submission_record(tmp_path, device='cpu')
    commands = []
    def fail(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1, '', 'Invalid account')
    with patch.object(launch.subprocess, 'run', side_effect=fail), pytest.raises(RuntimeError, match='Invalid account'):
        launch.submit_pin(campaign, record, False, False, 1,
            dict(cpus=8, mem='80G', time='01:00:00', account='', partition=''))
    assert not any(x.startswith('--gres=') for x in commands[0])
    assert not (Path(record['hpc_dir']) / 'submission_latest_pin.json').exists()


def test_preview_requires_no_scheduler_raw_data_or_training_runtime(tmp_path, capsys):
    task = tmp_path / 'single_circuit_search'
    before = set(tmp_path.rglob('*'))
    with patch.object(launch, 'TASK_ROOT', task), \
         patch.object(launch.shutil, 'which', side_effect=AssertionError('preview probed scheduler')), \
         patch.object(launch.subprocess, 'run', side_effect=AssertionError('preview started subprocess')):
        launch.main(['--dry-run', '--circuits', 'A', 'B', '--models', 'mlp_pin',
            '--config-dir', str(CONFIGS), '--protocol', str(CONFIGS / 'protocol_pin.json'),
            '--raw-root', str(tmp_path / 'missing')])
    output = capsys.readouterr().out
    assert output.count('sbatch --parsable') == 1
    assert '--array=0-1%2' in output
    assert set(tmp_path.rglob('*')) == before


def test_every_raw_source_is_preflighted_before_creating_campaign_or_submitting(tmp_path):
    task = tmp_path / 'single_circuit_search'
    first = tmp_path / 'raw/A'
    first.mkdir(parents=True)
    (first / 'sampling_history.sqlite3').touch()
    (first / 'A.sp').touch()
    with patch.object(launch, 'TASK_ROOT', task), \
         patch.object(launch.shutil, 'which', return_value='/usr/bin/sbatch'), \
         patch.object(launch, 'submit_pin') as submit:
        with pytest.raises((ValueError, FileNotFoundError), match='Missing raw source: .*raw/B/'):
            launch.main(['--circuits', 'A', 'B', '--models', 'mlp_pin',
                '--config-dir', str(CONFIGS), '--protocol', str(CONFIGS / 'protocol_pin.json'),
                '--raw-root', str(tmp_path / 'raw')])
    submit.assert_not_called()
    assert not task.exists()


def test_login_node_preview_uses_only_standard_library():
    # -S removes site-packages, so torch/numpy/openpyxl cannot accidentally be
    # required just to print the submission plan on a login node.
    command = [sys.executable, '-S', str(CONFIGS.parent / 'launch_pin.py'),
               '--dry-run', '--circuits', 'A', '--models', 'mlp_pin']
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'sbatch --parsable' in result.stdout


def test_shell_entrypoints_defaults_and_syntax():
    import re
    def array(text, name):
        body = re.search(r'^' + name + r'=\((.*?)\)', text, re.M | re.S).group(1)
        return ' '.join(line.split('#', 1)[0] for line in body.splitlines()).split()
    task = CONFIGS.parent
    source = (REPO / 'final_exam/multi_circuit/train_multi_pin.sh').read_text()
    text = (task / 'train_single_pin.sh').read_text()
    assert array(text, 'CIRCUITS') == array(source, 'CIRCUITS')
    assert array(text, 'MODELS') == array(source, 'MODELS')
    assert list(map(int, array(text, 'SEEDS'))) == FORMAL_SEEDS
    assert re.search(r'^SEARCH_SEED=11\b', text, re.M)
    assert '${SLURM_MEM:-80G}' in text
    for name in ('train_single_pin.sh', 'run_single_pin.sh', 'summarize_pin.sh'):
        path = task / name
        subprocess.run(['bash', '-n', str(path)], check=True)
        assert '/share/home/202411094934' not in path.read_text()
        assert '/public/home/202411094934' not in path.read_text()


def saved_campaign(tmp_path):
    task = tmp_path / 'single_circuit_search'
    raw = tmp_path / 'raw'
    for circuit in ('A', 'B'):
        directory = raw / circuit
        directory.mkdir(parents=True)
        (directory / 'sampling_history.sqlite3').touch()
        (directory / f'{circuit}.sp').touch()

    def snapshot(destination):
        relative = 'final_exam/single_circuit_search/run_single_pin.sh'
        path = destination / relative
        path.parent.mkdir(parents=True)
        data = b'#!/bin/bash\ntrue\n'
        path.write_bytes(data)
        path.chmod(0o555)
        return {relative: hashlib.sha256(data).hexdigest()}, 'a' * 40

    with patch.object(launch, 'TASK_ROOT', task), patch.object(launch, 'snapshot_pin', snapshot), \
         patch.object(launch, 'submit_pin') as submit:
        launch.main(['--local', '--mode', 'search', '--circuits', 'A', 'B', '--models', 'mlp_pin',
            '--config-dir', str(CONFIGS), '--protocol', str(CONFIGS / 'protocol_pin.json'),
            '--raw-root', str(raw)])
    submit.assert_called_once()
    return submit.call_args.args[0]


def test_created_campaign_has_disjoint_cohorts_and_shared_immutable_source(tmp_path):
    campaign = saved_campaign(tmp_path)
    parent = launch.verify_campaign_pin(campaign)
    assert parent['circuits'] == ['A', 'B'] and parent['models'] == ['mlp_pin']
    assert parent['protocol']['seeds'] == FORMAL_SEEDS
    name = next(iter(parent['source_files']))
    shared = campaign / 'source_pin' / name
    for circuit in parent['circuits']:
        child = campaign / parent['children'][circuit]
        record = json.loads((child / 'campaign_pin.json').read_text())
        assert record['single_search'] is True
        assert record['protocol']['dataset']['train_circuits'] == [circuit]
        assert (child / 'source_pin' / name).stat().st_ino == shared.stat().st_ino
        assert not shared.stat().st_mode & 0o222
        assert json.loads((child / 'status_pin.json').read_text())['status'] == 'not_started'


def test_resume_uses_saved_settings_and_never_reimports_current_configs(tmp_path):
    campaign = saved_campaign(tmp_path)
    before = {p: p.read_bytes() for p in campaign.rglob('*') if p.is_file()}
    with patch.object(launch, 'submit_pin') as submit, \
         patch.object(launch, 'build_plan_pin', side_effect=AssertionError('resume rebuilt grid')), \
         patch.object(launch, 'snapshot_pin', side_effect=AssertionError('resume resnapshotted checkout')):
        launch.main(['--campaign', str(campaign), '--dry-run', '--mode', 'train',
            '--circuits', 'DIFFERENT', '--models', 'unknown_model', '--seeds', '999',
            '--config-dir', '/missing', '--protocol', '/missing'])
    execution = submit.call_args.args[1]
    assert execution['circuits'] == ['A', 'B']
    assert execution['models'] == ['mlp_pin']
    assert execution['protocol']['seeds'] == FORMAL_SEEDS
    assert execution['mode'] == 'train'
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize('target', ['parent_settings', 'parent_plan', 'child_settings', 'child_plan', 'source'])
def test_saved_campaign_tampering_is_rejected_before_resubmission(tmp_path, target):
    campaign = saved_campaign(tmp_path)
    if target == 'source':
        path = campaign / 'source_pin/final_exam/single_circuit_search/run_single_pin.sh'
        path.chmod(0o755)
        path.write_text('#!/bin/bash\necho changed\n')
    else:
        paths = dict(parent_settings='campaign_pin.json', parent_plan='plan_pin.json',
                     child_settings='circuits_pin/A/campaign_pin.json', child_plan='circuits_pin/A/plan_pin.json')
        path = campaign / paths[target]
        value = json.loads(path.read_text())
        value['unexpected_mutation'] = True
        path.write_text(json.dumps(value))
    with patch.object(launch, 'submit_pin') as submit, pytest.raises(ValueError, match='changed'):
        launch.main(['--campaign', str(campaign), '--dry-run'])
    submit.assert_not_called()
