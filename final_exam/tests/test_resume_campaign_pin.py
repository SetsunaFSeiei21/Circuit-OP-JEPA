"""Resume saved campaigns without rebuilding plans or importing training code."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from final_exam.common import resume_campaign_pin as resume
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin


REPO = Path(__file__).resolve().parents[2]
HELPER = REPO / 'final_exam/common/resume_campaign_pin.py'
RESOURCES = ['--time', '2-00:00:00', '--mem', '96G']
MODELS = ['mlp_pin', 'gtn_pin', 'zerosim_supervised_pin']
CIRCUITS = ['A', 'B', 'C']


def saved_campaign(tmp_path, kind):
    """A historical snapshot deliberately has no new resume helper in it."""
    campaign = tmp_path / f'{kind}_campaign_pin'
    source = campaign / 'source_pin'
    relative = ('final_exam/single_circuit_search/run_single_pin.sh' if kind == 'single'
                else 'final_exam/multi_circuit/run_multi_pin.sh')
    runner = source / relative
    runner.parent.mkdir(parents=True)
    runner.write_text('#!/bin/bash\n# Historical immutable runner.\nexit 0\n')
    runner.chmod(0o555)
    source_files = {relative: hashlib.sha256(runner.read_bytes()).hexdigest()}
    protocol = dict(dataset=dict(train_circuits=CIRCUITS, ood_circuits=[]),
                    search_seed=11, seeds=[17, 29], selection='circuit_macro_val_r2')
    model_plan = {model: dict(config={'dataset': protocol['dataset']},
        trials=[dict(id='trial_0_pin', parameters={}, config={'dataset': protocol['dataset']})])
        for model in MODELS}
    record = dict(protocol=protocol, models=MODELS, device='cuda', smoke=False,
        fixed_config=False, source_files=source_files, source_digest=digest_pin(source_files),
        code_commit='f' * 40, conda_home='/historic/conda', conda_env='saved_env',
        raw_root='/missing/raw', canonical_data=None,
        hpc_dir=str(tmp_path / 'hpc_logs_pin'), log_dir=str(tmp_path / 'logs_pin'))
    if kind == 'single':
        plans = {}
        record.update(format='single_circuit_search_pin_v1', mode='all', circuits=CIRCUITS,
            children={name: f'circuits_pin/{name}' for name in CIRCUITS}, child_record_digests={})
        for circuit in CIRCUITS:
            plan = copy.deepcopy(model_plan)
            for item in plan.values():
                item['config']['dataset']['train_circuits'] = [circuit]
                item['trials'][0]['config']['dataset']['train_circuits'] = [circuit]
            child = campaign / record['children'][circuit]
            child_record = copy.deepcopy(record)
            for key in ('format', 'mode', 'circuits', 'children', 'child_record_digests'):
                child_record.pop(key)
            child_record.update(single_search=True, parent_campaign=str(campaign),
                                plan_digest=digest_pin(plan))
            child_record['protocol']['dataset']['train_circuits'] = [circuit]
            atomic_pin(child / 'campaign_pin.json', child_record)
            atomic_pin(child / 'plan_pin.json', plan)
            child_runner = child / 'source_pin' / relative
            child_runner.parent.mkdir(parents=True)
            os.link(runner, child_runner)
            record['child_record_digests'][circuit] = digest_pin(child_record)
            plans[circuit] = plan
        record['plan_digest'] = digest_pin(plans)
        record['campaign_digest'] = digest_pin(record)
    else:
        plans = model_plan
        record['plan_digest'] = digest_pin(plans)
    atomic_pin(campaign / 'campaign_pin.json', record)
    atomic_pin(campaign / 'plan_pin.json', plans)
    # An interrupted run's existing artifacts must survive submission unchanged.
    atomic_pin(campaign / 'selected_pin/mlp_pin.json', {'trial_id': 'trial_0_pin'})
    checkpoint = campaign / 'training_pin/seed_17_pin/checkpoint_pin.pt'
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'existing checkpoint bytes')
    return campaign, record, runner


def arguments(kind, campaign, *extra):
    return ['--kind', kind, '--campaign', str(campaign), *RESOURCES, *extra]


def file_bytes(campaign):
    return {path: path.read_bytes() for path in campaign.rglob('*') if path.is_file()}


def scheduler(monkeypatch, *, queue='', fail_submission=None, queue_code=0):
    calls = []
    submitted = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == 'squeue':
            return subprocess.CompletedProcess(command, queue_code, queue,
                                               'queue query failed' if queue_code else '')
        assert command[0] == 'sbatch', command
        submitted.append(command)
        if len(submitted) == fail_submission:
            return subprocess.CompletedProcess(command, 1, '', 'allocation rejected')
        return subprocess.CompletedProcess(command, 0, f'{100 + len(submitted)};cluster\n', '')
    monkeypatch.setattr(subprocess, 'run', run)
    return calls, submitted


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_historical_snapshot_preview_preserves_saved_artifacts_and_needs_no_scheduler(tmp_path, monkeypatch, capsys, kind):
    campaign, record, runner = saved_campaign(tmp_path, kind)
    before = file_bytes(campaign)
    def unexpected(*args, **kwargs):
        raise AssertionError('dry-run contacted a scheduler or started a process')
    monkeypatch.setattr(subprocess, 'run', unexpected)
    resume.main(arguments(kind, campaign, '--dry-run', '--indices', '0', '2'))
    output = capsys.readouterr().out
    assert str(runner) in output
    assert '--time=2-00:00:00' in output and '--mem=96G' in output
    assert '--array=0,2%' in output
    assert record['conda_env'] in output
    assert not (campaign / 'source_pin/final_exam/common/resume_campaign_pin.py').exists()
    assert file_bytes(campaign) == before
    assert not Path(record['hpc_dir']).exists()


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_login_node_resume_preview_is_standard_library_only(tmp_path, kind):
    campaign, _, _ = saved_campaign(tmp_path, kind)
    result = subprocess.run([sys.executable, '-S', str(HELPER),
        *arguments(kind, campaign, '--dry-run')], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'sbatch --parsable' in result.stdout


@pytest.mark.parametrize('missing', ['--mem', '--time'])
def test_resource_override_cannot_silently_reuse_old_limits(tmp_path, monkeypatch, missing, capsys):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    monkeypatch.delenv('SLURM_TIME', raising=False)
    monkeypatch.delenv('SLURM_MEM', raising=False)
    args = arguments('single', campaign, '--dry-run')
    offset = args.index(missing)
    del args[offset:offset + 2]
    with pytest.raises(SystemExit) as error:
        resume.main(args)
    assert error.value.code == 2
    assert missing in capsys.readouterr().err


def test_resource_environment_is_supported_and_explicit_cli_wins(tmp_path, monkeypatch, capsys):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    monkeypatch.setenv('SLURM_TIME', '06:00:00')
    monkeypatch.setenv('SLURM_MEM', '128G')
    resume.main(['--kind', 'single', '--campaign', str(campaign), '--dry-run'])
    output = capsys.readouterr().out
    assert '--time=06:00:00' in output and '--mem=128G' in output
    resume.main(arguments('single', campaign, '--dry-run'))
    output = capsys.readouterr().out
    assert '--time=2-00:00:00' in output and '--mem=96G' in output


@pytest.mark.parametrize('kind', ['single', 'multi'])
@pytest.mark.parametrize('indices', [('-1',), ('3',), ('1', '1')])
def test_invalid_original_indices_fail_before_any_submission(tmp_path, monkeypatch, kind, indices):
    campaign, _, _ = saved_campaign(tmp_path, kind)
    calls, _ = scheduler(monkeypatch)
    with pytest.raises(SystemExit) as error:
        resume.main(arguments(kind, campaign, '--indices', *indices))
    assert error.value.code == 2
    assert not calls


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_sparse_resume_keeps_original_array_indices_and_saved_paths(tmp_path, monkeypatch, kind):
    campaign, record, runner = saved_campaign(tmp_path, kind)
    before = file_bytes(campaign)
    calls, submitted = scheduler(monkeypatch)
    resume.main(arguments(kind, campaign, '--indices', '0', '2', '--max-concurrent', '1'))
    assert calls[0][0] == 'squeue'
    assert '-h' in calls[0] or '--noheader' in calls[0]
    assert '-r' in calls[0] or '--array' in calls[0]
    assert '-u' in calls[0] or '--user' in calls[0]
    assert '%i|%Z' in calls[0] or '--format=%i|%Z' in calls[0]
    array = submitted[0] if kind == 'single' else submitted[1]
    assert '--array=0,2%1' in array
    assert str(runner) in array
    assert '--chdir=' + str(campaign / 'source_pin') in array
    saved = json.loads((Path(record['hpc_dir']) / 'submission_latest_pin.json').read_text())
    key = 'array_circuits' if kind == 'single' else 'array_models'
    names = CIRCUITS if kind == 'single' else MODELS
    assert saved[key] == {'0': names[0], '2': names[2]}
    assert all(path.read_bytes() == value for path, value in before.items())
    if kind == 'multi':
        assert len(submitted) == 3
        assert '--dependency=afterok:101' in submitted[1]
        assert '--dependency=afterany:102' in submitted[2]
        assert '--kill-on-invalid-dep=yes' in submitted[1]
        assert '--kill-on-invalid-dep=yes' in submitted[2]
    else:
        assert len(submitted) == 1


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_active_campaign_job_blocks_duplicate_submission(tmp_path, monkeypatch, kind, capsys):
    campaign, _, _ = saved_campaign(tmp_path, kind)
    _, submitted = scheduler(monkeypatch, queue=f'777_2|{campaign / "source_pin"}\n')
    with pytest.raises(SystemExit) as error:
        resume.main(arguments(kind, campaign))
    assert error.value.code == 2
    assert '777_2' in capsys.readouterr().err
    assert submitted == []


def test_other_campaign_workdir_does_not_block_resume(tmp_path, monkeypatch):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    other_source = campaign.with_name(campaign.name + '_extra') / 'source_pin'
    _, submitted = scheduler(monkeypatch, queue=f'777|{other_source}\n')
    resume.main(arguments('single', campaign))
    assert len(submitted) == 1


def test_active_single_child_snapshot_also_blocks_parent_resume(tmp_path, monkeypatch, capsys):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    _, submitted = scheduler(monkeypatch, queue=f'888_1|{campaign / "circuits_pin/B/source_pin"}\n')
    with pytest.raises(SystemExit) as error:
        resume.main(arguments('single', campaign))
    assert error.value.code == 2
    assert '888_1' in capsys.readouterr().err
    assert not submitted


@pytest.mark.parametrize('queue', ['777|(null)\n', '777|relative/workdir\n', 'not-a-job|/tmp\n'])
def test_unknown_or_malformed_queue_rows_are_not_treated_as_idle(tmp_path, monkeypatch, queue, capsys):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    _, submitted = scheduler(monkeypatch, queue=queue)
    with pytest.raises(SystemExit) as error:
        resume.main(arguments('single', campaign))
    assert error.value.code == 2
    assert 'refusing an unchecked submission' in capsys.readouterr().err
    assert not submitted


def test_unavailable_queue_state_fails_closed(tmp_path, monkeypatch, capsys):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    _, submitted = scheduler(monkeypatch, queue_code=1)
    with pytest.raises(SystemExit) as error:
        resume.main(arguments('single', campaign))
    assert error.value.code == 2
    assert 'queue query failed' in capsys.readouterr().err
    assert submitted == []


@pytest.mark.parametrize('failed_step,expected', [(2, {'prepare': '101'}),
                                                (3, {'prepare': '101', 'models': '102'})])
def test_multi_partial_submission_remains_recorded_for_recovery(tmp_path, monkeypatch, failed_step, expected, capsys):
    campaign, record, _ = saved_campaign(tmp_path, 'multi')
    _, submitted = scheduler(monkeypatch, fail_submission=failed_step)
    with pytest.raises(SystemExit) as error:
        resume.main(arguments('multi', campaign, '--indices', '2'))
    assert error.value.code == 2
    assert 'allocation rejected' in capsys.readouterr().err
    saved = json.loads((Path(record['hpc_dir']) / 'submission_latest_pin.json').read_text())
    assert saved['jobs'] == expected
    assert saved['array_models'] == {'2': MODELS[2]}
    assert len(submitted) == failed_step
    histories = [p for p in Path(record['hpc_dir']).glob('submission_*_pin.json')
                 if p.name != 'submission_latest_pin.json']
    assert len(histories) == 1
    assert json.loads(histories[0].read_text()) == saved


@pytest.mark.parametrize('kind', ['single', 'multi'])
@pytest.mark.parametrize('changed', ['source', 'plan'])
def test_changed_snapshot_or_plan_cannot_be_resumed(tmp_path, monkeypatch, kind, changed, capsys):
    campaign, _, runner = saved_campaign(tmp_path, kind)
    if changed == 'source':
        runner.chmod(0o755)
        runner.write_text('#!/bin/bash\n# Mutated after submission.\n')
    else:
        atomic_pin(campaign / 'plan_pin.json', {'changed': True})
    calls, _ = scheduler(monkeypatch)
    with pytest.raises(SystemExit) as error:
        resume.main(arguments(kind, campaign))
    assert error.value.code == 2
    assert 'changed' in capsys.readouterr().err
    assert not calls


def test_overlapping_resume_attempt_is_rejected_before_querying_scheduler(tmp_path, monkeypatch):
    campaign, _, _ = saved_campaign(tmp_path, 'single')
    calls, _ = scheduler(monkeypatch)
    with (campaign / 'resume_submission_pin.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit) as error:
            resume.main(arguments('single', campaign))
    assert error.value.code == 2
    assert not calls


def test_submission_lock_covers_queue_check_and_all_dag_stages(tmp_path, monkeypatch):
    campaign, _, _ = saved_campaign(tmp_path, 'multi')
    stages = []
    def run(command, **kwargs):
        with (campaign / 'resume_submission_pin.lock').open('a') as handle:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stages.append(command[0])
        output = '' if command[0] == 'squeue' else f'{100 + len(stages)}\n'
        return subprocess.CompletedProcess(command, 0, output, '')
    monkeypatch.setattr(subprocess, 'run', run)
    resume.main(arguments('multi', campaign))
    assert stages == ['squeue', 'sbatch', 'sbatch', 'sbatch']
    with (campaign / 'resume_submission_pin.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_saved_submission_mode_is_reused_unless_explicitly_overridden(tmp_path, kind, capsys):
    campaign, record, _ = saved_campaign(tmp_path, kind)
    previous = Path(record['hpc_dir']) / 'submission_latest_pin.json'
    atomic_pin(previous, {'mode': 'search', 'jobs': {'old': '123'}})
    before = previous.read_bytes()
    resume.main(arguments(kind, campaign, '--dry-run'))
    assert '--mode search' in capsys.readouterr().out
    resume.main(arguments(kind, campaign, '--dry-run', '--mode', 'train'))
    assert '--mode train' in capsys.readouterr().out
    assert previous.read_bytes() == before


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_resume_preserves_legacy_latest_submission_before_overwriting_it(tmp_path, monkeypatch, kind):
    campaign, record, _ = saved_campaign(tmp_path, kind)
    previous = Path(record['hpc_dir']) / 'submission_latest_pin.json'
    old = {'mode': 'search', 'jobs': {'models': '987'}, 'array_models': {'1': 'gtn_pin'}}
    atomic_pin(previous, old)
    scheduler(monkeypatch)
    resume.main(arguments(kind, campaign, '--indices', '2'))
    archives = list(Path(record['hpc_dir']).glob('submission_*_before_resume_pin.json'))
    assert len(archives) == 1
    assert json.loads(archives[0].read_text()) == old
    current = json.loads(previous.read_text())
    assert current['jobs'] != old['jobs']
    assert current['mode'] == 'search'


@pytest.mark.parametrize('kind,directory,script', [
    ('single', 'single_circuit_search', 'resume_single_pin.sh'),
    ('multi', 'multi_circuit', 'resume_multi_pin.sh'),
])
def test_shell_entrypoints_resume_existing_campaign_from_any_directory(tmp_path, kind, directory, script):
    campaign, _, runner = saved_campaign(tmp_path, kind)
    entry = REPO / 'final_exam' / directory / script
    subprocess.run(['bash', '-n', str(entry)], check=True)
    result = subprocess.run(['bash', str(entry), '--campaign', str(campaign),
        *RESOURCES, '--dry-run', '--indices', '2'], cwd=tmp_path,
        env={**os.environ, 'JEPA_SUBMIT_PYTHON': sys.executable}, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert str(runner) in result.stdout
    assert '--array=2%' in result.stdout
