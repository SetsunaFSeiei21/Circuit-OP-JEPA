"""A repair controller reuses old experiment inputs in a separate campaign."""
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from final_exam.common import repair_campaign_pin as repair
from final_exam.common import resume_campaign_pin as resume
from final_exam.multi_circuit.config_pin import atomic_pin, digest_pin, read_pin
from final_exam.tests.test_resume_campaign_pin import (
    CIRCUITS, MODELS, RESOURCES, file_bytes, saved_campaign, scheduler,
)


REPO = Path(__file__).resolve().parents[2]
HELPER = REPO / 'final_exam/common/repair_campaign_pin.py'


@pytest.fixture(autouse=True)
def isolated_task_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(repair, 'TASK_ROOTS', {
        'single': tmp_path / 'single_task', 'multi': tmp_path / 'multi_task'})


def arguments(kind, campaign, *extra):
    return ['--kind', kind, '--campaign', str(campaign), *RESOURCES, *extra]


def write_ready(campaign, record):
    directory = campaign / 'data_pin'
    artifacts = {'manifest_pin.json': {'dataset_fingerprint': 'historical-data',
                    'train': ['t0'], 'val': ['v0'], 'test': ['e0']},
                 'preprocessing_pin.json': {'normalization': 'historical train statistics'},
                 'pin_schema_pin.json': {'version': 1}}
    for name, value in artifacts.items():
        atomic_pin(directory / name, value)
    atomic_pin(directory / 'data_pin.json', {'samples': [], 'historical_canonical_data': True})
    identity = {'protocol': record['protocol'], 'source': record['source_digest']}
    if record.get('single_search'):
        identity['single_search'] = True
    atomic_pin(directory / 'ready_pin.json', dict(identity=digest_pin(identity),
        dataset_fingerprint='historical-data', timestamp=1790000000.125,
        artifact_digests={name: digest_pin(value) for name, value in artifacts.items()},
        validation_r2_eligibility={c: {'gain': True}
                                  for c in record['protocol']['dataset']['train_circuits']}))


def original_campaign(tmp_path, kind, extra_source=None):
    campaign, record, _ = saved_campaign(tmp_path, kind)
    files = dict(record['source_files'])
    for relative, content in (extra_source or {}).items():
        path = campaign / 'source_pin' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(0o444)
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    record.update(source_files=files, source_digest=digest_pin(files),
        storage=dict(version=1, mode='lean', search_checkpoints='best',
                     formal_checkpoints='all_final', incomplete_checkpoints='epoch_resume'))
    if kind == 'single':
        for circuit in record['circuits']:
            child = campaign / record['children'][circuit]
            child_record = read_pin(child / 'campaign_pin.json')
            child_record.update(source_files=files, source_digest=digest_pin(files),
                                storage=copy.deepcopy(record['storage']))
            for relative in extra_source or {}:
                target = child / 'source_pin' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(campaign / 'source_pin' / relative, target)
            atomic_pin(child / 'campaign_pin.json', child_record)
            record['child_record_digests'][circuit] = digest_pin(child_record)
            write_ready(child, child_record)
            atomic_pin(child / 'selected_pin/mlp_pin.json', {'trial_id': 'historical_partial_winner'})
            atomic_pin(child / 'training_pin/seed_17_pin/status_pin.json', {'status': 'complete'})
        record.pop('campaign_digest', None)
        record['campaign_digest'] = digest_pin(record)
    else:
        write_ready(campaign, record)
    atomic_pin(campaign / 'campaign_pin.json', record)
    return campaign, record


def clone_campaign(tmp_path, kind):
    original, record = original_campaign(tmp_path, kind)
    target = tmp_path / f'{kind}_repair_pin'
    repaired, repaired_record = repair.create_repair_campaign_pin(original, kind, record, target=target)
    assert repaired == target
    return original, record, repaired, repaired_record


def experiment_roots(campaign, record, kind):
    return ([campaign / record['children'][c] for c in record['circuits']]
            if kind == 'single' else [campaign])


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_repair_clone_keeps_exact_inputs_but_starts_with_no_imported_task_outputs(tmp_path, kind):
    original, record = original_campaign(tmp_path, kind)
    before = file_bytes(original)
    repaired, copied = repair.create_repair_campaign_pin(original, kind, record,
                                                        target=tmp_path / 'repair_pin')
    assert file_bytes(original) == before
    for key in ('source_files', 'source_digest', 'code_commit', 'plan_digest', 'protocol', 'models'):
        assert copied[key] == record[key]
    assert (repaired / 'plan_pin.json').read_bytes() == (original / 'plan_pin.json').read_bytes()
    assert copied['storage']['mode'] == 'full'
    assert Path(copied['hpc_dir']) != Path(record['hpc_dir'])
    assert Path(copied['log_dir']) != Path(record['log_dir'])
    for name in record['source_files']:
        assert (repaired / 'source_pin' / name).read_bytes() == (original / 'source_pin' / name).read_bytes()
    assert not (repaired / 'source_pin/final_exam/common/repair_campaign_pin.py').exists()
    assert copied['repair_pin']['original_campaign'] == str(original)
    for old, new in zip(experiment_roots(original, record, kind), experiment_roots(repaired, copied, kind)):
        assert (new / 'data_pin/ready_pin.json').read_bytes() == (old / 'data_pin/ready_pin.json').read_bytes()
        old_data, new_data = old / 'data_pin/data_pin.json', new / 'data_pin/data_pin.json'
        assert new_data.read_bytes() == old_data.read_bytes()
        assert new_data.stat().st_ino == old_data.stat().st_ino
        for name in ('manifest_pin.json', 'preprocessing_pin.json', 'pin_schema_pin.json'):
            assert (new / 'data_pin' / name).read_bytes() == (old / 'data_pin' / name).read_bytes()
        for name in ('selected_pin', 'training_pin', 'search_pin', 'op_search_pin'):
            assert not (new / name).exists()
    assert repair.verify_repair_campaign_pin(repaired, kind) == copied


def test_single_repair_rewrites_child_ownership_and_recomputes_digests(tmp_path):
    original, record, repaired, copied = clone_campaign(tmp_path, 'single')
    for circuit in CIRCUITS:
        child = repaired / copied['children'][circuit]
        child_record = read_pin(child / 'campaign_pin.json')
        assert child_record['parent_campaign'] == str(repaired)
        assert child_record['repair_pin']['original_campaign'] == str(original / record['children'][circuit])
        assert child_record['storage']['mode'] == 'full'
        assert digest_pin(child_record) == copied['child_record_digests'][circuit]
        assert Path(child_record['log_dir']).is_relative_to(Path(copied['log_dir']))
        assert child_record['hpc_dir'] == copied['hpc_dir']
        assert child_record['source_digest'] == record['source_digest']
    identity = {key: value for key, value in copied.items() if key != 'campaign_digest'}
    assert digest_pin(identity) == copied['campaign_digest']


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_repair_controller_has_a_separate_verified_snapshot(tmp_path, kind):
    _, _, repaired, record = clone_campaign(tmp_path, kind)
    controller = record['repair_pin']
    directory = Path(controller['controller_root'])
    assert directory == repaired / 'repair_code_pin'
    assert controller['controller_files']
    for relative, expected in controller['controller_files'].items():
        path = directory / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    assert digest_pin(controller['controller_files']) == controller['controller_digest']
    first = directory / next(iter(controller['controller_files']))
    first.chmod(0o644)
    first.write_text('# changed controller\n')
    with pytest.raises((ValueError, RuntimeError), match='controller|changed|digest'):
        repair.verify_repair_campaign_pin(repaired, kind)


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_dry_run_requires_no_clone_or_scheduler(tmp_path, monkeypatch, capsys, kind):
    original, _ = original_campaign(tmp_path, kind)
    before = file_bytes(tmp_path)
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: pytest.fail('preview started a process'))
    monkeypatch.setattr(repair, 'create_repair_campaign_pin', lambda *a, **k: pytest.fail('preview cloned campaign'))
    repair.main(arguments(kind, original, '--dry-run', '--indices', '0', '2'))
    output = capsys.readouterr().out
    assert '--mem=96G' in output and '--time=2-00:00:00' in output
    assert '--array=0,2%' in output
    assert 'repair_code_pin' in output
    assert file_bytes(tmp_path) == before


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_historical_campaign_preview_runs_without_site_packages(tmp_path, kind):
    original, _ = original_campaign(tmp_path, kind)
    result = subprocess.run([sys.executable, '-S', str(HELPER),
        *arguments(kind, original, '--dry-run')], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'sbatch --parsable' in result.stdout


@pytest.mark.parametrize('missing', ['--time', '--mem'])
def test_repair_resources_must_be_given_explicitly_or_by_environment(tmp_path, monkeypatch, missing, capsys):
    original, _ = original_campaign(tmp_path, 'single')
    monkeypatch.delenv('SLURM_TIME', raising=False)
    monkeypatch.delenv('SLURM_MEM', raising=False)
    args = arguments('single', original, '--dry-run')
    index = args.index(missing)
    del args[index:index + 2]
    with pytest.raises(SystemExit) as error:
        repair.main(args)
    assert error.value.code == 2
    assert missing in capsys.readouterr().err


@pytest.mark.parametrize('indices', [('-1',), ('3',), ('1', '1')])
def test_bad_repair_indices_cannot_create_campaign_or_submit(tmp_path, monkeypatch, indices):
    original, _ = original_campaign(tmp_path, 'single')
    before = file_bytes(tmp_path)
    calls, _ = scheduler(monkeypatch)
    with pytest.raises(SystemExit) as error:
        repair.main(arguments('single', original, '--indices', *indices))
    assert error.value.code == 2
    assert not calls
    assert file_bytes(tmp_path) == before


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_existing_repair_is_resubmitted_without_cloning_again(tmp_path, monkeypatch, kind):
    _, _, repaired, record = clone_campaign(tmp_path, kind)
    calls, submitted = scheduler(monkeypatch)
    monkeypatch.setattr(repair, 'create_repair_campaign_pin', lambda *a, **k: pytest.fail('resumed repair cloned again'))
    repair.main(arguments(kind, repaired, '--indices', '2', '--max-rounds', '4', '--retry-delay', '1'))
    assert calls[0][0] == 'squeue'
    model = submitted[0] if kind == 'single' else submitted[1]
    assert '--array=2%2' in model
    assert any(str(repaired / 'repair_code_pin') in part for part in model)
    assert '--max-rounds' in model and model[model.index('--max-rounds') + 1] == '4'
    assert '--retry-delay' in model and float(model[model.index('--retry-delay') + 1]) == 1.
    saved = read_pin(Path(record['hpc_dir']) / 'submission_latest_pin.json')
    key = 'array_circuits' if kind == 'single' else 'array_models'
    assert saved[key] == {'2': (CIRCUITS if kind == 'single' else MODELS)[2]}
    if kind == 'multi':
        assert '--dependency=afterok:101' in submitted[1]
        assert '--dependency=afterany:102' in submitted[2]


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_original_campaign_creates_and_submits_one_isolated_repair(tmp_path, monkeypatch, kind):
    original, _ = original_campaign(tmp_path, kind)
    before = file_bytes(original)
    calls, submitted = scheduler(monkeypatch)
    repair.main(arguments(kind, original, '--indices', '2'))
    candidates = list((repair.TASK_ROOTS[kind] / 'results_pin').iterdir())
    assert len(candidates) == 1
    repaired = candidates[0]
    record = repair.verify_repair_campaign_pin(repaired, kind)
    assert file_bytes(original) == before
    assert len([command for command in calls if command[0] == 'squeue']) == 2
    array = submitted[0] if kind == 'single' else submitted[1]
    assert '--chdir=' + str(repaired / 'source_pin') in array
    assert '--array=2%2' in array
    saved = read_pin(Path(record['hpc_dir']) / 'submission_latest_pin.json')
    assert saved['original_campaign'] == str(original)
    assert saved['campaign'] == str(repaired)
    assert saved['max_rounds'] == 0
    assert saved['retry_delay'] == 30


@pytest.mark.parametrize('active', ['original', 'repair'])
def test_active_original_or_repair_jobs_block_submission(tmp_path, monkeypatch, active):
    original, _, repaired, _ = clone_campaign(tmp_path, 'single')
    workdir = (original if active == 'original' else repaired) / 'source_pin'
    _, submitted = scheduler(monkeypatch, queue=f'777_1|{workdir}\n')
    with pytest.raises(SystemExit) as error:
        repair.main(arguments('single', repaired))
    assert error.value.code == 2
    assert not submitted


@pytest.mark.parametrize('failed_step,jobs', [(2, {'prepare': '101'}),
                                            (3, {'prepare': '101', 'models': '102'})])
def test_partial_repair_submission_is_recoverable(tmp_path, monkeypatch, failed_step, jobs):
    _, _, repaired, record = clone_campaign(tmp_path, 'multi')
    scheduler(monkeypatch, fail_submission=failed_step)
    with pytest.raises(SystemExit) as error:
        repair.main(arguments('multi', repaired, '--indices', '0', '2'))
    assert error.value.code == 2
    saved = read_pin(Path(record['hpc_dir']) / 'submission_latest_pin.json')
    assert saved['jobs'] == jobs
    assert saved['array_models'] == {'0': MODELS[0], '2': MODELS[2]}


@pytest.mark.parametrize('kind', ['single', 'multi'])
def test_ordinary_resume_entry_rejects_repair_campaigns(tmp_path, monkeypatch, kind, capsys):
    _, _, repaired, _ = clone_campaign(tmp_path, kind)
    calls, _ = scheduler(monkeypatch)
    with pytest.raises(SystemExit) as error:
        resume.main(arguments(kind, repaired, '--dry-run'))
    assert error.value.code == 2
    assert 'repair' in capsys.readouterr().err.lower()
    assert not calls


@pytest.mark.parametrize('kind,directory,script', [
    ('single', 'single_circuit_search', 'repair_single_pin.sh'),
    ('multi', 'multi_circuit', 'repair_multi_pin.sh'),
])
def test_repair_shell_wrappers_work_outside_the_checkout(tmp_path, kind, directory, script):
    original, _ = original_campaign(tmp_path, kind)
    path = REPO / 'final_exam' / directory / script
    subprocess.run(['bash', '-n', str(path)], check=True)
    result = subprocess.run(['bash', str(path), '--campaign', str(original),
        *RESOURCES, '--indices', '2', '--dry-run'], cwd=tmp_path,
        env={**os.environ, 'JEPA_SUBMIT_PYTHON': sys.executable}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--array=2%' in result.stdout


def test_frozen_controller_uses_historical_backend_and_package_imports(tmp_path):
    backend = '''import json
import os
from pathlib import Path
import sys

def verify_snapshot_pin(campaign):
    return json.loads((Path(campaign) / 'campaign_pin.json').read_text())

def prepare_pin(campaign):
    import device_jepa
    value = dict(backend=__file__, package=device_jepa.__file__,
                 marker=device_jepa.HISTORICAL_MARKER, cwd=os.getcwd(), path0=sys.path[0])
    (Path(campaign) / 'backend_probe_pin.json').write_text(json.dumps(value))
'''
    source = {'final_exam/__init__.py': '', 'final_exam/multi_circuit/__init__.py': '',
              'final_exam/multi_circuit/worker_pin.py': backend,
              'device_jepa/__init__.py': 'HISTORICAL_MARKER = "saved-model-implementation"\n',
              'scripts/run/slurm_run.sh': '#!/bin/bash\nset -e\ncd "$CIRCUIT_JEPA_ROOT"\nexec "$@"\n'}
    original, old_record = original_campaign(tmp_path, 'multi', extra_source=source)
    before = file_bytes(original)
    repaired, record = repair.create_repair_campaign_pin(original, 'multi', old_record,
                                                        target=tmp_path / 'probe_repair_pin')
    code = Path(record['repair_pin']['controller_root'])
    command = ['bash', str(code / 'repair_run_pin.sh'), str(repaired / 'source_pin'), '', '',
        record['code_commit'], str(code / 'repair_worker_pin.py'), '--campaign', str(repaired),
        '--kind', 'multi', '--action', 'prepare']
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
        env={**os.environ, 'JEPA_PYTHON': sys.executable, 'PYTHONPATH': str(REPO)})
    assert result.returncode == 0, result.stderr
    probe = read_pin(repaired / 'backend_probe_pin.json')
    assert Path(probe['backend']) == repaired / 'source_pin/final_exam/multi_circuit/worker_pin.py'
    assert Path(probe['package']) == repaired / 'source_pin/device_jepa/__init__.py'
    assert probe['marker'] == 'saved-model-implementation'
    assert probe['cwd'] == probe['path0'] == str(repaired / 'source_pin')
    assert file_bytes(original) == before


@pytest.fixture
def circuit_worker(tmp_path, monkeypatch):
    from final_exam.common import repair_worker_pin as worker
    campaign = tmp_path / 'repair_pin'
    child = campaign / 'circuits_pin/A'
    child.mkdir(parents=True)
    record = dict(circuits=['A'], children={'A': 'circuits_pin/A'}, models=list(MODELS))
    events, reports = [], []
    status = lambda: read_pin(child / 'status_pin.json')
    def prepare(path):
        assert path == child
        events.append(('prepare',))
    def model(path, index, backend, **kwargs):
        assert path == child
        events.append(('model', index, kwargs))
    def report_child(path):
        assert path == child
        events.append(('child_report',))
    def report_parent(path):
        assert path == campaign
        events.append(('parent_report',))
        reports.append(status())
    backend = SimpleNamespace(prepare_pin=prepare, atomic_pin=atomic_pin,
                              lock_pin=lambda _: nullcontext())
    engine = SimpleNamespace(repair_model_pin=model)
    child_report = SimpleNamespace(export_pin=report_child)
    parent_report = SimpleNamespace(export_pin=report_parent)
    original_import = worker.importlib.import_module
    def import_module(name, *args, **kwargs):
        if name == 'final_exam.multi_circuit.summarize_pin':
            return child_report
        if name == 'final_exam.single_circuit_search.summarize_pin':
            return parent_report
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(worker.importlib, 'import_module', import_module)
    return SimpleNamespace(worker=worker, campaign=campaign, child=child, record=record,
        backend=backend, engine=engine, events=events, reports=reports, status=status,
        model=model, child_report=child_report, report_child=report_child)


def test_circuit_controller_reports_failed_model_and_continues_other_models(circuit_worker, monkeypatch):
    case = circuit_worker
    def model(path, index, backend, **kwargs):
        case.model(path, index, backend, **kwargs)
        if index == 1:
            raise RuntimeError('model repair rounds exhausted')
    monkeypatch.setattr(case.engine, 'repair_model_pin', model)
    with pytest.raises(RuntimeError, match='incomplete model repairs'):
        case.worker.run_circuit_pin(case.campaign, 0, case.record, case.backend, case.engine,
                                    max_rounds=4, retry_delay=2)
    models = [event for event in case.events if event[0] == 'model']
    assert [event[1] for event in models] == [0, 1, 2]
    assert all(event[2] == {'max_rounds': 4, 'retry_delay': 2} for event in models)
    state = case.status()
    assert state['status'] == 'failed'
    assert state['failures'][0]['model'] == MODELS[1]
    assert 'rounds exhausted' in state['failures'][0]['error']
    assert case.reports[-1]['status'] == 'failed'
    assert state['ended_unix'] >= state['started_unix']


@pytest.mark.parametrize('training_failed', [False, True])
def test_final_child_report_failure_still_refreshes_parent_without_masking_training(circuit_worker, monkeypatch, training_failed):
    case = circuit_worker
    case.record['models'] = [MODELS[0]]
    calls = 0
    def child_report(path):
        nonlocal calls
        calls += 1
        case.report_child(path)
        if calls == 2:
            raise OSError('final child export failed')
    monkeypatch.setattr(case.child_report, 'export_pin', child_report)
    if training_failed:
        def model(*args, **kwargs):
            raise ValueError('primary training error')
        monkeypatch.setattr(case.engine, 'repair_model_pin', model)
    error_type = RuntimeError if training_failed else OSError
    message = 'incomplete model repairs' if training_failed else 'final child export failed'
    with pytest.raises(error_type, match=message):
        case.worker.run_circuit_pin(case.campaign, 0, case.record, case.backend, case.engine)
    state = case.status()
    assert state['status'] == ('failed' if training_failed else 'failed_export')
    assert case.reports[-1]['status'] == state['status']
    assert state['export_errors'][0]['scope'] == 'circuit'
    if training_failed:
        assert state['failures'][0]['error'] == 'ValueError: primary training error'
