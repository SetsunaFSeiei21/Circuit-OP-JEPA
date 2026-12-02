"""Circuit workers preserve serial execution and distinguish report failures."""
import json
from types import SimpleNamespace

import pytest

from final_exam.multi_circuit import summarize_pin as child_summary
from final_exam.single_circuit_search import summarize_pin as parent_summary
from final_exam.single_circuit_search import worker_pin as worker


@pytest.fixture
def circuit(tmp_path, monkeypatch):
    campaign = tmp_path / 'campaign_pin'
    child = campaign / 'circuits_pin/B'
    child.mkdir(parents=True)
    record = dict(circuits=['A', 'B'], children={'A': 'circuits_pin/A', 'B': 'circuits_pin/B'},
                  models=['mlp_pin', 'zerosim_supervised_pin', 'device_op_cascade_pin'])
    events, reported_states = [], []
    def status():
        return json.loads((child / 'status_pin.json').read_text())
    def prepare(path):
        assert path == child
        events.append(('prepare',))
    def model(path, index, mode):
        assert path == child
        events.append(('model', index, mode))
    def export_child(path):
        assert path == child
        events.append(('child_report',))
    def export_parent(path):
        assert path == campaign
        events.append(('parent_report',))
        reported_states.append(status())
    monkeypatch.setattr(worker, 'verify_campaign_pin', lambda path: record)
    monkeypatch.setattr(worker, 'prepare_pin', prepare)
    monkeypatch.setattr(worker, 'model_worker_pin', model)
    monkeypatch.setattr(child_summary, 'export_pin', export_child)
    monkeypatch.setattr(parent_summary, 'export_pin', export_parent)
    return SimpleNamespace(campaign=campaign, child=child, record=record, events=events,
                           reported_states=reported_states, status=status, model=model,
                           export_child=export_child, export_parent=export_parent)


def test_models_execute_serially_inside_the_selected_circuit(circuit):
    worker.run_circuit_pin(circuit.campaign, 1)
    expected = [('parent_report',), ('prepare',)]
    for index in range(3):
        expected.extend([('model', index, 'all'), ('child_report',), ('parent_report',)])
    expected.extend([('child_report',), ('parent_report',)])
    assert circuit.events == expected
    assert circuit.status()['status'] == 'complete'
    assert circuit.status()['failures'] == []
    assert circuit.reported_states[-1]['status'] == 'complete'
    assert all(row['status'] == 'running' for row in circuit.reported_states[:-1])
    assert not (circuit.campaign / 'circuits_pin/A').exists()


def test_failed_model_does_not_skip_later_models_and_cli_propagates_failure(circuit, monkeypatch):
    def failing(path, index, mode):
        circuit.model(path, index, mode)
        if index == 1:
            raise ValueError('training exploded')
    monkeypatch.setattr(worker, 'model_worker_pin', failing)
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '1')
    with pytest.raises(RuntimeError, match='failed models.*zerosim_supervised_pin'):
        worker.main(['--campaign', str(circuit.campaign)])
    assert [e[1] for e in circuit.events if e[0] == 'model'] == [0, 1, 2]
    status = circuit.status()
    assert status['status'] == 'failed'
    assert status['failures'] == [dict(model='zerosim_supervised_pin', error='ValueError: training exploded')]
    assert circuit.reported_states[-1]['status'] == 'failed'
    assert status['ended_unix'] >= status['started_unix']


def test_prepare_failure_is_recorded_and_both_summaries_refresh(circuit, monkeypatch):
    def fail(path):
        raise RuntimeError('raw input failed')
    monkeypatch.setattr(worker, 'prepare_pin', fail)
    with pytest.raises(RuntimeError, match='raw input failed'):
        worker.run_circuit_pin(circuit.campaign, 1)
    assert not [e for e in circuit.events if e[0] == 'model']
    assert circuit.events[-2:] == [('child_report',), ('parent_report',)]
    assert circuit.status()['status'] == 'failed'
    assert circuit.reported_states[-1]['error'] == 'RuntimeError: raw input failed'


def test_rerun_replaces_old_failure_with_current_terminal_status(circuit, monkeypatch):
    first = True
    def once(path):
        nonlocal first
        if first:
            first = False
            raise RuntimeError('interrupted prepare')
    monkeypatch.setattr(worker, 'prepare_pin', once)
    with pytest.raises(RuntimeError, match='interrupted prepare'):
        worker.run_circuit_pin(circuit.campaign, 1, 'search')
    assert circuit.status()['status'] == 'failed'
    worker.run_circuit_pin(circuit.campaign, 1, 'all')
    status = circuit.status()
    assert status['status'] == 'complete' and status['mode'] == 'all'
    assert status['failures'] == [] and 'error' not in status


def test_in_loop_report_failure_is_not_labelled_training_failure(circuit, monkeypatch):
    calls = 0
    def fail_once(path):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError('report disk unavailable')
        circuit.export_child(path)
    monkeypatch.setattr(child_summary, 'export_pin', fail_once)
    with pytest.raises(OSError, match='report disk unavailable'):
        worker.run_circuit_pin(circuit.campaign, 1)
    assert circuit.status()['status'] == 'failed_export'
    assert circuit.status()['failures'] == []
    assert circuit.reported_states[-1]['status'] == 'failed_export'


def test_final_child_export_failure_still_refreshes_parent_with_failed_status(circuit, monkeypatch):
    circuit.record['models'] = ['mlp_pin']
    calls = 0
    def fail_final(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('final child report failed')
        circuit.export_child(path)
    monkeypatch.setattr(child_summary, 'export_pin', fail_final)
    with pytest.raises(OSError, match='final child report failed'):
        worker.run_circuit_pin(circuit.campaign, 1)
    assert circuit.status()['status'] == 'failed_export'
    assert circuit.status()['export_errors'][0]['scope'] == 'circuit'
    assert circuit.reported_states[-1]['status'] == 'failed_export'


def test_final_report_failure_does_not_mask_a_training_failure(circuit, monkeypatch):
    circuit.record['models'] = ['mlp_pin']
    def fail_training(*args):
        raise ValueError('primary training error')
    monkeypatch.setattr(worker, 'model_worker_pin', fail_training)
    calls = 0
    def fail_final(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('secondary export error')
        circuit.export_child(path)
    monkeypatch.setattr(child_summary, 'export_pin', fail_final)
    with pytest.raises(RuntimeError, match='failed models.*mlp_pin'):
        worker.run_circuit_pin(circuit.campaign, 1)
    assert circuit.status()['status'] == 'failed'
    assert circuit.status()['failures'][0]['error'] == 'ValueError: primary training error'
    assert circuit.status()['export_errors'][0]['error'] == 'OSError: secondary export error'
    assert circuit.reported_states[-1]['status'] == 'failed'


def test_final_parent_failure_retries_with_failed_export_status(circuit, monkeypatch):
    circuit.record['models'] = ['mlp_pin']
    calls = 0
    def fail_final(path):
        nonlocal calls
        calls += 1
        circuit.export_parent(path)
        if calls == 3:
            raise OSError('parent publication failed')
    monkeypatch.setattr(parent_summary, 'export_pin', fail_final)
    with pytest.raises(OSError, match='parent publication failed'):
        worker.run_circuit_pin(circuit.campaign, 1)
    assert calls == 4
    assert circuit.status()['status'] == 'failed_export'
    assert circuit.reported_states[-1]['status'] == 'failed_export'


@pytest.mark.parametrize('index', [-1, 2, True])
def test_invalid_array_index_cannot_create_status(circuit, index):
    with pytest.raises(ValueError, match='index'):
        worker.run_circuit_pin(circuit.campaign, index)
    assert not (circuit.child / 'status_pin.json').exists()
    assert not circuit.events
