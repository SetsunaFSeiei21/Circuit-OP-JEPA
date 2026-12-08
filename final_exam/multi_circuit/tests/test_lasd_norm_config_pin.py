"""Normalization-only LASD variants can plan both campaign types on login nodes."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from final_exam.lasd_moe_registry_pin import lasd_moe_spec_pin
from final_exam.multi_circuit.config_pin import (
    allowed_grid_pin, expand_staged_grid_pin, init_model_pin, model_config_pin,
)


ROOT = Path(__file__).resolve().parents[3]
PREFIX = 'lasd_graph_layer_headwise_detach_pin_v_'


@pytest.mark.parametrize('task', ['single_circuit_search', 'multi_circuit'])
@pytest.mark.parametrize('version,op_count', [(12, 1), (13, 4)])
def test_no_hc_grid_separates_op_from_downstream(task, version, op_count):
    directory = ROOT / 'final_exam' / task / 'configs_pin'
    model = PREFIX + str(version)
    protocol = json.loads((directory / 'protocol_pin.json').read_text())
    config = model_config_pin(model, directory, protocol)
    original = copy.deepcopy(config)
    space = json.loads((directory / 'search_spaces' / f'{model}.json').read_text())
    plan = expand_staged_grid_pin(model, config, space)
    assert config == original
    assert not plan['skipped'] and not plan['op_search']['skipped']
    assert len(plan['trials']) == 12 and len(plan['op_search']['trials']) == op_count
    assert 'hyper_connection_streams' not in config['lasd_moe_pin']
    assert 'hyper_connection_streams' not in config['op_predictor'].get('lasd', {})
    for trial in plan['trials']:
        cfg = trial['config']
        assert cfg['op_predictor'] == plan['config']['op_predictor']
        spec = lasd_moe_spec_pin(model, cfg['lasd_moe_pin'], cfg['model'])
        assert 'hyper_connection' not in spec
        assert spec['decoder_input_norm']['normalized_shape'] == [cfg['model']['dim']]
    for trial in plan['op_search']['trials']:
        assert trial['config']['model'] == config['model']
    active = allowed_grid_pin(model)
    assert 'lasd_moe_pin.aggregation_distance' in active
    assert 'op_predictor.training.lr' in active
    assert ('op_predictor.lasd.aggregation_distance' in active) == (version == 13)
    for field in ('lasd_moe_pin.hyper_connection_streams', 'op_predictor.lasd.hyper_connection_streams'):
        assert field not in active
        bad = {'grid': {field: [2, 4]}}
        with pytest.raises(ValueError, match='Inactive|unapproved'):
            expand_staged_grid_pin(model, config, bad)


@pytest.mark.parametrize('version', [12, 13])
def test_init_model_creates_complete_no_hc_template(tmp_path, version):
    model = PREFIX + str(version)
    path, space = init_model_pin(model, tmp_path)
    config = json.loads(path.read_text())
    assert config['final_exam_pin']['models'] == [model]
    assert config['lasd_moe_pin']['aggregation_distance'] == 2
    assert 'hyper_connection_streams' not in config['lasd_moe_pin']
    if version == 13:
        assert config['op_predictor']['lasd']['aggregation_distance'] == 2
        assert 'hyper_connection_streams' not in config['op_predictor']['lasd']
    else:
        assert 'lasd' not in config['op_predictor']
    plan = expand_staged_grid_pin(model, config, json.loads(space.read_text()))
    assert len(plan['trials']) == 2


@pytest.mark.parametrize('task', ['single_circuit_search', 'multi_circuit'])
def test_new_models_dry_run_without_training_runtime_or_scheduler(task, tmp_path):
    circuits = ['Opamp1', 'Opamp2'] if task == 'multi_circuit' else ['Opamp1']
    command = [sys.executable, '-S', str(ROOT / 'final_exam' / task / 'launch_pin.py'),
               '--dry-run', '--circuits', *circuits, '--models', PREFIX + '12', PREFIX + '13',
               '--raw-root', str(tmp_path / 'missing_raw')]
    before = sorted(tmp_path.rglob('*'))
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert PREFIX + '12' in result.stdout and PREFIX + '13' in result.stdout
    assert 'sbatch --parsable' in result.stdout
    assert sorted(tmp_path.rglob('*')) == before
