"""Normalized baseline variants preserve their counterpart's search contract."""
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from final_exam import run_pin
from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from final_exam.multi_circuit import launch_pin
from final_exam.multi_circuit.config_pin import (
    BASELINES_PIN, OP_MODELS_PIN, allowed_grid_pin, expand_staged_grid_pin,
    init_model_pin, model_config_pin, read_pin,
)


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / 'final_exam/multi_circuit'
CONFIGS = TASK / 'configs_pin'
PAIRS = [('multi_accformer_pin', 'accformer_pin'),
         ('multi_deepgen_supervised_pin', 'deepgen_supervised_pin')]
ORIGINAL_BASELINES = ('mlp_pin', 'xgboost_pin', 'gat_pin', 'deepgen_supervised_pin',
    'deepgen_op_pretrained_pin', 'gtn_pin', 'zerosim_supervised_pin', 'accformer_pin')


def without_model_id(value):
    result = copy.deepcopy(value)
    result['final_exam_pin']['models'] = []
    return result


@pytest.mark.parametrize('variant,base', PAIRS)
def test_shipped_model_and_grid_only_change_the_requested_model_identity(variant, base):
    original = read_pin(CONFIGS / 'models' / f'{base}.json')
    new = read_pin(CONFIGS / 'models' / f'{variant}.json')
    assert new['final_exam_pin']['models'] == [variant]
    assert without_model_id(new) == without_model_id(original)
    assert (CONFIGS / 'search_spaces' / f'{variant}.json').read_bytes() == (
        CONFIGS / 'search_spaces' / f'{base}.json').read_bytes()


@pytest.mark.parametrize('variant,base', PAIRS)
def test_search_keys_and_trial_budget_match_the_counterpart_without_op_training(variant, base):
    protocol = read_pin(CONFIGS / 'protocol_pin.json')
    plans = {}
    for model in (variant, base):
        config = model_config_pin(model, CONFIGS, protocol)
        before = copy.deepcopy(config)
        plans[model] = expand_staged_grid_pin(model, config,
            read_pin(CONFIGS / 'search_spaces' / f'{model}.json'))
        assert config == before
        assert model not in OP_MODELS_PIN
        assert not plans[model].get('op_search')
        assert not plans[model]['skipped']
        assert 'op_predictor' not in config
    assert allowed_grid_pin(variant) == allowed_grid_pin(base)
    assert len(plans[variant]['trials']) == len(plans[base]['trials']) == 4
    for left, right in zip(plans[variant]['trials'], plans[base]['trials']):
        assert left['parameters'] == right['parameters']
        assert without_model_id(left['config']) == without_model_id(right['config'])
        assert left['config']['final_exam_pin']['models'] == [variant]
    assert 'model.decoder_layers' in allowed_grid_pin(variant)
    assert not any(key.startswith('op_predictor.') for key in allowed_grid_pin(variant))


@pytest.mark.parametrize('variant,field', [
    ('multi_deepgen_supervised_pin', 'model.heads'),
    ('multi_deepgen_supervised_pin', 'model.ffn_dim'),
    ('multi_deepgen_supervised_pin', 'model.cross_layers'),
    ('multi_accformer_pin', 'model.ffn_dim'),
    ('multi_accformer_pin', 'model.cross_layers'),
    ('multi_accformer_pin', 'model.decoder_ffn_dim'),
    ('multi_accformer_pin', 'op_predictor.training.lr'),
])
def test_inactive_dimensions_are_rejected_instead_of_spending_duplicate_trials(variant, field):
    config = model_config_pin(variant, CONFIGS, read_pin(CONFIGS / 'protocol_pin.json'))
    assert field not in allowed_grid_pin(variant)
    with pytest.raises(ValueError, match='Inactive|unapproved|no OP pretraining stage'):
        expand_staged_grid_pin(variant, config, {'grid': {field: [1, 2]}})


@pytest.mark.parametrize('variant,base', PAIRS)
def test_init_model_keeps_original_template_and_no_op_stage(tmp_path, variant, base):
    new_path, new_grid = init_model_pin(variant, tmp_path / 'new')
    old_path, old_grid = init_model_pin(base, tmp_path / 'old')
    new, old = read_pin(new_path), read_pin(old_path)
    assert new['final_exam_pin']['models'] == [variant]
    assert without_model_id(new) == without_model_id(old)
    assert read_pin(new_grid) == read_pin(old_grid)
    assert not expand_staged_grid_pin(variant, new, read_pin(new_grid)).get('op_search')


def test_original_registry_order_and_default_model_list_remain_unchanged():
    old = (ORIGINAL_BASELINES + ('predicted_op_pin', 'student_predicted_op_pin',
        'student_predicted_op_distill_pin', 'op_oracle_pin', 'design_op_oracle_pin')
        + run_pin.ALL_GATE_MODELS_PIN + run_pin.WIDTH_MODELS_PIN + run_pin.LASD_MOE_MODELS_PIN)
    variants = tuple(pair[0] for pair in PAIRS) + tuple(ACCFORMER_LASD_PIN)
    assert tuple(name for name in run_pin.MODEL_NAMES_PIN if name not in variants) == old
    assert run_pin.MODEL_NAMES_PIN[:8] == ORIGINAL_BASELINES
    assert tuple(name for name in BASELINES_PIN if name not in variants) == ORIGINAL_BASELINES
    assert set(variants) <= set(BASELINES_PIN)
    assert len(set(run_pin.MODEL_NAMES_PIN)) == len(run_pin.MODEL_NAMES_PIN)
    script = (TASK / 'train_multi_pin.sh').read_text()
    body = re.search(r'^MODELS=\((.*?)\)', script, re.M | re.S).group(1)
    defaults = ' '.join(line.split('#', 1)[0] for line in body.splitlines()).split()
    assert defaults == [*ORIGINAL_BASELINES, 'device_op_cascade_pin']


def test_list_models_includes_canonical_variants_without_site_packages(tmp_path):
    result = subprocess.run([sys.executable, '-S', str(ROOT / 'final_exam/run_pin.py'),
        '--list-models'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    names = result.stdout.splitlines()
    assert names == list(run_pin.MODEL_NAMES_PIN)
    for model, _ in PAIRS:
        assert model in names


@pytest.mark.parametrize('use_aliases', [False, True])
def test_login_node_preview_uses_canonical_names_and_original_search_budget(tmp_path, use_aliases):
    requested = [name.removesuffix('_pin') if use_aliases else name for name, _ in PAIRS]
    command = [sys.executable, '-S', str(TASK / 'launch_pin.py'), '--dry-run',
        '--circuits', 'Opamp1', 'Opamp2', '--models', *requested,
        '--raw-root', str(tmp_path / 'missing_raw')]
    before = sorted(tmp_path.rglob('*'))
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    plan, _ = json.JSONDecoder().raw_decode(result.stdout)
    assert plan['grid_trials'] == {model: 4 for model, _ in PAIRS}
    assert plan['op_grid_trials'] == {model: 0 for model, _ in PAIRS}
    assert plan['total_search_runs'] == 8
    assert 'sbatch --parsable' in result.stdout
    assert '--array=0-1%2' in result.stdout
    assert sorted(tmp_path.rglob('*')) == before


@pytest.mark.parametrize('variant,base', PAIRS)
def test_alias_initialization_writes_only_canonical_config_names(tmp_path, variant, base):
    launch_pin.main(['--init-model', variant.removesuffix('_pin'), '--config-dir', str(tmp_path)])
    config = tmp_path / 'models' / f'{variant}.json'
    grid = tmp_path / 'search_spaces' / f'{variant}.json'
    assert config.is_file() and grid.is_file()
    assert read_pin(config)['final_exam_pin']['models'] == [variant]
    assert not (tmp_path / 'models' / f'{variant.removesuffix("_pin")}.json').exists()


@pytest.mark.parametrize('variant,base', PAIRS)
def test_alias_and_canonical_name_cannot_duplicate_one_model(tmp_path, variant, base):
    result = subprocess.run([sys.executable, '-S', str(TASK / 'launch_pin.py'),
        '--dry-run', '--circuits', 'Opamp1', 'Opamp2', '--models',
        variant.removesuffix('_pin'), variant], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'distinct' in result.stderr.lower()
