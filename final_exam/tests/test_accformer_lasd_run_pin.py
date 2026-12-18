"""OP-free ACCFormer LASD launch, trial planning and standalone checkpoint replay."""
import json
from pathlib import Path
import subprocess

import pytest
import torch

from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from final_exam.multi_circuit.config_pin import (
    OP_MODELS_PIN, allowed_grid_pin, expand_staged_grid_pin, init_model_pin, read_pin,
)
from final_exam.multi_circuit.launch_pin import build_plan_pin as joint_plan
from final_exam.run_pin import load_checkpoint_pin, op_predictor_name_pin
from final_exam.single_circuit_search.launch_pin import build_plan_pin as single_plan
from final_exam.tests.test_width_decoder_run_pin import setup


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {f'{base}_v{version}': (base, version)
            for base in ('accformer_pin', 'multi_accformer_pin') for version in (2, 3, 4)}


def test_all_six_train_with_only_performance_stages_and_restore_custom_router(setup):
    _, cfg, _, config, run = setup
    assert ACCFORMER_LASD_PIN == VARIANTS
    cfg['lasd_moe_pin'] = dict(aggregation_distance=3, hidden_dim=12, dropout=.15,
                               hyper_connection_streams=3, diagnostic_samples=0)
    config.write_text(json.dumps(cfg))
    output, result = run('accformer_lasd', list(VARIANTS))
    assert sorted(s['stage_id'] for s in result['stages']) == sorted(
        f'seed_17_pin/{name}' for name in VARIANTS)
    assert all(s['optimizer_steps'] > 0 for s in result['stages'])
    assert not (output / 'seed_17_pin/shared_pin').exists()
    for name, (base, version) in VARIANTS.items():
        directory = output / 'seed_17_pin' / name
        model, saved = load_checkpoint_pin(directory / 'checkpoint_pin.pt')
        assert saved['kind'] == 'baseline'
        assert saved['mode'] == saved['factory_name'] == name
        assert not saved['requires_measured_op']
        assert saved['config']['lasd_moe_pin']['hidden_dim'] == 12
        contract = saved['input_contract_pin']
        assert contract == model.encoder.architecture_contract
        assert contract == read_pin(directory / 'test_pin.json')['accformer_lasd_pin']
        assert (contract['mode'], contract['base_model'], contract['version']) == (name, base, version)
        assert contract['aggregation_distance'] == 3
        assert (contract['hidden_dim'], contract['dropout']) == (12, .15)
        assert contract['hyper_connection_streams'] == (3 if version == 3 else None)
        assert contract['encoder_layers'] == cfg['model']['encoder_layers']
        # This changes LASD scores while preserving every parameter shape.
        saved['config']['lasd_moe_pin']['aggregation_distance'] = 1
        damaged = directory / 'inconsistent_pin.pt'
        torch.save(saved, damaged)
        with pytest.raises(ValueError, match='architecture mismatch'):
            load_checkpoint_pin(damaged)


@pytest.mark.parametrize('task,build', [('single_circuit_search', single_plan), ('multi_circuit', joint_plan)])
def test_search_spaces_and_rejection_of_op_or_inactive_dimensions(task, build, tmp_path):
    configs = ROOT / task / 'configs_pin'
    _, plans = build(list(VARIANTS), ['A', 'B'], configs, configs / 'protocol_pin.json', None, None)
    plan = plans['A'] if build is single_plan else plans
    for name, (_, version) in VARIANTS.items():
        entry = plan[name]
        cfg = entry['config']
        assert op_predictor_name_pin(name) is None and name not in OP_MODELS_PIN
        assert 'op_predictor' not in cfg and 'op_search' not in entry and not entry['skipped']
        assert cfg['final_exam_pin']['models'] == [name]
        assert len(entry['trials']) == 6
        assert {(t['config']['model']['dim'], t['config']['lasd_moe_pin']['aggregation_distance'])
                for t in entry['trials']} == {(d, k) for d in (64, 128) for k in (1, 2, 3)}
        assert all(t['config']['op_transfer']['lr'] == 1e-4 and t['config']['model']['dropout'] == .1
                   for t in entry['trials'])
        keys = allowed_grid_pin(name)
        assert {'model.ffn_dim', 'model.decoder_layers', 'lasd_moe_pin.aggregation_distance',
                'lasd_moe_pin.hidden_dim', 'lasd_moe_pin.dropout'} <= keys
        assert ('lasd_moe_pin.hyper_connection_streams' in keys) == (version == 3)
        assert 'model.cross_layers' not in keys and not any(k.startswith('op_predictor.') for k in keys)
        with pytest.raises(ValueError, match='no OP pretraining'):
            expand_staged_grid_pin(name, cfg, {'op_grid': {'op_predictor.training.lr': [1e-4]}, 'grid': {}})
        path, grid = init_model_pin(name, tmp_path)
        assert 'op_predictor' not in read_pin(path)
        assert read_pin(grid) == read_pin(configs / 'search_spaces' / grid.name)


@pytest.mark.parametrize('name', VARIANTS)
def test_standalone_shell_preset_selects_only_the_requested_model(name):
    base, version = VARIANTS[name]
    prefix = '--multi-accformer' if base.startswith('multi_') else '--accformer'
    cmd = ['bash', str(ROOT / 'single_circuit_pin/train_pin.sh'), f'{prefix}-v{version}', '--dry-run']
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert f'--models {name} --seeds' in result.stdout


def test_default_lasd_settings_resume_and_reject_v2_v4_substitution(setup):
    from unittest.mock import patch

    from final_exam.summarize_pin import export_results_pin

    root, _, _, _, run = setup
    names = ['accformer_pin_v2', 'multi_accformer_pin_v3', 'accformer_pin_v4']
    output, _ = run('defaults', names)
    assert (output / 'summary_pin.xlsx').is_file()
    with patch.object(torch.optim.AdamW, 'step', side_effect=AssertionError('unexpected retraining')):
        _, replay = run('recovered', names[-1:], source=output)
    assert replay['stages'][0]['resume']['new_optimizer_steps'] == 0
    directory = output / 'seed_17_pin' / names[-1]
    model, saved = load_checkpoint_pin(directory / 'checkpoint_pin.pt')
    assert model.architecture_contract['aggregation_distance'] == 2
    # These state dicts have identical shapes, but only v4 implements the STE.
    saved['mode'] = saved['factory_name'] = names[0]
    torch.save(saved, root / 'swapped_pin.pt')
    with pytest.raises(ValueError, match='architecture mismatch'):
        load_checkpoint_pin(root / 'swapped_pin.pt')
    results = read_pin(output / 'results_pin.json')
    report = next(row['report'] for row in results if row['mode'] == names[-1])
    report['accformer_lasd_pin']['last_layer_path'] = 'residual_add'
    (output / 'results_pin.json').write_text(json.dumps(results))
    with pytest.raises(ValueError, match='ACCFormer LASD report'):
        export_results_pin(output, root / 'invalid_pin.xlsx')
