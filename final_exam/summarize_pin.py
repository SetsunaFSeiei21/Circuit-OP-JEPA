#!/usr/bin/env python3
"""Export pin-level final-exam results to auditable MAE, RMSE and R2 workbooks.

Only the Python standard library is required. Complete exports validate the
planned model/seed/split matrix and effective configurations before writing.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device_jepa.excel import Cell, METRICS, SCORES, Sheet, _column, _format_number, _write_workbook
from experiments.op_transfer.summarize import summary_rows as _aggregate_rows
from final_exam.staged_gate_registry_pin import FUSION_STAGED_GATE_MODELS_PIN, staged_gate_spec_pin
from final_exam.width_registry_pin import ALL_WIDTH_MODELS_PIN as WIDTH_MODELS_PIN, validate_width_contract_pin
from final_exam.low_rank_registry_pin import LOW_RANK_MODELS_PIN, low_rank_spec_pin
from final_exam.shared_decoder_registry_pin import SHARED_DECODER_MODELS_PIN, shared_decoder_spec_pin
from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN, accformer_lasd_spec_pin
from final_exam.lasd_registry_pin import ALL_LASD_MODELS_PIN as LASD_MODELS_PIN, lasd_spec_pin
from final_exam.lasd_moe_registry_pin import LASD_MOE_MODELS_PIN, validate_lasd_moe_contract_pin
from final_exam.gate_version_registry_pin import (
    V1_JOINT_GATE_MODELS_PIN, V1_STAGED_GATE_MODELS_PIN,
    V2_GATE_MODELS_PIN, V2_JOINT_GATE_MODELS_PIN, V2_STAGED_GATE_MODELS_PIN,
    V3_GATE_MODELS_PIN, V3_JOINT_GATE_MODELS_PIN, V3_STAGED_GATE_MODELS_PIN,
    V4_GATE_MODELS_PIN, V4_JOINT_GATE_MODELS_PIN, V4_STAGED_GATE_MODELS_PIN,
    V5_GATE_MODELS_PIN, V5_JOINT_GATE_MODELS_PIN, V5_STAGED_GATE_MODELS_PIN,
    V6_GATE_MODELS_PIN, V6_JOINT_GATE_MODELS_PIN, V6_STAGED_GATE_MODELS_PIN,
    V7_GATE_MODELS_PIN, V7_JOINT_GATE_MODELS_PIN, V7_STAGED_GATE_MODELS_PIN,
    VERSIONED_GATE_MODELS_PIN, gate_version_pin,
)


ORACLES = frozenset(('op_oracle_pin', 'design_op_oracle_pin',
                     'device_op_gate_oracle_pin', 'device_op_gate_only_oracle_pin'))

# Keep this small reporting contract independent of Torch and the training
# factories so completed runs can be summarized on a machine without a GPU.
GATE_INPUTS_PIN = {
    'device_op_cascade_pin': ('A', True, 'none'),
    'device_op_gate_pin': ('A', True, 'predicted OP'),
    'device_op_gate_oracle_pin': ('A', True, 'measured OP; missing fields use predicted OP'),
    'device_op_gate_shuffle_pin': ('A', True, 'shuffled training predicted OP'),
    'device_op_gate_only_base_pin': ('B', False, 'none'),
    'device_op_gate_only_pin': ('B', False, 'predicted OP'),
    'device_op_gate_only_oracle_pin': ('B', False, 'measured OP; missing fields use predicted OP'),
    'device_op_gate_only_shuffle_pin': ('B', False, 'shuffled training predicted OP'),
}
SHUFFLE_CONTROLS_PIN = frozenset(mode for mode in GATE_INPUTS_PIN if '_shuffle_' in mode)
STAGED_GATE_INPUTS_PIN = {
    'device_op_distill_gate_pin': ('distilled student', 'gate only'),
    'device_op_distill_gate_decoder_pin': ('distilled student', 'gate and decoder'),
    'device_op_supervised_gate_pin': ('supervised ungated model', 'gate only'),
}
FUSION_STAGED_GATE_INPUTS_PIN = {
    mode: ('distilled student' if staged_gate_spec_pin(mode)['base_training'] == 'distilled'
           else 'supervised ungated model',
           'gate and decoder' if staged_gate_spec_pin(mode)['final_phase'] == 'gate_decoder'
           else 'gate only')
    for mode in FUSION_STAGED_GATE_MODELS_PIN
}
V1_STAGED_GATE_INPUTS_PIN = {
    mode: ('distilled student' if staged_gate_spec_pin(mode)['base_training'] == 'distilled'
           else 'supervised ungated model',
           'gate and decoder' if staged_gate_spec_pin(mode)['final_phase'] == 'gate_decoder'
           else 'gate only')
    for mode in V1_STAGED_GATE_MODELS_PIN
}
V2_STAGED_GATE_INPUTS_PIN = {
    mode: ('distilled student' if staged_gate_spec_pin(mode)['base_training'] == 'distilled'
           else 'supervised ungated model',
           'gate and decoder' if staged_gate_spec_pin(mode)['final_phase'] == 'gate_decoder'
           else 'gate only')
    for mode in V2_STAGED_GATE_MODELS_PIN
}
V3_STAGED_GATE_INPUTS_PIN = {
    mode: ('distilled student' if staged_gate_spec_pin(mode)['base_training'] == 'distilled'
           else 'supervised ungated model',
           'gate and decoder' if staged_gate_spec_pin(mode)['final_phase'] == 'gate_decoder'
           else 'gate only')
    for mode in V3_STAGED_GATE_MODELS_PIN
}
SIGNED_STAGED_GATE_INPUTS_PIN = {
    mode: ('distilled student' if staged_gate_spec_pin(mode)['base_training'] == 'distilled'
           else 'supervised ungated model',
           'gate and decoder' if staged_gate_spec_pin(mode)['final_phase'] == 'gate_decoder'
           else 'gate only')
    for mode in (*V4_STAGED_GATE_MODELS_PIN, *V5_STAGED_GATE_MODELS_PIN,
                 *V6_STAGED_GATE_MODELS_PIN, *V7_STAGED_GATE_MODELS_PIN)
}
ALL_STAGED_GATE_INPUTS_PIN = {**STAGED_GATE_INPUTS_PIN, **FUSION_STAGED_GATE_INPUTS_PIN,
                             **V1_STAGED_GATE_INPUTS_PIN, **V2_STAGED_GATE_INPUTS_PIN,
                             **V3_STAGED_GATE_INPUTS_PIN, **SIGNED_STAGED_GATE_INPUTS_PIN}
ALL_NONSTAGED_GATE_INPUTS_PIN = {**GATE_INPUTS_PIN,
    **{mode: ('A', True, 'predicted OP')
       for mode in (*V1_JOINT_GATE_MODELS_PIN, *V2_JOINT_GATE_MODELS_PIN, *V3_JOINT_GATE_MODELS_PIN,
                    *V4_JOINT_GATE_MODELS_PIN, *V5_JOINT_GATE_MODELS_PIN,
                    *V6_JOINT_GATE_MODELS_PIN, *V7_JOINT_GATE_MODELS_PIN)}}
ALL_GATE_REPORTS_PIN = ALL_NONSTAGED_GATE_INPUTS_PIN.keys() | ALL_STAGED_GATE_INPUTS_PIN.keys()
V2_RELATIVE_NORMALIZATION_PIN = 'per_sample_per_field_all_valid_mos'
TYPED_GATE_MODELS_PIN = V6_GATE_MODELS_PIN + V7_GATE_MODELS_PIN
SIGNED_GATE_MODELS_PIN = V4_GATE_MODELS_PIN + V5_GATE_MODELS_PIN + TYPED_GATE_MODELS_PIN
MIXED_GATE_MODELS_PIN = V3_GATE_MODELS_PIN + SIGNED_GATE_MODELS_PIN
RELATIVE_GATE_MODELS_PIN = V2_GATE_MODELS_PIN + MIXED_GATE_MODELS_PIN


def _gate_scope(mode):
    if mode in ALL_STAGED_GATE_INPUTS_PIN:
        return staged_gate_spec_pin(mode)['attention_scope']
    if mode in (*V4_JOINT_GATE_MODELS_PIN, *V5_JOINT_GATE_MODELS_PIN,
                    *V6_JOINT_GATE_MODELS_PIN, *V7_JOINT_GATE_MODELS_PIN):
        return 'fusion_after_first_self_attention'
    if mode in ('device_op_gate_fusion_pin_v1', 'device_op_gate_fusion_pin_v2',
                'device_op_gate_fusion_pin_v3'):
        return 'fusion_self_attention'
    if mode in ALL_NONSTAGED_GATE_INPUTS_PIN and ALL_NONSTAGED_GATE_INPUTS_PIN[mode][2] != 'none':
        return 'all_encoder_self_attention'
    return 'none'


def _gate_version(mode):
    return gate_version_pin(mode) if _gate_scope(mode) != 'none' else 'none'


def _require_pin_mode(mode):
    if (not isinstance(mode, str) or len(mode) <= 4
            or not (mode.endswith('_pin') or mode in VERSIONED_GATE_MODELS_PIN
                    or mode in LASD_MOE_MODELS_PIN or mode in ACCFORMER_LASD_PIN)):
        raise ValueError('Pin reports require every model name to end in _pin or use a registered versioned model name')


def _validate_gate_report_contract(mode, contract):
    if mode in MIXED_GATE_MODELS_PIN and contract is None:
        raise ValueError('Mixed gate reports require the saved M-MLP input contract')
    if mode not in VERSIONED_GATE_MODELS_PIN or contract is None:
        return
    if not isinstance(contract, dict):
        raise ValueError('Gate input contract must be an object')
    for key, expected in (('gate_version', gate_version_pin(mode)), ('attention_scope', _gate_scope(mode))):
        if contract.get(key, None if mode in SIGNED_GATE_MODELS_PIN else expected) != expected:
            raise ValueError(f'Gate report {key} differs from the model name')
    if mode in ALL_STAGED_GATE_INPUTS_PIN:
        spec = staged_gate_spec_pin(mode)
        final = 'gate_and_decoder' if spec['final_phase'] == 'gate_decoder' else 'gate_only'
        for key, expected in (('base_training', spec['base_training']), ('final_trainable', final)):
            if contract.get(key, None if mode in SIGNED_GATE_MODELS_PIN else expected) != expected:
                raise ValueError(f'Gate report {key} differs from the model name')
    if mode not in RELATIVE_GATE_MODELS_PIN:
        return
    if contract.get('gate_relative_normalization',
                    None if mode in SIGNED_GATE_MODELS_PIN else V2_RELATIVE_NORMALIZATION_PIN) != V2_RELATIVE_NORMALIZATION_PIN:
        raise ValueError('Gate report relative normalization differs from the sample-relative contract')
    for key in ('gate_input_dim', 'gate_hidden_dim'):
        value = contract.get(key)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'Gate report {key} must be a positive integer')
    dimension = contract.get('gate_input_dim')
    extra = 10 if mode in TYPED_GATE_MODELS_PIN else 8
    if dimension is not None and (dimension < extra + 2 or (dimension - extra) % 2):
        raise ValueError(f'Gate report sample-relative input dimension must be 2F + {extra}')
    epsilon = contract.get('norm_eps')
    if mode in SIGNED_GATE_MODELS_PIN and epsilon is None:
        raise ValueError('Signed gate reports require the saved norm_eps')
    if epsilon is not None and (type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0):
        raise ValueError('Gate report norm_eps must be finite and positive')
    if mode in MIXED_GATE_MODELS_PIN:
        _validate_v3_architecture(contract, version=gate_version_pin(mode))


def _validate_v3_architecture(contract, *, version='v3'):
    """Check saved M-MLP identity without importing Torch or a model factory."""
    architecture = contract.get('gate_architecture')
    if not isinstance(architecture, dict):
        raise ValueError('M-MLP gate reports require a gate_architecture object')
    expected = dict(kind='mixed_mlp', activation='gelu',
                    block_order='mo_linear_dropout_gelu', routing='input_softmax_dense',
                    output='per_head_logits', shared_across_layers=version not in ('v5', 'v7'))
    if any(architecture.get(key) != value for key, value in expected.items()):
        raise ValueError('Gate architecture differs from the versioned dense M-MLP contract')
    dims = architecture.get('layer_dims')
    if (not isinstance(dims, list) or len(dims) != 4
            or any(type(value) is not int or value < 1 for value in dims)
            or dims[:3] != [contract.get('gate_input_dim'), contract.get('gate_hidden_dim'),
                           contract.get('gate_hidden_dim')]):
        raise ValueError('Gate layer dimensions disagree with the three-layer M-MLP')
    if contract.get('gate_network') != 'mixed_mlp':
        raise ValueError('M-MLP gate_network must be mixed_mlp')
    experts, dropout = contract.get('gate_n_experts'), contract.get('gate_mlp_dropout')
    if type(experts) is not int or experts < 1 or architecture.get('n_experts') != experts:
        raise ValueError('M-MLP gate expert count must be a consistent positive integer')
    if (type(dropout) not in (int, float) or not math.isfinite(dropout)
            or not 0 <= dropout < 1 or architecture.get('dropout') != dropout):
        raise ValueError('M-MLP gate dropout must be consistent and in [0, 1)')
    expected_parameters = sum(experts * (left * right + right + left + 1)
                              for left, right in zip(dims, dims[1:]))
    if version in ('v4', 'v5', 'v6', 'v7'):
        expected_parameters *= _validate_signed_architecture(architecture, version)
    if version in ('v6', 'v7'):
        encoding = architecture.get('device_type_encoding')
        expected_encoding = dict(kind='one_hot', categories=['nmos', 'pmos'], width=2,
                                 placement='after_terminal_roles', normalization='none')
        if (encoding != expected_encoding or type(encoding.get('width')) is not int):
            raise ValueError('V6/V7 gates require appended, unnormalized NMOS/PMOS one-hot input')
    parameters = contract.get('gate_network_parameters')
    if type(parameters) is not int or parameters != expected_parameters:
        raise ValueError('Gate parameter count disagrees with dense experts, routers and sharing')
    if not isinstance(architecture.get('source_repository'), str) or not architecture['source_repository']:
        raise ValueError('M-MLP gate architecture must retain its source repository')
    commit = architecture.get('source_commit')
    if not isinstance(commit, str) or len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('M-MLP gate architecture must retain its source commit')


def _validate_signed_architecture(architecture, version):
    """Signed gates bypass PE1 and retain their version-specific layer sharing."""
    layers = architecture.get('gated_pe_layers')
    if type(architecture.get('shared_across_layers')) is not bool:
        raise ValueError('Signed gate sharing must be a boolean')
    if (not isinstance(layers, list) or not layers
            or any(type(layer) is not int for layer in layers)
            or layers != list(range(2, len(layers) + 2))):
        raise ValueError('Signed gates require consecutive PE layers starting at PE2')
    count = 1 if version in ('v4', 'v6') else len(layers)
    if (type(architecture.get('independent_gate_count')) is not int
            or architecture['independent_gate_count'] != count):
        raise ValueError('Signed gate network count disagrees with layer sharing')
    if architecture.get('bias_transform') != 'strength*tanh(logits)':
        raise ValueError('Signed gates require the bounded strength*tanh(logits) transform')
    strength = architecture.get('bias_strength')
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
        raise ValueError('Signed gate strength must be finite and nonnegative')
    if architecture.get('initialization') != 'xavier_hidden_small_random_output_zero_bias':
        raise ValueError('Signed gates require near-neutral output initialization')
    if (version in ('v5', 'v7') and architecture.get('layer_initialization')
            != 'identical_copies_independent_storage'):
        raise ValueError('Independent signed gates require identical initial copies with independent layer parameters')
    return count


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (ValueError, OSError) as exc:
        raise ValueError(f'Cannot read JSON {path}: {exc}') from exc


def _resolve_source(source):
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        candidates = (path / 'results_pin.json', path / 'training_pin' / 'results_pin.json')
        path = next((item for item in candidates if item.is_file()), path / 'results_pin.json')
    if path.name != 'results_pin.json' or not path.is_file():
        raise ValueError(f'No results_pin.json found at {path}')
    return path


def _circuit_identity(record, config):
    report = record['report']
    circuit = record.get('circuit', report.get('circuit'))
    if circuit is not None:
        if not isinstance(circuit, str) or not circuit.strip():
            raise ValueError('Circuit identity must be a nonempty string')
        return circuit
    role = 'ood_circuits' if report.get('split') == 'ood' else 'train_circuits'
    circuits = config.get('dataset', {}).get(role, [])
    if isinstance(circuits, list) and len(circuits) == 1 and isinstance(circuits[0], str):
        return circuits[0]
    return 'ALL_SELECTED_CIRCUITS'


def summary_rows_pin(results, config=None):
    """Aggregate matching seeds, retaining circuit and split identities."""
    if not isinstance(results, list) or not results:
        raise ValueError('Expected a nonempty results_pin.json list')
    groups = defaultdict(list)
    for record in results:
        if not isinstance(record, dict) or not isinstance(record.get('report'), dict):
            raise ValueError('Each result must contain a report object')
        _require_pin_mode(record.get('mode'))
        _validate_gate_report_contract(record['mode'], record['report'].get('op_gate_pin'))
        validate_width_contract_pin(record['mode'], record['report'].get('width_decoder_pin'))
        if record['mode'] in LASD_MOE_MODELS_PIN:
            validate_lasd_moe_contract_pin(record['mode'], record['report'].get('lasd_moe_pin'))
        elif record['report'].get('lasd_moe_pin') is not None:
            raise ValueError('A non-LASD-MoE model cannot claim LASD-MoE score fusion')
        groups[_circuit_identity(record, config or {})].append(record)
    rows = []
    for circuit, members in sorted(groups.items()):
        # Reuse the existing finite-value, count, seed and OP-input validation.
        for row in _aggregate_rows(members, oracle_modes=ORACLES):
            row['uses_design_parameters'] = row['mode'] != 'op_oracle_pin'
            row.update(circuit=circuit, backend='final_exam_pin',
                       scope='pooled' if circuit == 'ALL_SELECTED_CIRCUITS' else 'circuit')
            row['seed_ids'] = sorted(record['seed'] for record in members
                                     if record['mode'] == row['mode']
                                     and record['report']['split'] == row['split'])
            rows.append(row)
    return rows


def _validate_plan(results, run, *, allow_incomplete, finalizing, recover_export=False):
    if not isinstance(run, dict):
        raise ValueError('run_pin.json must contain an object')
    models, seeds = run.get('models'), run.get('seeds')
    splits = run.get('evaluation_splits')
    if (not isinstance(models, list) or not models
            or any(not isinstance(mode, str) or not mode for mode in models)
            or len(set(models)) != len(models)):
        raise ValueError('run_pin.json must declare distinct selected models')
    for mode in models:
        _require_pin_mode(mode)
    if run.get('granularity', 'pin') != 'pin':
        raise ValueError('Pin reports cannot mix device-level run metadata')
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('run_pin.json must declare distinct nonnegative integer seeds')
    if (not isinstance(splits, list) or not splits or len(set(splits)) != len(splits)
            or any(split not in ('test', 'ood') for split in splits)):
        raise ValueError('run_pin.json must declare test/OOD evaluation_splits')
    expected = {(mode, seed, split) for mode in models for seed in seeds for split in splits}
    actual = {(record['mode'], record['seed'], record['report']['split']) for record in results}
    schemas = {}
    for record in results:
        report = record['report']
        key = (record.get('circuit', report.get('circuit', run.get('circuit'))), report['split'])
        schema = frozenset(report['metrics'])
        if key in schemas and schemas[key] != schema:
            raise ValueError('Metric schema differs across compared models')
        schemas[key] = schema
    unexpected = actual - expected
    if unexpected:
        raise ValueError(f'Results outside the declared experiment: {sorted(unexpected)}')
    missing = expected - actual
    accepted_statuses = {'complete'}
    if finalizing:
        accepted_statuses.add('ready_to_export')
    if recover_export:
        if run.get('status') != 'failed_export':
            raise ValueError('--recover-export requires status=failed_export; '
                             'it cannot recover failed or unfinished training')
        accepted_statuses.add('failed_export')
    complete = not missing and run.get('status') in accepted_statuses
    if not complete and not allow_incomplete:
        raise ValueError(f'Incomplete experiment: status={run.get("status")!r}, '
                         f'missing model/seed/split results={sorted(missing)}')
    # Keep measured-OP references visibly separate at the right of each table.
    ordered_models = [mode for mode in models if mode not in ORACLES]
    ordered_models.extend(mode for mode in models if mode in ORACLES)
    return ordered_models, complete, sorted(missing)


def _validate_stages(payload, results):
    stages = payload.get('unique_stages') if isinstance(payload, dict) else None
    if not isinstance(stages, list):
        raise ValueError('stages_pin.json must contain unique_stages')
    identities = set()
    for stage in stages:
        if not isinstance(stage, dict) or not isinstance(stage.get('stage_id'), str) or not stage['stage_id']:
            raise ValueError('Each training cost needs a stage_id')
        if stage['stage_id'] in identities:
            raise ValueError(f'Duplicate stage cost: {stage["stage_id"]}')
        identities.add(stage['stage_id'])
        for field in ('seconds', 'optimizer_steps'):
            value = stage.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Stage {stage["stage_id"]}: invalid {field}')
            if field != 'seconds' and int(value) != value:
                raise ValueError(f'Stage {stage["stage_id"]}: {field} must be integral')
        budget_unit = stage.get('budget_unit', 'epochs')
        if budget_unit == 'epochs':
            for field in ('epochs', 'planned_epochs'):
                value = stage.get(field)
                if type(value) is not int or value < 0:
                    raise ValueError(f'Stage {stage["stage_id"]}: invalid {field}')
            if stage['epochs'] > stage['planned_epochs']:
                raise ValueError('Actual stage epochs exceed the configured budget')
        elif budget_unit == 'boosting_rounds_per_metric':
            if any(stage.get(field, 0) is not None for field in ('epochs', 'planned_epochs')):
                raise ValueError('Boosting-round stages must leave epoch fields null')
            planned = stage.get('planned_boosting_rounds')
            rounds = stage.get('boosting_rounds')
            if type(planned) is not int or planned < 1:
                raise ValueError('planned_boosting_rounds must be a positive integer')
            if not isinstance(rounds, dict) or not rounds:
                raise ValueError('boosting_rounds must contain actual rounds per trained metric')
            for metric, count in rounds.items():
                if (not isinstance(metric, str) or not metric or type(count) is not int
                        or not 1 <= count <= planned):
                    raise ValueError('Invalid actual boosting rounds or rounds exceed the configured budget')
        else:
            raise ValueError(f'Unsupported stage budget unit: {budget_unit}')
    for record in results:
        dependencies = record.get('stage_ids')
        if (not isinstance(dependencies, list) or not dependencies
                or any(not isinstance(item, str) for item in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise ValueError('Each result needs distinct nonempty stage_ids')
        absent = set(dependencies) - identities
        if absent:
            raise ValueError(f'Missing costs for dependent stages: {sorted(absent)}')
    return stages


def _flatten(value, prefix=''):
    if isinstance(value, dict) and value:
        for key in sorted(value):
            yield from _flatten(value[key], f'{prefix}.{key}' if prefix else key)
    else:
        yield prefix, value


def _configuration_sheet(directory, config, run, results, *, allow_incomplete):
    sheet = Sheet('Configuration', [26, 15, 38, 54, 80], freeze_rows=4, freeze_columns=2)
    sheet.note('Effective experiment and per-model configurations', 1, 34)
    sheet.note('Saved values include overrides. Refer to the source paths for the full JSON.')
    sheet.note('Results describe the saved run; changing these cells does not retrain models.')
    sheet.add([Cell(value, 3) for value in ('Model / document', 'Seed', 'Source', 'Setting', 'Value')], 32)
    documents = [('experiment', None, directory / 'config_pin.json', config),
                 ('run metadata', None, directory / 'run_pin.json', run)]
    missing = []
    for mode, seed in sorted({(record['mode'], record['seed']) for record in results}):
        path = directory / f'seed_{seed}_pin' / mode / 'config_pin.json'
        if not path.is_file():
            missing.append(str(path))
            sheet.add([mode, seed, str(path), 'MISSING EFFECTIVE CONFIGURATION', None])
            continue
        value = _read_json(path)
        if not isinstance(value, dict) or not value:
            raise ValueError(f'Effective configuration must be a nonempty object: {path}')
        if mode in LOW_RANK_MODELS_PIN:
            expected = low_rank_spec_pin(mode, value.get('low_rank_decoder_pin'), value.get('model'))
            for record in results:
                if record['mode'] == mode and record['seed'] == seed:
                    actual = record['report']['width_decoder_pin']['performance']['low_rank']
                    if actual != expected:
                        raise ValueError(f'Low-rank report disagrees with saved configuration: {path}')
        if mode in SHARED_DECODER_MODELS_PIN:
            expected = shared_decoder_spec_pin(mode, value.get('shared_decoder_pin'), value.get('model'))
            for record in results:
                if record['mode'] == mode and record['seed'] == seed:
                    actual = record['report']['width_decoder_pin']['performance']['shared_down_basis']
                    if actual != expected:
                        raise ValueError(f'Shared decoder report disagrees with saved configuration: {path}')
        if mode in LASD_MODELS_PIN:
            expected = lasd_spec_pin(mode, value.get('lasd_pin'), value.get('model'))
            for record in results:
                if record['mode'] == mode and record['seed'] == seed:
                    actual = record['report']['width_decoder_pin']['performance']['lasd']
                    if actual != expected:
                        raise ValueError(f'LASD report disagrees with saved configuration: {path}')
        if mode in LASD_MOE_MODELS_PIN:
            model_config = value.get('model')
            required = {'encoder_layers', 'cross_layers', 'heads', 'dim', 'decoder_layers'}
            if not isinstance(model_config, dict) or not required <= set(model_config):
                raise ValueError(f'LASD-MoE requires complete saved configuration: {path}')
            for record in results:
                if record['mode'] == mode and record['seed'] == seed:
                    validate_lasd_moe_contract_pin(mode, record['report'].get('lasd_moe_pin'),
                                                  model_config, value.get('lasd_moe_pin'))
        if mode in ACCFORMER_LASD_PIN:
            expected = accformer_lasd_spec_pin(mode, value['model'], value.get('lasd_moe_pin'))
            for record in results:
                if record['mode'] == mode and record['seed'] == seed:
                    if record['report'].get('accformer_lasd_pin') != expected:
                        raise ValueError(f'ACCFormer LASD report disagrees with saved configuration: {path}')
        documents.append((mode, seed, path, value))
    if missing and not allow_incomplete:
        raise ValueError(f'Missing per-model effective configurations: {missing}')
    for label, seed, path, value in documents:
        for key, setting in _flatten(value):
            sheet.add([label, seed, str(path), key, setting], 30)
    sheet.filter_range = f'A4:E{len(sheet.rows)}'
    return sheet, missing


def _width_decoder_sheet(results):
    fields = ('Model', 'Seed', 'OP readout', 'OP decoder branches', 'Performance decoder branches',
              'Feature width', 'Concatenated width', 'Decoder layers per branch',
              'MLP experts', 'Expert hidden width', 'MoE dropout', 'OP predictor frozen',
              'Measured OP at inference', 'Decoder memory gradient policy',
              'Detached decoder PE inputs', 'Attached decoder PE inputs', 'Full architecture (JSON)')
    sheet = Sheet('WidthDecoder', [38, 12, 40, 24, 28, 20, 24, 28, 18, 24, 20, 24, 24, 42, 28, 28, 90],
                  freeze_rows=4, freeze_columns=2)
    sheet.note('Multi-PE decoder comparison', 1, 34)
    sheet.note('Each PE has a decoder branch; concatenate feature vectors for the same metric/device. '
               'Shared-down variants tie corresponding input factors only; see the architecture and SharedDecoder sheet.', height=42)
    sheet.note('OP predictor is fitted first, then frozen. Detached PE inputs refer only to decoder branches; '
               'the encoder chain and all decoders still train. Equal epochs do not imply equal compute cost.', height=42)
    sheet.add([Cell(value, 3) for value in fields], 40)
    for record in results:
        if record['mode'] not in WIDTH_MODELS_PIN:
            continue
        contract = record['report']['width_decoder_pin']
        performance, predictor = contract['performance'], contract['op_predictor']
        mixture = performance['mixture']
        gradients = performance.get('memory_gradients', {})
        sheet.add([record['mode'], record['seed'], predictor['readout'], predictor.get('branch_count', 0),
                   performance['branch_count'], performance['feature_dim'], performance['concatenated_dim'],
                   performance['decoder_layers'], mixture['n_experts'], mixture['hidden_dim'],
                   mixture['dropout'], 'yes', 'no', gradients.get('policy', 'all_decoder_memories_attached'),
                   json.dumps(gradients.get('detached_decoder_inputs', [])),
                   json.dumps(gradients.get('attached_decoder_inputs', list(range(1, performance['branch_count'] + 1)))),
                   json.dumps(contract, sort_keys=True)], 38)
    sheet.filter_range = f'A4:Q{len(sheet.rows)}'
    return sheet


def _decoder_benchmark_pin(record, stage):
    benchmark = record['report'].get('low_rank_benchmark_pin') or {}
    if benchmark:
        if (benchmark.get('protocol') != 'resident_first_test_batch_full_cascade_v1'
                or benchmark.get('includes_op_predictor') is not True
                or benchmark.get('uses_cached_op') is not False
                or benchmark.get('input_transfer_included') is not False):
            raise ValueError('Unexpected low-rank benchmark protocol or inference scope')
        for key in ('model_parameters', 'batch_size', 'measured_iterations', 'warmup_iterations'):
            if type(benchmark.get(key)) is not int or benchmark[key] < 1:
                raise ValueError(f'Invalid low-rank benchmark {key}')
        for key in ('mean_latency_ms', 'samples_per_second', 'latency_std_ms'):
            value = benchmark.get(key)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or (key != 'latency_std_ms' and value == 0)):
                raise ValueError(f'Invalid low-rank benchmark {key}')
        for key in ('peak_allocated_bytes', 'baseline_allocated_bytes',
                    'incremental_peak_allocated_bytes'):
            value = benchmark.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'Invalid low-rank benchmark {key}')
        if benchmark['model_parameters'] != stage.get('parameters'):
            raise ValueError('Low-rank benchmark parameters disagree with saved training stage')
    return benchmark


def _lasd_sheet(results, stages):
    fields = ('Model', 'Seed', 'Score branch enabled', 'Dynamics', 'Heads', 'PE layers',
              'Score dimensions per token', 'Adapter input width', 'Adapter hidden width',
              'Added adapter parameters', 'Total model parameters', 'Trainable parameters',
              'Readout epochs', 'Readout seconds', 'Full-cascade latency ms', 'Samples/s',
              'CUDA incremental peak MiB', 'Mask order', 'Score contract JSON',
              'Readout gradient policy', 'Previous score in delta')
    sheet = Sheet('LASD', [42, 12, 24, 18, 12, 14, 26, 24, 24, 28, 28, 26, 20, 24, 28, 24, 28, 36, 90, 48, 30],
                  freeze_rows=4, freeze_columns=2)
    sheet.note('Layer-wise attention score decoder memory ablation', 1, 34)
    sheet.note('Per-head R/T and optional same-head-index differences; independent node MLP per PE. '
               'No graph pooling, head averaging, score feedback into encoder, or query chaining.', height=42)
    sheet.note('Pre-dropout scores retain GRAPH/ports; self and padding excluded. First delta is boundary zero. '
               'Additional MLP capacity and score computation are included in counts/time; latency is a resident-batch diagnostic.', height=52)
    sheet.add([Cell(value, 3) for value in fields], 44)
    stage_by_id = {s['stage_id']: s for s in stages}
    for record in results:
        mode = record['mode']
        if mode not in ('width_decoder_pin', 'width_decoder_detach_pin', *LASD_MODELS_PIN):
            continue
        performance = record['report']['width_decoder_pin']['performance']
        spec = performance.get('lasd', {})
        stage = next((stage_by_id[i] for i in record['stage_ids'] if i.endswith('/'+mode)), {})
        bench = _decoder_benchmark_pin(record, stage)
        peak = bench.get('incremental_peak_allocated_bytes')
        sheet.add([mode, record['seed'], spec.get('enabled', False), spec.get('dynamics', False),
                   spec.get('heads'), spec.get('pe_layers'), spec.get('score_dim', 0),
                   spec.get('adapter_input_dim'), spec.get('adapter_hidden_dim'), spec.get('adapter_parameters', 0),
                   stage.get('parameters'), bench.get('trainable_parameters'), stage.get('epochs'), stage.get('seconds'),
                   bench.get('mean_latency_ms'), bench.get('samples_per_second'), None if peak is None else peak/1024**2,
                   ', '.join(spec.get('layer_masks', [])), json.dumps(spec, sort_keys=True),
                   performance.get('memory_gradients', {}).get('policy', 'all_pe_inputs_attached'),
                   (spec.get('score_gradients', {}).get('previous_score_in_delta', 'attached')
                    if spec.get('enabled') and spec.get('dynamics') else 'not_used')], 38)
    sheet.filter_range = f'A4:U{len(sheet.rows)}'
    return sheet


def _lasd_moe_sheet(results, stages):
    fields = ('Model', 'Seed', 'Attention score scope', 'PE layers fused', 'Heads',
              'Score input width', 'Experts', 'Selected experts per node', 'Score stop-gradient',
              'Fusion memories detached', 'Final encoder layers', 'Final encoder mask',
              'Total parameters', 'Trainable parameters', 'Readout epochs', 'Readout seconds',
              'Prerequisite epochs', 'Prerequisite seconds', 'Gradient history',
              'Diagnostic split', 'Diagnostic files (JSON)', 'Full architecture (JSON)',
              'Layer weight axes', 'Expert output width', 'Channels per fusion head',
              'Residual streams per PE', 'Final PE residual', 'Hidden-state detach scope',
              'Global score statistics', 'Global score input width', 'Global std epsilon',
              'Routing mechanism', 'Graph context blocks', 'Per-node layer context blocks',
              'Routing output width', 'Fusion detach by PE (JSON)',
              'Hyper-Connection scope', 'Decoder input normalization',
              'Aggregation distance', 'Attention orders (JSON)', 'Order projection MLPs', 'Order merge')
    sheet = Sheet('LASD_MoE', [42, 12, 40, 18, 12, 22, 14, 26, 26, 26, 24, 54,
                              24, 26, 22, 26, 24, 26, 75, 20, 85, 90, 22, 23, 30, 28, 32, 32, 36, 28, 24,
                              50, 26, 32, 24, 36, 80, 48, 24, 28, 26, 80],
                  freeze_rows=4, freeze_columns=2)
    sheet.note('LASD-MoE node-wise and headwise PE layer fusion', 1, 34)
    sheet.note('Only PE outputs and PE self-attention scores enter fusion; the SE prefix remains in the encoder. '
               'Each node keeps all heads. Routing uses Top-2 of four experts, or graph/layer context encoders '
               'and an MLP (no experts). The table records whether fusion memories are detached, whether an '
               'extra final encoder is present, and whether the live last PE memory is added as a residual. '
               'Graph detach v1/v2/v3 stop both score and fusion-memory gradients; v2/v3 omit the final '
               'encoder, and v3 adds the live last PE memory before the original metric decoder. '
               'v4 keeps scores and the last fusion memory live, detaches shallow fusion copies only, '
               'retains the final encoder and adds no extra residual. v5/v6 inherit v3 gradient boundaries: '
               'v5 uses HC in performance PE residuals; v6 applies feature LayerNorm '
               'after the residual sum. v7 adds A..A^K statistics with independent order MLPs summed before '
               'shared graph/layer routing, retaining v3 detach/residual rules. v8 combines v7 routing '
               'with v5 performance-PE HC; v9 adds v6 feature LayerNorm after the residual sum. '
               'v_12 adds the post-sum LayerNorm to v7 without HC; v_13 additionally uses that same '
               'no-HC LASD/LayerNorm architecture in its pretrained, frozen OP predictor. '
               'These variants have no final graph encoder. For multi-order variants, '
               'score input widths are per order. Fusion memories detached means '
               'at least one fusion tap is detached; the per-PE JSON specifies which ones.', height=112)
    sheet.note('Scores exclude diagonal and padded queries/keys after the original mask and before attention dropout. '
               'First differences are boundary zeros; cross-layer head indices are not semantic alignment. '
               'Prerequisites are shared OP prediction/cache dependencies; do not sum these columns across models. '
               'TrainingCost counts shared stages once. Diagnostics use validation samples.', height=66)
    sheet.add([Cell(value, 3) for value in fields], 44)
    stage_by_id = {stage['stage_id']: stage for stage in stages}
    seen = set()
    for record in results:
        mode, seed = record['mode'], record['seed']
        if mode not in ('device_op_cascade_pin', *LASD_MOE_MODELS_PIN) or (mode, seed) in seen:
            continue
        seen.add((mode, seed))
        spec = record['report'].get('lasd_moe_pin') or {}
        stage = next((stage_by_id[identity] for identity in record['stage_ids']
                      if identity.endswith('/' + mode)), {})
        prerequisites = [stage_by_id[identity] for identity in set(record['stage_ids'])
                         if identity != stage.get('stage_id')]
        diagnostic = record['report'].get('lasd_moe_diagnostics_pin') or {}
        diagnostic_files = {key: diagnostic[key] for key in ('scores', 'weights', 'experts', 'metadata', 'global_scores',
                                                            'power_scores', 'power_global_scores')
                            if key in diagnostic}
        history = (f'seed_{seed}_pin/stages_pin/{mode}/history_pin.json: encoder_gradients'
                   if spec else None)
        sheet.add([mode, seed, spec.get('attention_scope', 'none; original cascade'),
                   spec.get('base_layers', 0), spec.get('heads'), spec.get('input_dim', 0),
                   spec.get('experts', 0), spec.get('top_k', 0), spec.get('score_detach'),
                   (any(spec['fusion_memory_detach']) if 'fusion_memory_detach' in spec
                    else spec.get('hidden_state_detach')), spec.get('final_encoder_layers', 0),
                   spec.get('final_attention_mask'), stage.get('parameters'), stage.get('trainable_parameters'),
                   stage.get('epochs'), stage.get('seconds'),
                   sum(s.get('epochs', 0) for s in prerequisites),
                   sum(s.get('seconds', 0) for s in prerequisites), history,
                   diagnostic.get('split'), json.dumps(diagnostic_files, sort_keys=True),
                   json.dumps(spec, sort_keys=True),
                   spec.get('layer_weight_axes', 'B,N,L') if spec else None,
                   spec.get('expert_output_dim', spec.get('base_layers')) if spec.get('experts', 0) else None,
                   spec.get('channels_per_head'), spec.get('hyper_connection', {}).get('streams', 1),
                   spec.get('residual_connection', 'none'),
                   spec.get('hidden_state_detach_scope') if spec.get('hidden_state_detach') else 'none',
                   ', '.join(spec.get('global_context', {}).get('statistics', [])),
                   spec.get('global_context', {}).get('input_dim', 0),
                   spec.get('global_context', {}).get('epsilon'), spec.get('routing'),
                   spec.get('graph_layer_context', {}).get('graph_encoder_layers', 0),
                   spec.get('graph_layer_context', {}).get('layer_encoder_layers', 0),
                   spec.get('routing_output_dim', spec.get('expert_output_dim', spec.get('base_layers'))),
                   json.dumps(spec.get('fusion_memory_detach',
                       [bool(spec.get('hidden_state_detach'))] * spec.get('base_layers', 0))),
                   spec.get('hyper_connection', {}).get('scope', 'none'),
                   spec.get('decoder_input_normalization', 'none'),
                   spec.get('aggregation_distance', 1 if spec else 0),
                   json.dumps(spec.get('attention_powers', {}).get('orders', [1] if spec else [])),
                   spec.get('attention_powers', {}).get('independent_input_projections',
                       1 if 'graph_layer_context' in spec else 0),
                   spec.get('attention_powers', {}).get('merge', 'none')], 42)
    sheet.filter_range = f'A4:AP{len(sheet.rows)}'
    return sheet


def _low_rank_decoder_sheet(results, stages):
    fields = ('Model', 'Seed', 'Attention factors', 'FFN factors', 'Attention rank', 'FFN rank',
              'Total parameters', 'Trainable parameters', 'Readout epochs', 'Readout stage seconds',
              'Timed batch size', 'Full-cascade latency ms', 'Latency std ms', 'Samples/s',
              'CUDA process peak MiB', 'CUDA incremental peak MiB', 'Benchmark protocol')
    sheet = Sheet('LowRankDecoder', [44, 12, 22, 20, 20, 18, 24, 26, 22, 28,
                                     22, 30, 24, 24, 28, 30, 65],
                  freeze_rows=4, freeze_columns=2)
    sheet.note('Low-rank decoder ablation — original, attention, FFN, both', 1, 34)
    sheet.note('Only performance decoder projections/FFNs change. Encoder, frozen OP predictor, '
               'metric queries and MoE retain their architecture. All factors train from scratch.', height=42)
    sheet.note('Latency is a repeated resident batch including OP prediction; excludes input transfer. '
               'CUDA memory is process/resident-data scope, not model-only. Blank benchmark cells mean not measured. '
               'Readout time includes training and validation; early stopping may change epochs.', height=50)
    sheet.add([Cell(value, 3) for value in fields], 44)
    stage_by_id = {stage['stage_id']: stage for stage in stages}
    seen = set()
    for record in results:
        mode, seed = record['mode'], record['seed']
        if mode not in ('width_decoder_pin', *LOW_RANK_MODELS_PIN) or (mode, seed) in seen:
            continue
        seen.add((mode, seed))
        architecture = record['report']['width_decoder_pin']['performance']
        spec = architecture.get('low_rank') or {}
        stage = next((stage_by_id[identity] for identity in record['stage_ids']
                      if identity.endswith('/' + mode)), {})
        benchmark = _decoder_benchmark_pin(record, stage)
        memory = [None if benchmark.get(key) is None else benchmark[key] / (1024 ** 2)
                  for key in ('peak_allocated_bytes', 'incremental_peak_allocated_bytes')]
        sheet.add([mode, seed, 'yes' if spec.get('attention') else 'no',
                   'yes' if spec.get('ffn') else 'no', spec.get('attention_rank'), spec.get('ffn_rank'),
                   stage.get('parameters'), stage.get('trainable_parameters'), stage.get('epochs'),
                   stage.get('seconds'), benchmark.get('batch_size'), benchmark.get('mean_latency_ms'),
                   benchmark.get('latency_std_ms'), benchmark.get('samples_per_second'), *memory,
                   benchmark.get('protocol')], 40)
    sheet.filter_range = f'A4:Q{len(sheet.rows)}'
    return sheet


def _shared_decoder_sheet(results, stages):
    fields = ('Model', 'Seed', 'Parameterization', 'Attention scope', 'FFN factorized',
              'Attention rank', 'FFN rank', 'PE decoder branches', 'Shared down groups',
              'Shared projection roles', 'Shared down weight parameters',
              'Independent up weight parameters', 'Selected dense weight parameters',
              'Selected shared weight parameters', 'Selected weight saving fraction',
              'Total unique model parameters', 'Trainable unique parameters',
              'Readout epochs', 'Readout stage seconds', 'Timed batch size',
              'Full-cascade latency ms', 'Latency std ms', 'Samples/s',
              'CUDA process peak MiB', 'CUDA incremental peak MiB', 'Benchmark protocol')
    sheet = Sheet('SharedDecoder', [44, 12, 34, 24, 20, 20, 18, 24, 24, 65,
                                   30, 32, 30, 30, 26, 30, 28, 22, 28, 22,
                                   30, 24, 24, 28, 30, 65],
                  freeze_rows=4, freeze_columns=2)
    sheet.note('Shared-down decoder study — W_i = B_i A', 1, 34)
    sheet.note('A is trained once per projection role and decoder depth across PE branches; each B_i is independent. '
               'Circuits and seeds never share factors. Shared factor counts exclude biases; '
               'total model counts include the unchanged encoder, MoE and frozen OP predictor.', height=56)
    sheet.note('Dense and independent low-rank models appear only when selected. Blank shared-factor counts mean '
               'not applicable, not zero. Latency includes OP prediction on a resident batch; '
               'memory is process/resident-data scope. Parameter savings do not establish speedup.', height=56)
    sheet.add([Cell(value, 3) for value in fields], 48)
    stage_by_id = {stage['stage_id']: stage for stage in stages}
    seen = set()
    for record in results:
        mode, seed = record['mode'], record['seed']
        if mode not in ('width_decoder_pin', *LOW_RANK_MODELS_PIN, *SHARED_DECODER_MODELS_PIN):
            continue
        if (mode, seed) in seen:
            continue
        seen.add((mode, seed))
        architecture = record['report']['width_decoder_pin']['performance']
        shared = architecture.get('shared_down_basis')
        spec = shared or architecture.get('low_rank') or {}
        parameterization = spec.get('parameterization', 'dense_weights')
        attention_scope = spec.get('attention_scope', 'all' if spec.get('attention') else 'none')
        stage = next((stage_by_id[identity] for identity in record['stage_ids']
                      if identity.endswith('/' + mode)), {})
        benchmark = _decoder_benchmark_pin(record, stage)
        shared_counts = [spec.get(key) if shared else None for key in (
            'shared_group_count', 'shared_roles', 'shared_down_parameters',
            'independent_up_parameters', 'dense_weight_parameters',
            'shared_weight_parameters', 'parameter_saving_fraction')]
        if shared:
            shared_counts[1] = ', '.join(shared_counts[1])
        memory = [None if benchmark.get(key) is None else benchmark[key] / (1024 ** 2)
                  for key in ('peak_allocated_bytes', 'incremental_peak_allocated_bytes')]
        sheet.add([mode, seed, parameterization, attention_scope,
                   'yes' if spec.get('ffn') else 'no', spec.get('attention_rank'), spec.get('ffn_rank'),
                   architecture['branch_count'], *shared_counts,
                   stage.get('parameters'), stage.get('trainable_parameters'), stage.get('epochs'),
                   stage.get('seconds'), benchmark.get('batch_size'), benchmark.get('mean_latency_ms'),
                   benchmark.get('latency_std_ms'), benchmark.get('samples_per_second'), *memory,
                   benchmark.get('protocol')], 44)
    sheet.filter_range = f'A4:Z{len(sheet.rows)}'
    return sheet


def _statistics_sheet(rows):
    fields = ('circuit', 'split', 'mode', 'metric', 'scale', 'requires_op_at_inference',
              'uses_design_parameters', 'seed_ids', 'num_seeds', 'count_per_seed',
              *(score + suffix for score in SCORES for suffix in ('_defined_seeds', '_mean', '_std')))
    sheet = Sheet('Statistics', [30] * len(fields), freeze_rows=4, freeze_columns=4)
    sheet.note('Exact aggregated values in original physical units', 1, 34)
    sheet.note('Standard deviation uses ddof=1 and is blank when fewer than two scores are defined.')
    sheet.note('Mean/std cells in comparison sheets link to this worksheet. R2 is dimensionless.')
    sheet.add([Cell(field, 3) for field in fields], 44)
    for item in rows:
        sheet.add([Cell(item.get(field), 11 if field.endswith(('_mean', '_std')) else 5)
                   for field in fields])
    sheet.filter_range = f'A4:{_column(len(fields))}{len(sheet.rows)}'
    return sheet, fields


def _score_cell(row, score, divisor, fields, source_row, style, decimals):
    if row is None or row[score + '_mean'] is None:
        return Cell('n/a', style)
    average, average_format = _format_number(row[score + '_mean'] / divisor, decimals)
    deviation = row[score + '_std']
    mean_ref = f"'Statistics'!{_column(fields.index(score + '_mean') + 1)}{source_row}"
    std_ref = f"'Statistics'!{_column(fields.index(score + '_std') + 1)}{source_row}"
    deviation_format = _format_number(deviation / divisor, decimals)[1] if deviation is not None else average_format
    formatted_mean = f'TEXT({mean_ref}/{divisor},"{average_format}")'
    formula = (f'IF(ISNUMBER({mean_ref}),{formatted_mean}&'
               f'IF(ISNUMBER({std_ref})," ± "&TEXT({std_ref}/{divisor},"{deviation_format}"),""),"n/a")')
    text = average
    if deviation is not None:
        text += ' ± ' + _format_number(deviation / divisor, decimals)[0]
    defined = row[score + '_defined_seeds']
    if defined < row['num_seeds']:
        suffix = f' [{defined}/{row["num_seeds"]} seeds]'
        text += suffix
        formula += f'&"{suffix}"'
    return Cell(text, style, formula)


def _comparison_sheets(rows, models, fields, complete, decimals, *, recover_export=False):
    indexed = {(row['circuit'], row['split'], row['metric'], row['mode']): (index + 5, row)
               for index, row in enumerate(rows)}
    metric_order = {metric: index for index, metric in enumerate(METRICS)}
    identities = sorted({key[:3] for key in indexed},
                        key=lambda key: (key[0], key[1], metric_order.get(key[2], len(METRICS)), key[2]))
    sheets = []
    for score in SCORES:
        name = 'R2' if score == 'r2' else score.upper()
        sheet = Sheet(name, [26, 12, 25, 16, *([30] * len(models)), 16], freeze_rows=7, freeze_columns=4)
        sheet.note(f'{name} pin-level model comparison', 1, 34)
        status = 'COMPLETE' if complete else 'INCOMPLETE — provisional results, no ranking'
        if recover_export:
            status += ' — export recovered; original job failed at export'
        sheet.note('STATUS: ' + status, 4, 30)
        sheet.note('Mean ± sample std over seeds. One seed displays the mean alone; its std remains blank.')
        sheet.note('Higher R2 is better; lower MAE/RMSE is better. UGF errors are displayed in MHz.')
        sheet.note('Green marks the best unrounded mean within matching inference-input groups and matched seeds/counts.', height=32)
        if any(mode in ALL_STAGED_GATE_INPUTS_PIN for mode in models):
            sheet.note('Staged gates use additional training; compare TrainingCost and GateBeforeAfter. Highlighting is not a compute-matched significance test.', height=30)
        elif any(mode in ALL_NONSTAGED_GATE_INPUTS_PIN for mode in models):
            sheet.note('TRUE OP REFERENCE needs measured OP. SHUFFLE CONTROL is diagnostic and excluded from ranking; see ModelInputs.', height=30)
        else:
            sheet.note('TRUE OP REFERENCE requires measured OP at inference. Highlighting is not a significance test.', height=30)
        labels = [mode + ('\nTRUE OP REFERENCE' if mode in ORACLES else
                          '\nSHUFFLE CONTROL' if mode in SHUFFLE_CONTROLS_PIN else '') for mode in models]
        sheet.add([Cell(value, 3) for value in ('Circuit', 'Split', 'Metric', 'Unit', *labels, 'Labels / seed')], 64)
        for circuit, split, metric in identities:
            label, unit, divisor = METRICS.get(metric, (metric, 'dataset unit', 1))
            if score == 'r2':
                unit, divisor = 'dimensionless', 1
            found = [indexed.get((circuit, split, metric, mode)) for mode in models]
            best_modes = set()
            groups = defaultdict(list)
            for mode, entry in zip(models, found):
                if entry and mode not in SHUFFLE_CONTROLS_PIN:
                    row = entry[1]
                    groups[(row['requires_op_at_inference'], row['uses_design_parameters'])].append((mode, row))
            for members in groups.values():
                counts = {(tuple(row['seed_ids']), row['count_per_seed'], row[score + '_defined_seeds'])
                          for _, row in members}
                eligible = (complete and len(members) > 1 and len(counts) == 1
                            and all(row[score + '_mean'] is not None
                                    and row[score + '_defined_seeds'] == row['num_seeds'] for _, row in members))
                if eligible:
                    values = [row[score + '_mean'] for _, row in members]
                    best = max(values) if score == 'r2' else min(values)
                    best_modes.update(mode for mode, row in members if row[score + '_mean'] == best)
            cells = [circuit, split, label, unit]
            for mode, entry in zip(models, found):
                source_row, row = entry if entry else (None, None)
                cells.append(_score_cell(row, score, divisor, fields, source_row,
                                         9 if mode in best_modes else 7, decimals))
            counts = {entry[1]['count_per_seed'] for entry in found if entry}
            cells.append(next(iter(counts)) if len(counts) == 1 else 'varies')
            sheet.add(cells, 32)
        sheet.filter_range = f'A7:{_column(len(sheet.widths))}{len(sheet.rows)}'
        sheets.append(sheet)
    return sheets


def _per_seed_sheet(results, config):
    fields = ('circuit', 'split', 'model', 'seed', 'metric', 'count', 'mae', 'rmse', 'r2',
              'normalized_rmse', 'requires_measured_op', 'stage_ids')
    sheet = Sheet('PerSeed', [27, 12, 34, 12, 28, 14, 24, 24, 24, 24, 24, 70],
                  freeze_rows=4, freeze_columns=4)
    sheet.note('Per-seed physical-unit metrics', 1, 34)
    sheet.note('Exact source values are retained. UGF values here are in Hz, not the MHz display units.')
    sheet.note('Blank values are undefined or unavailable. Label count refers to the individual metric.')
    sheet.add([Cell(value, 3) for value in fields], 44)
    for record in sorted(results, key=lambda item: (item['mode'], item['seed'], item['report']['split'])):
        report = record['report']
        for metric, values in report['metrics'].items():
            sheet.add([_circuit_identity(record, config), report['split'], record['mode'], record['seed'], metric,
                       values['count'], *(Cell(values.get(score), 11) for score in ('mae', 'rmse', 'r2', 'normalized_rmse')),
                       report['requires_measured_op'], record['stage_ids']])
    sheet.filter_range = f'A4:{_column(len(fields))}{len(sheet.rows)}'
    return sheet


def _gate_normalization_metadata(mode, results):
    """Expose saved sample-relative settings without inventing dimensions."""
    if mode not in RELATIVE_GATE_MODELS_PIN:
        return [None] * 4
    values = []
    for key in ('gate_relative_normalization', 'gate_input_dim', 'gate_hidden_dim', 'norm_eps'):
        observed = {(record['report'].get('op_gate_pin') or {}).get(key)
                    for record in results if record['mode'] == mode}
        observed.discard(None)
        if len(observed) > 1:
            raise ValueError(f'Gate report {key} differs between seeds/splits for {mode}')
        default = V2_RELATIVE_NORMALIZATION_PIN if key == 'gate_relative_normalization' else None
        values.append(next(iter(observed), default))
    return values


def _gate_network_metadata(mode, results):
    """Preserve the exact saved expert budget and reject mixed architectures."""
    if mode not in MIXED_GATE_MODELS_PIN:
        return [None] * 5
    values = []
    for key in ('gate_network', 'gate_n_experts', 'gate_mlp_dropout',
                'gate_network_parameters', 'gate_architecture'):
        observed = [record['report']['op_gate_pin'][key] for record in results if record['mode'] == mode]
        serialized = {json.dumps(value, sort_keys=True, allow_nan=False) for value in observed}
        if len(serialized) > 1:
            raise ValueError(f'Gate report {key} differs between seeds/splits for {mode}')
        value = observed[0] if observed else None
        values.append(json.dumps(value, sort_keys=True) if key == 'gate_architecture' else value)
    return values


def _signed_gate_metadata(mode, results):
    if mode not in SIGNED_GATE_MODELS_PIN:
        return [None] * 6
    architectures = [record['report']['op_gate_pin']['gate_architecture']
                     for record in results if record['mode'] == mode]
    if not architectures:
        return [None] * 6
    # The complete architecture identity is checked across seeds by
    # _gate_network_metadata before we expose convenient human-readable fields.
    arch = architectures[0]
    strength = arch['bias_strength']
    return ['shared' if arch['shared_across_layers'] else 'independent_per_layer',
            ', '.join(f'PE{layer}' for layer in arch['gated_pe_layers']),
            arch['bias_transform'], json.dumps([-strength, strength]),
            arch['independent_gate_count'], arch['initialization']]


def _model_inputs_sheet(models, results=()):
    """Expose the A/B ablations without changing metric aggregation identity."""
    fields = ('Model', 'Study group', 'OP predictor encoder', 'Predicted OP node features',
              'Attention gate source', 'Measured OP required', 'Role / interpretation',
              'Base training', 'Final trainable modules', 'Attention gate scope', 'Gate version')
    widths = [48, 18, 30, 28, 58, 26, 80, 42, 34, 42, 18]
    include_normalization = any(mode in RELATIVE_GATE_MODELS_PIN for mode in models)
    if include_normalization:
        fields += ('Gate relative normalization', 'Gate input dimension', 'Gate hidden dimension', 'Gate norm epsilon')
        widths += [52, 24, 24, 24]
    include_network = any(mode in MIXED_GATE_MODELS_PIN for mode in models)
    if include_network:
        fields += ('Gate network', 'Gate experts per layer', 'Gate MLP dropout',
                   'Gate network parameters', 'Gate architecture (JSON)')
        widths += [24, 24, 24, 28, 90]
    include_signed = any(mode in SIGNED_GATE_MODELS_PIN for mode in models)
    if include_signed:
        fields += ('Gate parameter sharing', 'Gated PE layers', 'Gate score transform',
                   'Gate bias range', 'Independent gate networks', 'Gate initialization')
        widths += [30, 32, 36, 26, 28, 64]
    include_device_type = any(mode in TYPED_GATE_MODELS_PIN for mode in models)
    if include_device_type:
        fields += ('Gate device-type encoding', 'Gate device-type category order')
        widths += [40, 36]
    sheet = Sheet('ModelInputs', widths, freeze_rows=5, freeze_columns=1)
    sheet.note('Model inputs and operating-point gate controls', 1, 34)
    sheet.note('A: predicted OP features plus optional gate. B: OP only controls the gate; baseline has no OP dependency.', height=34)
    sheet.note('All new non-baseline gate variants use one frozen DEVICE-level OP predictor per seed, followed by a PIN-level encoder.', height=34)
    sheet.note('Staged variants disable gates during base training and freeze encoder weights during final gate training. Oracle/shuffle variants remain diagnostics.', height=34)
    sheet.add([Cell(value, 3) for value in fields], 44)
    alias_modes = {record['mode'] for record in results
                   if record['report'].get('ungated_base_checkpoint_pin')}
    for mode in models:
        normalization = _gate_normalization_metadata(mode, results) if include_normalization else []
        if include_network:
            normalization += _gate_network_metadata(mode, results)
        if include_signed:
            normalization += _signed_gate_metadata(mode, results)
        if include_device_type:
            normalization += (['one_hot; appended; no normalization', 'NMOS [1, 0]; PMOS [0, 1]']
                              if mode in TYPED_GATE_MODELS_PIN else [None, None])
        if mode in ALL_STAGED_GATE_INPUTS_PIN:
            base, final_modules = ALL_STAGED_GATE_INPUTS_PIN[mode]
            role = ('Same distilled base checkpoint across selected distilled gate variants'
                    if base == 'distilled student' else 'No teacher or latent distillation dependency')
            sheet.add([mode, 'staged gate', 'device', True, 'predicted OP', False,
                       role, base, final_modules, _gate_scope(mode), _gate_version(mode), *normalization], 46)
        elif mode in ALL_NONSTAGED_GATE_INPUTS_PIN:
            group, features, gate = ALL_NONSTAGED_GATE_INPUTS_PIN[mode]
            predictor = 'none' if mode == 'device_op_gate_only_base_pin' else 'device'
            role = ('Measured OP diagnostic reference; excluded from design-only inference group'
                    if mode in ORACLES else
                    'Diagnostic control; deterministic donors from training predicted OP only'
                    if mode in SHUFFLE_CONTROLS_PIN else
                    'No-gate baseline' if gate == 'none' else 'Predicted OP attention gate')
            sheet.add([mode, group, predictor, features, gate, mode in ORACLES, role,
                       'shared supervised ungated stage' if mode in alias_modes else 'No separate base stage',
                       'encoder and decoder' if gate == 'none'
                       else 'encoder, decoder and gate',
                       _gate_scope(mode), _gate_version(mode), *normalization], 46)
        else:
            sheet.add([mode, 'existing pin model', 'see saved model configuration',
                       None, 'no new OP gate', mode in ORACLES, 'Existing model contract is unchanged',
                       'see saved configuration', 'see stage parameter metadata', 'none', 'none', *normalization], 46)
    sheet.filter_range = f'A5:{_column(len(fields))}{len(sheet.rows)}'
    return sheet


def _gate_comparison_sheet(directory, results, *, allow_incomplete, base_records=None):
    """Show each saved ungated base and its final gated descendant on test only.

    These are per-seed physical-unit values, not extra selected models or an
    independent seed sample. Reading them never chooses a checkpoint.
    """
    fields = ('Model', 'Seed', 'Metric', 'Labels', 'Base training', 'Final trainable modules',
              'Base MAE', 'Final MAE', 'MAE change', 'Base RMSE', 'Final RMSE', 'RMSE change',
              'Base R2', 'Final R2', 'R2 change', 'Base checkpoint', 'Attention gate scope', 'Gate version')
    sheet = Sheet('GateBeforeAfter', [46, 12, 28, 14, 32, 30, *([24] * 9), 80, 42, 18],
                  freeze_rows=5, freeze_columns=3)
    sheet.note('Ungated base versus final gate model — per seed', 1, 34)
    sheet.note('Both test reports are evaluated after training. Test labels do not select checkpoints or fit transforms.', height=34)
    sheet.note('Change = final minus base. Negative MAE/RMSE and positive R2 changes are improvements; values retain physical units (UGF in Hz).', height=34)
    sheet.note('Distilled gate variants reuse one base per seed; its repeated reference is not another independent run. Extra gate training costs remain separate.', height=34)
    sheet.add([Cell(value, 3) for value in fields], 44)
    missing = []
    for record in sorted(results, key=lambda item: (item['mode'], item['seed'])):
        mode, seed = record['mode'], record['seed']
        if mode not in ALL_STAGED_GATE_INPUTS_PIN:
            continue
        path = directory / f'seed_{seed}_pin' / mode / 'gate_comparison_pin.json'
        if not path.is_file():
            if not allow_incomplete:
                raise ValueError(f'Missing staged gate comparison: {path}')
            missing.append(str(path))
            sheet.add([mode, seed, 'MISSING COMPARISON'], 32)
            continue
        comparison = _read_json(path)
        if not isinstance(comparison, dict):
            raise ValueError(f'Invalid gate comparison object: {path}')
        spec = staged_gate_spec_pin(mode)
        scope = spec['attention_scope']
        if comparison.get('attention_scope', scope) != scope:
            raise ValueError(f'Gate comparison attention scope differs from the model: {path}')
        for key, expected in (('base_family', spec['base_training']), ('final_phase', spec['final_phase'])):
            if comparison.get(key, expected) != expected:
                raise ValueError(f'Gate comparison {key} differs from the model: {path}')
        if comparison.get('gate_version', _gate_version(mode)) != _gate_version(mode):
            raise ValueError(f'Gate comparison version differs from the model: {path}')
        checkpoint = comparison.get('base_checkpoint')
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError(f'Gate comparison requires a base checkpoint path: {path}')
        base, final = comparison.get('base_test'), comparison.get('post_gate_test')
        # The ungated checkpoint is a separate model identity; it has no gate
        # contract. Validate its metrics as that base, not as its v3 descendant.
        checkpoint_path = (path.parent / checkpoint).resolve()
        for report_mode, report in ((checkpoint_path.parent.name, base), (mode, final)):
            if not isinstance(report, dict) or report.get('split') != 'test':
                raise ValueError(f'Gate comparison requires test reports: {path}')
            summary_rows_pin([dict(record, mode=report_mode, report=report)])
        if final['metrics'] != record['report']['metrics']:
            raise ValueError(f'Final gate comparison differs from the exported model result: {path}')
        if (mode in SIGNED_GATE_MODELS_PIN
                and final.get('op_gate_pin') != record['report'].get('op_gate_pin')):
            raise ValueError(f'Final gate comparison contract differs from the exported model: {path}')
        if set(base['metrics']) != set(final['metrics']):
            raise ValueError(f'Base and final gate metric schemas differ: {path}')
        if base_records is not None:
            checkpoint_path = (path.parent / checkpoint).resolve()
            identity = (seed, _circuit_identity(record, {}), base['split'], str(checkpoint_path))
            reference = dict(mode=checkpoint_path.parent.name, seed=seed, report=base,
                             circuit=_circuit_identity(record, {}), stage_ids=[],
                             base_checkpoint_pin=str(checkpoint_path))
            if identity in base_records and base_records[identity]['report'] != base:
                raise ValueError(f'Conflicting reports for the same shared base checkpoint: {checkpoint_path}')
            base_records[identity] = reference
        for metric, post in final['metrics'].items():
            before = base['metrics'][metric]
            if before['count'] != post['count']:
                raise ValueError(f'Base and final gate label counts differ: {path}')
            values = []
            for score in ('mae', 'rmse', 'r2'):
                old, new = before.get(score), post.get(score)
                change = None if old is None or new is None else new - old
                values.extend(Cell(value, 11) for value in (old, new, change))
            base_name, final_modules = ALL_STAGED_GATE_INPUTS_PIN[mode]
            sheet.add([mode, seed, metric, post['count'], base_name, final_modules,
                       *values, checkpoint, scope, _gate_version(mode)], 36)
    sheet.filter_range = f'A5:{_column(len(fields))}{len(sheet.rows)}'
    return sheet, missing


def _gate_study_sheet(directory, results, base_records, config, decimals):
    """Summarize shared ungated references once, without creating training runs."""
    aliases = {}
    for record in results:
        checkpoint = record['report'].get('ungated_base_checkpoint_pin')
        if checkpoint is None:
            continue
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError('Ungated base alias must be a checkpoint path')
        path = (directory / f'seed_{record["seed"]}_pin' / checkpoint).resolve()
        key = (record['seed'], _circuit_identity(record, config), record['report']['split'], str(path))
        if key in aliases:
            raise ValueError(f'Multiple selected models alias the same ungated base: {path}')
        aliases[key] = record
    references = []
    for identity, reference in base_records.items():
        if identity in aliases:
            baseline = aliases[identity]['report']
            before = reference['report']
            fields = ('metrics', 'count', 'normalized_mse', 'requires_measured_op')
            if any(baseline.get(field) != before.get(field) for field in fields):
                raise ValueError(f'Chosen baseline disagrees with its shared ungated checkpoint: {identity[-1]}')
        else:
            references.append(reference)
    rows = summary_rows_pin(results + references, config)
    reference_modes = {record['mode'] for record in references}
    fields = ('Circuit', 'Split', 'Model / base reference', 'Role', 'Gate version',
              'Attention scope', 'Metric', 'Seeds', 'Labels / seed', 'MAE mean ± std',
              'RMSE mean ± std', 'R2 mean ± std',
              *(score + suffix for score in SCORES for suffix in ('_mean', '_std')))
    sheet = Sheet('GateStudy', [28, 12, 52, 34, 18, 38, 28, 22, 18, 28, 28, 28, *([24] * 6)],
                  freeze_rows=5, freeze_columns=3)
    sheet.note('Gate study including ungated base references — mean ± sample std', 1, 34)
    sheet.note('References reuse saved checkpoints. They are not additional trained models or extra seeds; TrainingCost remains deduplicated.', height=34)
    sheet.note('Each shared base is counted once per seed. A selected baseline that explicitly aliases that same checkpoint replaces the duplicate reference.', height=34)
    sheet.note('All values retain physical units (UGF in Hz); R2 is dimensionless. One seed has no std. Different stage budgets are reported separately.', height=34)
    sheet.add([Cell(field, 3) for field in fields], 44)
    for row in rows:
        mode = row['mode']
        scores = []
        for score in SCORES:
            average, deviation = row[score + '_mean'], row[score + '_std']
            value = 'n/a' if average is None else _format_number(average, decimals)[0]
            if average is not None and deviation is not None:
                value += ' ± ' + _format_number(deviation, decimals)[0]
            if row[score + '_defined_seeds'] < row['num_seeds']:
                value += f' [{row[score + "_defined_seeds"]}/{row["num_seeds"]} seeds]'
            scores.append(value)
        sheet.add([row['circuit'], row['split'], mode,
                   'ungated base reference' if mode in reference_modes else 'selected model',
                   _gate_version(mode), _gate_scope(mode), row['metric'], row['seed_ids'],
                   row['count_per_seed'], *scores,
                   *(Cell(row[score + suffix], 11) for score in SCORES for suffix in ('_mean', '_std'))], 36)
    sheet.filter_range = f'A5:{_column(len(fields))}{len(sheet.rows)}'
    return sheet


def _cost_sheet(stages, results):
    fields = ('Stage ID', 'Used by models', 'Planned epochs', 'Actual epochs', 'Budget unit',
              'Planned boosting rounds per metric', 'Actual boosting rounds per metric',
              'Seconds', 'Optimizer steps', 'Examples seen', 'Parameters',
              'Trainable parameters', 'Device', 'Selection')
    sheet = Sheet('TrainingCost', [48, 64, 20, 20, 36, 28, 70, 22, 22, 22, 22, 24, 18, 80],
                  freeze_rows=5, freeze_columns=1)
    sheet.note('Training costs — each stage ID counted once', 1, 34)
    sheet.note('Shared teachers, OP predictors and ungated bases are counted once per seed; final gate stages add cost.', height=32)
    sheet.note('Epochs do not imply equal compute. XGBoost reports boosting rounds per metric, with blank epoch cells.', height=32)
    sheet.note('TOTAL unique stage seconds = ' + str(sum(stage['seconds'] for stage in stages))
               + '; optimizer steps = ' + str(sum(stage['optimizer_steps'] for stage in stages)))
    sheet.add([Cell(value, 3) for value in fields], 44)
    users = defaultdict(set)
    for record in results:
        for stage_id in record['stage_ids']:
            users[stage_id].add(record['mode'])
    for stage in stages:
        sheet.add([stage['stage_id'], ', '.join(sorted(users[stage['stage_id']])), stage['planned_epochs'],
                   stage['epochs'], stage.get('budget_unit', 'epochs'), stage.get('planned_boosting_rounds'),
                   stage.get('boosting_rounds'), Cell(stage['seconds'], 11), stage['optimizer_steps'], stage.get('examples_seen'),
                   stage.get('parameters'), stage.get('trainable_parameters'), stage.get('device'),
                   stage.get('selection')], 32)
    sheet.filter_range = f'A5:{_column(len(fields))}{len(sheet.rows)}'
    return sheet


def _resume_sheet(stages):
    """Separate recovered training investment from compute in this attempt."""
    fields = ('Stage ID', 'Recovery policy', 'Restored epoch', 'Optimizer restored',
              'New epochs', 'New optimizer steps', 'New seconds',
              'Retained total epochs', 'Retained total optimizer steps',
              'Unrecorded partial work', 'Source stage')
    sheet = Sheet('Resume', [56, 32, 20, 24, 20, 24, 24, 24, 30, 36, 90],
                  freeze_rows=4, freeze_columns=1)
    sheet.note('Resume — recovered stages and compute in this attempt', 1, 34)
    sheet.note('TrainingCost retains completed historical training once per stage. New columns below count only this attempt; RAM prediction caches are rebuilt.', height=44)
    sheet.note('A killed partial epoch is replayed. Legacy best-only recovery restarts its stage with a fresh optimizer; unsaved partial work cannot be counted exactly.', height=44)
    sheet.add([Cell(value, 3) for value in fields], 42)
    for stage in stages:
        audit = stage.get('resume', {})
        lineage, unknown = audit, False
        while isinstance(lineage, dict) and lineage:
            unknown |= bool(lineage.get('partial_prior_cost_unknown')
                            or lineage.get('discarded_partial_epoch_work_unknown'))
            lineage = lineage.get('source_recovery')
        sheet.add([stage['stage_id'], audit.get('policy', 'fresh_or_cache'), audit.get('restored_epoch', 0),
                   audit.get('optimizer_state_restored', False), audit.get('new_epochs', stage['epochs']),
                   audit.get('new_optimizer_steps', stage['optimizer_steps']),
                   Cell(audit.get('new_seconds', stage['seconds']), 11),
                   stage['epochs'], stage['optimizer_steps'], unknown, audit.get('source_stage')], 36)
    sheet.filter_range = f'A4:{_column(len(fields))}{len(sheet.rows)}'
    return sheet


def _selected_gate_study_sheet(directory, results, config, decimals):
    """Keep each selected gate model paired with exactly its own base seeds."""
    combined = None
    for mode in sorted({r['mode'] for r in results} & ALL_STAGED_GATE_INPUTS_PIN.keys()):
        members = [r for r in results if r['mode'] == mode]
        references = {}
        _gate_comparison_sheet(directory, members, allow_incomplete=False, base_records=references)
        paired = _gate_study_sheet(directory, members, references, config, decimals)
        if combined is None:
            combined = Sheet('GateStudy', [50, *paired.widths], freeze_rows=5, freeze_columns=4)
            combined.note('Gate study — bases matched to each selected gate model', 1, 38)
            combined.note('Each gate model and its base use exactly the same selected seeds. '
                          'A base can appear in multiple paired comparisons.', height=40)
            combined.note('Repeated base rows describe the same saved checkpoint; '
                          'they are not extra runs or extra training cost.', height=40)
            combined.note('Values retain physical units (UGF in Hz). '
                          'Different gate models can select different seed sets.', height=38)
            combined.add([Cell('Paired gate model', 3), *paired.rows[4]], 44)
        for row in paired.rows[5:]:
            combined.add([mode, *row], 36)
    combined.filter_range = f'A5:{_column(len(combined.widths))}{len(combined.rows)}'
    return combined


def export_results_pin(source, output=None, *, overwrite=False, allow_incomplete=False,
                       finalizing=False, recover_export=False, decimals=4, seed_selection=None):
    """Validate and export a completed run; finalizing accepts ready_to_export.

    An explicit provisional export is possible with allow_incomplete=True. Its
    status is prominent and every comparison highlight is disabled.

    recover_export accepts only failed_export runs and retains every completeness
    check. It writes only the workbook, preserving original run status, reports,
    configs, costs and checkpoints. No dataset or training runtime is loaded.

    seed_selection creates a separate, explicitly test-selected view. Source
    completeness and every original report/config/cost are validated first.
    """
    if recover_export and (allow_incomplete or finalizing):
        raise ValueError('--recover-export cannot be combined with provisional export or finalizing')
    if type(decimals) is not int or not 1 <= decimals <= 10:
        raise ValueError('decimals must be an integer between 1 and 10')
    if seed_selection is not None:
        if (not isinstance(seed_selection, dict)
                or set(seed_selection) != {'k', 'models_better', 'models_worse'}):
            raise ValueError('seed_selection requires k, models_better and models_worse')
        if type(seed_selection['k']) is not int or seed_selection['k'] < 1:
            raise ValueError('k must be a positive integer')
        if allow_incomplete or finalizing or overwrite:
            raise ValueError('Seed selection requires a completed source and a new output file')
    source = _resolve_source(source)
    directory = source.parent
    default_name = ('summary_pin.xlsx' if seed_selection is None else
                    f'summary_seed_selection_k{seed_selection["k"]}_pin.xlsx')
    output = Path(output).expanduser().resolve() if output is not None else directory / default_name
    if output.suffix.lower() != '.xlsx' or not output.stem.endswith('_pin'):
        raise ValueError('Pin workbook output must end in _pin.xlsx')
    if seed_selection is not None and output == directory / 'summary_pin.xlsx':
        raise ValueError('Selected-seed output must not replace the original summary_pin.xlsx')
    if output.exists() and not overwrite:
        raise ValueError(f'Excel output already exists; choose a new filename: {output}')
    results, config, run = (_read_json(path) for path in
                            (source, directory / 'config_pin.json', directory / 'run_pin.json'))
    if not isinstance(config, dict) or not config:
        raise ValueError('config_pin.json must contain the effective experiment configuration')
    rows = summary_rows_pin(results, config)
    models, complete, missing = _validate_plan(results, run, allow_incomplete=allow_incomplete,
                                              finalizing=finalizing, recover_export=recover_export)
    stages = _validate_stages(_read_json(directory / 'stages_pin.json'), results)
    configuration, missing_configs = _configuration_sheet(directory, config, run, results,
                                                           allow_incomplete=allow_incomplete)
    if recover_export:
        configuration.note('EXPORT RECOVERED: all planned results/configurations/costs are validated. '
                           'Original failed_export metadata and Slurm failure are preserved; no retraining.', 4, 42)
    complete = complete and not missing_configs
    if missing:
        configuration.note('MISSING RESULTS: ' + json.dumps(missing), 4, 42)
    gate_comparison = None
    base_records = {}
    if any(mode in ALL_STAGED_GATE_INPUTS_PIN for mode in models):
        gate_comparison, missing_gate_comparisons = _gate_comparison_sheet(
            directory, results, allow_incomplete=allow_incomplete, base_records=base_records)
        complete = complete and not missing_gate_comparisons
        if missing_gate_comparisons:
            configuration.note('MISSING GATE COMPARISONS: ' + json.dumps(missing_gate_comparisons), 4, 42)
    original_results, original_rows = results, rows
    selection_audit = None
    if seed_selection is not None:
        if gate_comparison is not None and any(mode in VERSIONED_GATE_MODELS_PIN for mode in models):
            # Validate original base aliases too, even when their seeds will
            # be discarded from the derived view.
            _gate_study_sheet(directory, results, base_records, config, decimals)
        from final_exam.seed_selection_pin import select_seeds_pin
        results, selection_audit = select_seeds_pin(
            results, circuit_of=lambda record: _circuit_identity(record, config), **seed_selection)
        rows = summary_rows_pin(results, config)
        if gate_comparison is not None:
            base_records = {}
            gate_comparison, _ = _gate_comparison_sheet(
                directory, results, allow_incomplete=False, base_records=base_records)
    statistics, fields = _statistics_sheet(rows)
    sheets = _comparison_sheets(rows, models, fields, complete, decimals, recover_export=recover_export)
    sheets.extend((_per_seed_sheet(results, config), statistics,
                   _cost_sheet(stages, original_results), configuration))
    if run.get('resume'):
        sheets.append(_resume_sheet(stages))
    if any(mode in WIDTH_MODELS_PIN for mode in models):
        sheets.append(_width_decoder_sheet(results))
    if (any(mode in LOW_RANK_MODELS_PIN for mode in models)
            or ('low_rank_decoder_pin' in config and 'width_decoder_pin' in models)):
        sheets.append(_low_rank_decoder_sheet(results, stages))
    if any(mode in SHARED_DECODER_MODELS_PIN for mode in models):
        sheets.append(_shared_decoder_sheet(results, stages))
    if any(mode in LASD_MODELS_PIN for mode in models):
        sheets.append(_lasd_sheet(results, stages))
    if any(mode in LASD_MOE_MODELS_PIN for mode in models):
        sheets.append(_lasd_moe_sheet(results, stages))
    if any(mode in ALL_GATE_REPORTS_PIN for mode in models):
        sheets.append(_model_inputs_sheet(models, results))
    if gate_comparison is not None:
        sheets.append(gate_comparison)
        if any(mode in VERSIONED_GATE_MODELS_PIN for mode in models):
            sheets.append(_selected_gate_study_sheet(directory, results, config, decimals)
                          if selection_audit is not None else
                          _gate_study_sheet(directory, results, base_records, config, decimals))
    if selection_audit is not None:
        from final_exam.seed_selection_pin import label_selected_sheets_pin, selection_sheet_pin
        label_selected_sheets_pin([s for s in sheets if s.name not in ('TrainingCost', 'Configuration', 'Resume')])
        source_cost = next(s for s in sheets if s.name == 'TrainingCost')
        source_cost.rows[0][0].value = 'FULL SOURCE EXPERIMENT COST — every trained stage counted once'
        source_cost.note('Includes discarded seeds: selecting reported seeds does not refund training. '
                         'SelectedTrainingCost is only the retained-result dependency subset.', height=40)
        configuration.note('Full original run/configuration metadata is retained. SeedSelection identifies '
                           'the model-specific subset used for this derived workbook.', height=40)
        all_statistics, _ = _statistics_sheet(original_rows)
        all_statistics.name = 'AllSeedStatistics'
        all_statistics.rows[0][0].value = 'ALL SOURCE SEEDS — original unfiltered mean and sample std'
        all_per_seed = _per_seed_sheet(original_results, config)
        all_per_seed.name = 'AllSeedPerSeed'
        all_per_seed.rows[0][0].value = 'ALL SOURCE SEEDS — original unfiltered physical-unit metrics'
        dependency_ids = {stage_id for r in results for stage_id in r['stage_ids']}
        selected_cost = _cost_sheet([s for s in stages if s['stage_id'] in dependency_ids], results)
        selected_cost.name = 'SelectedTrainingCost'
        selected_cost.rows[0][0].value = 'SELECTED DEPENDENCIES ONLY — not the full experiment cost'
        selected_cost.note('TrainingCost retains the complete source cost, including discarded seeds.', height=36)
        sheets.extend((selection_sheet_pin(selection_audit, source=source,
                                          source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
                       all_statistics, all_per_seed, selected_cost))
    # The reusable writer validates all XML and writes atomically. Publishing
    # with link prevents concurrent exporters from overwriting an existing file.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.final-exam-report-pin-', dir=output.parent) as temporary:
        prepared = Path(temporary) / 'report_pin.xlsx'
        _write_workbook(prepared, sheets)
        if overwrite:
            os.replace(prepared, output)
        else:
            try:
                # Windows rename is atomic and refuses to replace an existing file.
                if os.name == 'nt':
                    os.rename(prepared, output)
                else:
                    os.link(prepared, output)
            except FileExistsError as exc:
                raise ValueError(f'Excel output already exists: {output}') from exc
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='Run directory, raw-run directory, or results_pin.json')
    parser.add_argument('--output', help='New .xlsx filename, default <training-run>/summary_pin.xlsx')
    parser.add_argument('--overwrite', action='store_true', help='Explicitly replace the derived workbook')
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument('--allow-incomplete', action='store_true', help='Export provisional results without highlighting')
    recovery.add_argument('--recover-export', action='store_true',
                          help='Recover a failed_export workbook after strict validation; no retraining or metadata changes')
    args = parser.parse_args(argv)
    try:
        path = export_results_pin(args.source, args.output, overwrite=args.overwrite,
                              allow_incomplete=args.allow_incomplete, recover_export=args.recover_export)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(path)


if __name__ == '__main__':
    main()
