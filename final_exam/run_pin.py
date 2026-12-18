#!/usr/bin/env python3
"""Matched pin-level single-circuit experiments with independently saved stages."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from final_exam.staged_gate_registry_pin import (
    STAGED_GATE_MODELS_PIN, FUSION_STAGED_GATE_MODELS_PIN,
    ALL_STAGED_GATE_MODELS_PIN, staged_gate_spec_pin,
)
from final_exam.gate_version_registry_pin import (
    VERSIONED_JOINT_GATE_MODELS_PIN, VERSIONED_GATE_MODELS_PIN, SIGNED_GATE_MODELS_PIN, gate_version_pin,
)
from final_exam.width_registry_pin import ALL_WIDTH_MODELS_PIN as WIDTH_MODELS_PIN, WIDTH_PREDICTOR_PIN, width_settings_pin
from final_exam.low_rank_registry_pin import LOW_RANK_MODELS_PIN, low_rank_settings_pin, low_rank_spec_pin
from final_exam.shared_decoder_registry_pin import (
    SHARED_DECODER_MODELS_PIN, shared_decoder_settings_pin, shared_decoder_spec_pin,
)
from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from final_exam.lasd_registry_pin import ALL_LASD_MODELS_PIN as LASD_MODELS_PIN, lasd_settings_pin
from final_exam.lasd_moe_registry_pin import (
    LASD_MOE_MODELS_PIN, LASD_OP_VARIANTS_PIN, LASD_OP_PREDICTOR_NAMES_PIN, lasd_moe_settings_pin,
)
# Resolve the lightweight reporting dependencies before importing raw data or
# training. A late import can mix a newly pulled reporter with an old registry
# already cached by a long-running process. Keep this callable for the whole run.
try:
    from final_exam.summarize_pin import export_results_pin
except ImportError as exc:
    raise ImportError(
        'Pin report imports failed before training. Synchronize the repository '
        'files and restart Python; do not update this checkout while a job is '
        'running. Saved failed_export results can be exported with '
        'summarize_pin.py --recover-export in a fresh process.'
    ) from exc

MODEL_NAMES_PIN = ('mlp_pin', 'xgboost_pin', 'gat_pin', 'deepgen_supervised_pin', 'deepgen_op_pretrained_pin',
               'gtn_pin', 'zerosim_supervised_pin', 'accformer_pin', 'predicted_op_pin',
               'student_predicted_op_pin', 'student_predicted_op_distill_pin',
               'op_oracle_pin', 'design_op_oracle_pin')
# Baseline membership is explicit: later registry additions must not depend on
# a model's position in MODEL_NAMES_PIN. This module remains stdlib-only.
MULTI_NORM_BASELINES_PIN = {
    'multi_accformer_pin': 'accformer_pin',
    'multi_deepgen_supervised_pin': 'deepgen_supervised_pin',
}
BASELINE_MODELS_PIN = ('mlp_pin', 'xgboost_pin', 'gat_pin', 'deepgen_supervised_pin',
    'deepgen_op_pretrained_pin', 'gtn_pin', 'zerosim_supervised_pin', 'accformer_pin',
    *MULTI_NORM_BASELINES_PIN, *ACCFORMER_LASD_PIN)
GATE_MODELS_PIN = ('device_op_cascade_pin', 'device_op_gate_pin',
                  'device_op_gate_oracle_pin', 'device_op_gate_shuffle_pin',
                  'device_op_gate_only_base_pin', 'device_op_gate_only_pin',
                  'device_op_gate_only_oracle_pin', 'device_op_gate_only_shuffle_pin')
GATE_MODELS_PIN += VERSIONED_JOINT_GATE_MODELS_PIN
ALL_GATE_MODELS_PIN = GATE_MODELS_PIN + ALL_STAGED_GATE_MODELS_PIN
RESUMABLE_GATE_MODELS_PIN = ALL_STAGED_GATE_MODELS_PIN + VERSIONED_JOINT_GATE_MODELS_PIN + ('device_op_cascade_pin',)
RESUMABLE_MODELS_PIN = (RESUMABLE_GATE_MODELS_PIN + WIDTH_MODELS_PIN + LASD_MOE_MODELS_PIN
                        + tuple(ACCFORMER_LASD_PIN))
RECOVERABLE_STAGES_PIN = frozenset(RESUMABLE_MODELS_PIN + (WIDTH_PREDICTOR_PIN,
    'device_op_predictor_pin', 'design_op_oracle_pin', 'device_op_distill_encoder_pin',
    'device_op_distill_readout_pin', 'device_op_supervised_readout_pin') + tuple(LASD_OP_PREDICTOR_NAMES_PIN.values()))
MODEL_NAMES_PIN += ALL_GATE_MODELS_PIN + WIDTH_MODELS_PIN + LASD_MOE_MODELS_PIN
MODEL_NAMES_PIN += tuple(MULTI_NORM_BASELINES_PIN) + tuple(ACCFORMER_LASD_PIN)
CASCADE_MODELS_PIN = frozenset({'predicted_op_pin', 'student_predicted_op_pin', 'student_predicted_op_distill_pin'})
REFERENCES_PIN = frozenset({'op_oracle_pin', 'design_op_oracle_pin',
                           'device_op_gate_oracle_pin', 'device_op_gate_only_oracle_pin'})


def _pin_name(name):
    """Keep registered version suffixes verbatim in checkpoints/logs/stage IDs."""
    return name if name.endswith('_pin') or name in MODEL_NAMES_PIN else name + '_pin'


def op_predictor_name_pin(mode):
    """Stage identity for the OP prerequisite; None means no OP pretraining."""
    if mode in LASD_OP_VARIANTS_PIN:
        return LASD_OP_PREDICTOR_NAMES_PIN[LASD_OP_VARIANTS_PIN[mode][1]]
    if mode == 'width_decoder_op_pin':
        return WIDTH_PREDICTOR_PIN
    if mode in CASCADE_MODELS_PIN:
        return 'op_predictor_pin'
    if mode == 'deepgen_op_pretrained_pin':
        return 'deepgen_op_predictor_pin'
    if mode in (set(ALL_GATE_MODELS_PIN) - {'device_op_gate_only_base_pin'}) | set(WIDTH_MODELS_PIN) | set(LASD_MOE_MODELS_PIN):
        return 'device_op_predictor_pin'
    return None


def resolved_op_predictor_pin(config, predictor_name):
    """Complete OP settings, independent of subsequent downstream grid changes.

    ``config`` must already be the resolved OP-stage config, as saved in its
    checkpoint. Only fields consumed by OP training enter this identity.
    """
    from experiments.op_transfer.engine import settings
    from experiments.op_transfer.predictor_config import OP_TRAINING_KEYS
    options = settings(config)
    result = dict(model=copy.deepcopy(config['model']), training={
        key: options['epochs']['op_predictor'] if key == 'epochs' else options[key]
        for key in sorted(OP_TRAINING_KEYS)})
    if predictor_name in LASD_OP_PREDICTOR_NAMES_PIN.values():
        result['lasd'] = lasd_moe_settings_pin(config.get('op_predictor', {}).get('lasd'))
    if predictor_name == WIDTH_PREDICTOR_PIN:
        result['width_decoder_pin'] = width_settings_pin(config.get('width_decoder_pin'), config['model'])
    return result


def validate_request_pin(config, models, seeds, device, smoke=False, *, gate_config_version=None, joint=False, single_search=False):
    from device_jepa.model import ModelConfig
    from device_jepa.resident import require_device
    from experiments.op_transfer.engine import settings
    if joint and single_search:
        raise ValueError('joint and single_search are mutually exclusive')
    config = copy.deepcopy(config)
    if 'final_exam' in config:
        raise ValueError('Use a pin configuration with final_exam_pin; device configuration is not interchangeable')
    extra = config.setdefault('final_exam_pin', {})
    if set(extra) - {'models', 'model_overrides', 'xgboost'}:
        raise ValueError('Unknown final_exam configuration keys')
    selected = list(extra.get('models', MODEL_NAMES_PIN) if models is None else models)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(MODEL_NAMES_PIN):
        raise ValueError('Select distinct model names from --list-models')
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Seeds must be unique integers in [0, 2**32)')
    data = config['dataset']
    if (len(data.get('train_circuits', [])) < (2 if joint else 1) or
            (not joint and len(data.get('train_circuits', [])) != 1) or data.get('ood_circuits')):
        raise ValueError('Joint ID requires >=2 train circuits; single ID requires one; neither permits OOD')
    if (joint or single_search) and any('_shuffle_' in name for name in selected):
        scope = 'single-circuit search' if single_search else 'joint ID'
        raise ValueError(f'Single-topology shuffle controls are not supported by {scope}')
    overrides = extra.get('model_overrides', {})
    if set(overrides) - set(BASELINE_MODELS_PIN):
        raise ValueError('Architecture overrides use baseline IDs; cascades share zerosim_supervised settings')
    if smoke:
        config['op_transfer'] = settings(config)
        config['op_transfer']['epochs'] = dict.fromkeys(config['op_transfer']['epochs'], 1)
        config['op_transfer']['epochs'].update(readout=2, student_predicted_op=2)
        config['op_transfer']['patience'] = 0
        extra.setdefault('xgboost', {})['num_boost_round'] = 2
    config['model'] = ModelConfig(**config['model']).to_dict()
    for override in overrides.values():
        ModelConfig(**{**config['model'], **override})
    options = settings(config)
    # Validate the OP architecture independently, even when downstream dims differ.
    from experiments.op_transfer.predictor_config import predictor_config, validate_encoder_transfer
    op_config = predictor_config(effective_config_pin(config, 'zerosim_supervised_pin', seeds[0]), smoke=smoke)
    if 'op_predictor' in config:
        config['op_predictor'] = op_config['op_predictor']
    if 'deepgen_op_pretrained_pin' in selected:
        transfer_cfg = effective_config_pin(config, 'deepgen_op_pretrained_pin', seeds[0])
        validate_encoder_transfer(transfer_cfg, predictor_config(transfer_cfg))
    if set(selected) & set(WIDTH_MODELS_PIN) or 'width_decoder_pin' in config:
        config['width_decoder_pin'] = width_settings_pin(config.get('width_decoder_pin'), config['model'])
    if set(selected) & set(LASD_MODELS_PIN) or 'lasd_pin' in config:
        config['lasd_pin'] = lasd_settings_pin(config.get('lasd_pin'))
    if set(selected).intersection((*LASD_MOE_MODELS_PIN, *ACCFORMER_LASD_PIN)) or 'lasd_moe_pin' in config:
        config['lasd_moe_pin'] = lasd_moe_settings_pin(config.get('lasd_moe_pin'))
    if set(selected) & set(LOW_RANK_MODELS_PIN) or 'low_rank_decoder_pin' in config:
        config['low_rank_decoder_pin'] = low_rank_settings_pin(config.get('low_rank_decoder_pin'))
        effective_model = {**config['model'], **overrides.get('zerosim_supervised_pin', {})}
        for mode in selected:
            low_rank_spec_pin(mode, config['low_rank_decoder_pin'], effective_model)
    if set(selected) & set(SHARED_DECODER_MODELS_PIN) or 'shared_decoder_pin' in config:
        config['shared_decoder_pin'] = shared_decoder_settings_pin(config.get('shared_decoder_pin'))
        effective_model = {**config['model'], **overrides.get('zerosim_supervised_pin', {})}
        for mode in selected:
            shared_decoder_spec_pin(mode, config['shared_decoder_pin'], effective_model)
    if set(selected) & set(ALL_GATE_MODELS_PIN) or 'op_gate_pin' in config:
        from final_exam.models.op_gate_pin import validate_gate_config_pin
        versions = {gate_version_pin(mode) for mode in selected if mode in VERSIONED_GATE_MODELS_PIN}
        version = gate_config_version or next((v for v in ('v7', 'v6', 'v5', 'v4', 'v3', 'v2') if v in versions), None)
        if versions & {'v4', 'v5', 'v6', 'v7'}:
            effective_model = {**config['model'], **overrides.get('zerosim_supervised_pin', {})}
            if effective_model['cross_layers'] < 2:
                raise ValueError('V4–V7 gates require at least two fusion PE layers')
        config['op_gate_pin'] = validate_gate_config_pin(config.get('op_gate_pin'), version=version)
    epochs = options['epochs']
    if not epochs['readout'] == epochs['student_predicted_op'] == (
            epochs['predicted_op_distill_encoder'] + epochs['predicted_op_distill_decoder']):
        raise ValueError('Matched downstream budgets require readout == student_predicted_op '
                         '== predicted_op_distill_encoder + predicted_op_distill_decoder')
    require_device(device)
    if 'xgboost_pin' in selected:
        if importlib.util.find_spec('xgboost') is None:
            raise ValueError('Selected xgboost requires pip install -r final_exam/requirements.txt')
        from final_exam.tree_pin import validate_tree_config_pin
        validate_tree_config_pin(config)
    return config, selected


def effective_config_pin(config, mode, seed):
    value = copy.deepcopy(config)
    key = 'zerosim_supervised_pin' if mode in (CASCADE_MODELS_PIN | REFERENCES_PIN | set(ALL_GATE_MODELS_PIN)
        | set(WIDTH_MODELS_PIN) | set(LASD_MOE_MODELS_PIN)
        | {WIDTH_PREDICTOR_PIN, 'op_predictor', 'op_predictor_pin', 'device_op_predictor_pin'}
        | set(LASD_OP_PREDICTOR_NAMES_PIN.values())) else mode
    override = value.get('final_exam_pin', {}).get('model_overrides', {}).get(key, {})
    value['model'].update(override)
    value.setdefault('training', {})['seed'] = seed
    if mode in {WIDTH_PREDICTOR_PIN, 'op_predictor', 'op_predictor_pin', 'device_op_predictor_pin'} | set(LASD_OP_PREDICTOR_NAMES_PIN.values()):
        from experiments.op_transfer.predictor_config import predictor_config
        value = predictor_config(value)
    return value


def gate_contract_pin(mode):
    """Explicit inference inputs for the two paired gate studies."""
    if mode not in ALL_GATE_MODELS_PIN:
        raise ValueError('Not a device-OP gate study model')
    if mode in ALL_STAGED_GATE_MODELS_PIN:
        spec = staged_gate_spec_pin(mode)
        return dict(group='staged_features_and_gate', uses_predicted_op_features=True,
                    gate_source='predicted_op', predictor_granularity='device',
                    requires_measured_op=False, attention_scope=spec['attention_scope'],
                    diagnostic_control=False,
                    base_training=spec['base_training'],
                    gate_version=gate_version_pin(mode),
                    final_trainable='gate_and_decoder' if spec['final_phase'] == 'gate_decoder' else 'gate_only')
    features = '_only_' not in mode and mode != 'device_op_gate_only_pin'
    source = ('none' if mode in ('device_op_cascade_pin', 'device_op_gate_only_base_pin') else
              'true_op' if mode in REFERENCES_PIN else
              'shuffled_predicted_op' if '_shuffle_' in mode else 'predicted_op')
    return dict(group='A_features_and_gate' if features else 'B_gate_only',
                uses_predicted_op_features=features, gate_source=source,
                predictor_granularity='none' if mode == 'device_op_gate_only_base_pin' else 'device',
                requires_measured_op=mode in REFERENCES_PIN,
                attention_scope=('fusion_after_first_self_attention' if mode in SIGNED_GATE_MODELS_PIN
                                 else 'fusion_self_attention' if mode in VERSIONED_JOINT_GATE_MODELS_PIN and '_fusion_' in mode
                                 else 'all_encoder_self_attention' if source != 'none' else 'none'),
                gate_version=gate_version_pin(mode) if source != 'none' else 'none',
                diagnostic_control=source in ('true_op', 'shuffled_predicted_op'))


def _gate_input_dim_pin(model):
    if model.gate is None:
        return None
    fields = len(model.gate.field_names)
    return (model.gate.input_dim if model.gate_version not in ('v0', 'v1') else
            fields + 8 if model.gate_version == 'v1' else 2 * fields)


def _gate_metadata_pin(model):
    """Persist sample-relative input and version-specific network contracts."""
    if getattr(model, 'gate_version', None) not in ('v2', 'v3', 'v4', 'v5', 'v6', 'v7'):
        return {}
    metadata = dict(gate_relative_normalization='per_sample_per_field_all_valid_mos',
                gate_input_dim=_gate_input_dim_pin(model),
                gate_hidden_dim=model.gate.cfg.dim,
                norm_eps=model.gate.settings['norm_eps'],
                gate_normalization=copy.deepcopy(model.gate.normalization_contract))
    if model.gate_version in ('v3', 'v4', 'v5', 'v6', 'v7'):
        metadata.update(gate_network='mixed_mlp',
                        gate_n_experts=model.gate.settings['n_experts'],
                        gate_mlp_dropout=model.gate.settings['mlp_dropout'],
                        gate_network_parameters=sum(p.numel() for p in model.gate.parameters()),
                        gate_architecture=copy.deepcopy(model.gate.architecture_contract))
    return metadata


def oracle_gate_coverage_pin(ctx, predictor, split, batch_size):
    """Count true OP used only by the explicitly measured-OP gate references."""
    import torch
    from final_exam.op_gate_data_pin import device_input_pin
    observed = torch.zeros((), dtype=torch.long, device=ctx.device)
    supported_count = torch.zeros_like(observed)
    with torch.no_grad():
        for batch in ctx.batches(split, batch_size, op=True):
            support = predictor.topology_mask(device_input_pin(batch))
            actual = (support & batch['owner_op_mask'] & batch['owner_op_target_mask'].unsqueeze(-1)
                      & torch.isfinite(batch['owner_op']))
            observed += actual.sum()
            supported_count += support.sum()
    count, denominator = int(observed), int(supported_count)
    return dict(observed_supported_fields=count, supported_fields=denominator,
                fraction=count / denominator if denominator else None,
                missing_policy='fill from the same frozen predicted OP; no additional missingness feature')


def save_checkpoint_pin(directory, model, ctx, mode, seed, dependencies, options, config, kind='op_transfer'):
    import torch
    from experiments.op_transfer.engine import _cpu_state
    from experiments.op_transfer.resume import atomic_torch_save, atomic_json
    from final_exam.models.op_transfer_pin import describe_model_pin
    mode = _pin_name(mode)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = dict(format='final_exam_pin_v1', granularity='pin', kind=kind, mode=mode, seed=seed,
                   state_dict=_cpu_state(model), model_config=config['model'], config=config,
                   preprocessing=ctx.prep, manifest=ctx.full_manifest,
                   selected_sample_ids=ctx.selection, stage_ids=dependencies, options=options,
                   trainable_parameters=[name for name, parameter in model.named_parameters()
                                         if parameter.requires_grad],
                   requires_measured_op=mode in REFERENCES_PIN)
    if kind == 'op_transfer':
        payload['recipe'] = describe_model_pin(model)
    elif kind == 'deepgen_op_predictor':
        payload['support'] = model.support_metadata
    else:
        payload['factory_name'] = 'deepgen_supervised_pin' if mode == 'deepgen_op_pretrained_pin' else mode
    if mode in ALL_GATE_MODELS_PIN:
        payload['input_contract_pin'] = {**gate_contract_pin(mode), **_gate_metadata_pin(model)}
    if mode in WIDTH_MODELS_PIN or mode in LASD_MOE_MODELS_PIN or mode in ACCFORMER_LASD_PIN:
        payload['input_contract_pin'] = model.architecture_contract
    if hasattr(model, '_op_pretraining_metadata_pin'):
        payload['op_pretraining'] = copy.deepcopy(model._op_pretraining_metadata_pin)
    atomic_torch_save(directory / 'checkpoint_pin.pt', payload)
    atomic_json(directory / 'config_pin.json', config)
    atomic_json(directory / 'dependencies_pin.json', dict(stage_ids=dependencies))


def load_checkpoint_pin(path, device='cpu'):
    import torch
    from device_jepa.resident import require_device
    from final_exam.models.op_transfer_pin import OPPredictorPin, rebuild_model_pin
    from final_exam.models.models_pin import build_encoder_pin, build_model_pin
    path = Path(path)
    if path.suffix == '.json':
        if json.loads(path.read_text()).get('format') == 'multi_circuit_xgboost_pin_v1':
            from final_exam.multi_circuit.tree_pin import load_xgboost_joint_pin
            return load_xgboost_joint_pin(path, device)
        from final_exam.tree_pin import load_xgboost_pin
        return load_xgboost_pin(path, device)
    value = torch.load(path, map_location='cpu', weights_only=True)
    if value.get('format') != 'final_exam_pin_v1':
        raise ValueError('Expected a final_exam checkpoint')
    cfg, prep = value['model_config'], value['preprocessing']
    if value['kind'] == 'op_transfer':
        model = rebuild_model_pin(value['recipe'], cfg, prep)
    elif value['kind'] == 'deepgen_op_predictor':
        model = OPPredictorPin(build_encoder_pin('deepgen_supervised_pin', cfg, prep), prep, value['support'], encoder_name='deepgen_supervised_pin')
    elif value['kind'] == 'baseline':
        name = value['factory_name']
        if name in ACCFORMER_LASD_PIN or value['mode'] in ACCFORMER_LASD_PIN:
            if name != value['mode'] or value['config']['model'] != cfg:
                raise ValueError('ACCFormer LASD model identity or model configuration mismatch')
            model = build_model_pin(name, cfg, prep, lasd_moe_config=value['config']['lasd_moe_pin'])
            if value.get('input_contract_pin') != model.architecture_contract:
                raise ValueError('ACCFormer LASD architecture mismatch')
        else:
            model = build_model_pin(name, cfg, prep)
    else:
        raise ValueError('Unknown checkpoint kind')
    model.load_state_dict(value['state_dict'], strict=True)
    if 'trainable_parameters' in value:
        trainable = set(value['trainable_parameters'])
        if trainable - set(dict(model.named_parameters())):
            raise ValueError('Checkpoint gradient metadata does not match the architecture')
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in trainable)
    model.to(require_device(device)).eval()
    return model, value


def _revision():
    from final_exam.common.provenance import code_revision
    return code_revision(ROOT)


def run_experiment_pin(data_path, config_path, output, models, seeds, device, *, log_dir=None,
                   manifest_path=None, smoke=False, resume_from=None, joint=False, single_search=False, evaluation_split='test',
                   preprocessing_path=None, compact_stage_checkpoints=False,
                   op_pretrain_only=False, pretrained_op_checkpoint=None):
    import torch
    from device_jepa.data import load_dataset, build_manifest, verify_manifest, dataset_fingerprint
    from device_jepa.resident import require_device
    from device_jepa.training import _check_dataset_options, seed_everything, state_digest
    from experiments.op_transfer import engine
    from experiments.op_transfer.resume import atomic_torch_save, atomic_json
    from final_exam.data_pin import PinDataContext
    from final_exam.models.op_transfer_pin import op_objective_pin, op_input_pin
    from final_exam.models.op_transfer_pin import PredictedOPDistillationPin, PredictedOPEncoderDistillationPin
    from final_exam.models.op_transfer_pin import (OPPredictorPin, PredictedOPCascadePin, ReadoutModelPin,
        decoder_pin, design_encoder_pin, fit_op_support_pin, freeze, op_encoder_pin)
    from final_exam.logging_utils import log_to
    from final_exam.models.models_pin import build_encoder_pin, build_model_pin, prepare_model_pin
    from final_exam.models.op_gate_pin import DeviceOPPredictorPin, DeviceOPGateModelPin
    from final_exam.models.width_decoder_pin import WidthDeviceOPPredictorPin, WidthDecoderModelPin
    from final_exam.models.lasd_moe_pin import LASDMoEModelPin
    from final_exam.models.lasd_op_predictor_pin import LASDDeviceOPPredictorPin
    from final_exam.models.staged_op_gate_pin import StagedOPGateModelPin, StagedOPEncoderDistillationPin
    from final_exam.op_gate_data_pin import prepare_device_predictions_pin, build_shuffle_bank_pin
    from final_exam.stage_resume_pin import (validate_source_pin, validate_data_pin,
                                             restore_scaler_pin, scaler_digest_pin,
                                             recover_cache_cost_pin)

    if joint and single_search:
        raise ValueError('joint and single_search are mutually exclusive')
    campaign_mode = joint or single_search
    if evaluation_split not in ('val', 'test') or (not campaign_mode and evaluation_split != 'test'):
        raise ValueError('Only search campaigns can select validation-only evaluation')
    if (op_pretrain_only or pretrained_op_checkpoint is not None) and (not campaign_mode or evaluation_split != 'val'):
        raise ValueError('OP search/reuse is validation-only; formal seeds must retrain OP from scratch')
    if op_pretrain_only and pretrained_op_checkpoint is not None:
        raise ValueError('OP search must fit its own candidate, not reuse an OP checkpoint')
    if campaign_mode:
        from final_exam.multi_circuit.context_pin import MultiCircuitContextPin
        from final_exam.multi_circuit.metrics_pin import evaluate_joint_pin, negative_macro_r2_pin
        PinDataContext = MultiCircuitContextPin
    output = Path(output).resolve()
    if not output.name.endswith('_pin'):
        raise ValueError('Pin output directory must end with _pin')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Choose a new/empty output directory')
    # Resolve the source study's namespace before adding defaults. A baseline-only
    # subset of a signed-gate run must not acquire legacy sigmoid/epsilon settings.
    source_gate_version = None
    if resume_from is not None:
        from final_exam.stage_resume_pin import training_directory_pin, read_json
        source_record = read_json(training_directory_pin(resume_from) / 'run_pin.json')
        source_versions = {gate_version_pin(mode) for mode in source_record.get('models', [])
                           if mode in VERSIONED_GATE_MODELS_PIN}
        source_gate_version = next((v for v in ('v7', 'v6', 'v5', 'v4', 'v3', 'v2') if v in source_versions), None)
    config, models = validate_request_pin(json.loads(Path(config_path).read_text()), models, seeds, device, smoke,
                                         gate_config_version=source_gate_version, joint=joint, single_search=single_search)
    if op_pretrain_only or pretrained_op_checkpoint is not None:
        if len(models) != 1 or len(seeds) != 1 or op_predictor_name_pin(models[0]) is None:
            raise ValueError('OP search/reuse requires one OP-dependent model and one search seed')
    logs = Path(log_dir).resolve() if log_dir else output / 'logs_pin'
    resume_source, source_run, saved_preprocessing, source_cohort, source_manifest = (None,) * 5
    if resume_from is not None:
        resume_source, source_run, saved_preprocessing, source_cohort, source_manifest = validate_source_pin(
            resume_from, config, models, seeds, output=output, logs=logs, smoke=smoke,
            allowed_models=MODEL_NAMES_PIN if campaign_mode else RESUMABLE_MODELS_PIN)
        if (bool(source_run.get('joint')) != bool(joint)
                or bool(source_run.get('single_search')) != bool(single_search)
                or campaign_mode and source_run.get('evaluation_splits') != [evaluation_split]):
            if joint:
                raise ValueError('Joint resume requires the same search/formal protocol; search weights cannot initialize formal seeds')
            raise ValueError('Resume requires the same single/joint search/formal protocol; search weights cannot initialize formal seeds')
    # A subset recovery must keep the original baseline's training provenance.
    versioned_gate_study = bool(set(models) & set(VERSIONED_GATE_MODELS_PIN) or
                    source_run and set(source_run.get('models', [])) & set(VERSIONED_GATE_MODELS_PIN))
    device = require_device(device)
    options = engine.settings(config)
    seed_everything(seeds[0], options['torch_threads'])
    manifest = json.loads(Path(manifest_path).read_text()) if manifest_path else source_manifest
    dataset = load_dataset(data_path, sampling_config=(manifest or {}).get('sampling', config.get('dataset')))
    circuits = config['dataset']['train_circuits']
    circuit = '+'.join(circuits) if campaign_mode else circuits[0]
    if {row['circuit_id'] for row in dataset['samples']} != set(circuits):
        raise ValueError('Canonical dataset must contain exactly the configured circuits')
    identities = {}
    for row in dataset['samples']:
        identity = tuple(engine.group_keys(row))
        if row['circuit_id'] in identities and identities[row['circuit_id']] != identity:
            raise ValueError('Each circuit requires a fixed topology/device identity')
        identities[row['circuit_id']] = identity
    representative = dataset['samples'][0]
    representatives = {row['circuit_id']: row for row in dataset['samples']}
    pin_counts = {name: len(row.get('ports', {})) + sum(len(d['terminals']) for d in row['devices'])
                  for name, row in representatives.items()}
    pin_count = max(pin_counts.values())
    capacities = {mode: effective_config_pin(config, mode, seeds[0])['model']['max_devices']
                  for mode in models}
    too_small = [mode for mode, capacity in capacities.items() if capacity < pin_count]
    if too_small:
        raise ValueError(f'{pin_count} pin/port tokens exceed max_devices capacity for {too_small}; no truncation')
    op_capacities = []
    if set(models) & ((set(ALL_GATE_MODELS_PIN) - {'device_op_gate_only_base_pin'}) | set(WIDTH_MODELS_PIN) | set(LASD_MOE_MODELS_PIN)):
        op_capacities.append(('device_op_predictor_pin', max(len(row['devices']) for row in representatives.values())))
    if set(models) & CASCADE_MODELS_PIN:
        op_capacities.append(('op_predictor_pin', pin_count))
    for predictor_name, required in op_capacities:
        capacity = effective_config_pin(config, predictor_name, seeds[0])['model']['max_devices']
        if capacity < required:
            raise ValueError(f'{required} tokens exceed op_predictor.model.max_devices={capacity} for {predictor_name}; no truncation')
    if manifest is None:
        manifest = build_manifest(dataset, config=config['dataset'])
    verify_manifest(dataset, manifest)
    _check_dataset_options(config, manifest)
    if manifest['ood'] or not all(manifest[k] for k in ('train', 'val', 'test')):
        raise ValueError('Single-circuit manifest requires train/val/test and an empty OOD split')
    if any('_shuffle_' in name for name in models) and len(manifest['train']) < 2:
        raise ValueError('Shuffled OP control requires at least two training samples')
    fingerprint = dataset_fingerprint(dataset)
    if resume_source:
        validate_data_pin(source_run, source_manifest, manifest, fingerprint, source_cohort)
    if not logs.name.endswith('_pin'):
        raise ValueError('Pin log directory must end with _pin')
    if (logs / 'experiment_pin.log').exists():
        raise ValueError('Choose a fresh experiment log directory')
    output.mkdir(parents=True, exist_ok=True)
    # O_EXCL prevents concurrent runs claiming the same empty directory.
    with (output / '.run_pin.lock').open('x') as lock:
        lock.write(str(os.getpid()))
    run = dict(status='running', granularity='pin', models=models, seeds=seeds, circuit=circuit,
               pin_tokens=pin_count, physical_devices=len(representative['devices']),
               resident_token_capacity=max(capacities.values()),
               evaluation_splits=[evaluation_split], joint=joint, circuits=circuits, pin_counts=pin_counts,
               device=str(device), code_commit=_revision(),
               dataset_fingerprint=fingerprint, log_dir=str(logs),
               slurm_job_id=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURM_NODELIST'),
               torch_version=str(torch.__version__), started_unix=time.time(), smoke=smoke,
               budget_policy=('equal base downstream maxima; staged gates add op_transfer.epochs.gate; '
                              'prerequisite costs separate and deduplicated; XGBoost uses rounds'))
    if single_search:
        run['single_search'] = True
    if op_pretrain_only:
        run['op_pretrain_only'] = True
    if pretrained_op_checkpoint is not None:
        run['pretrained_op_checkpoint'] = str(Path(pretrained_op_checkpoint).resolve())
    if resume_source:
        run['resume'] = dict(source_training_output=str(resume_source), source_code_commit=source_run.get('code_commit'),
                             source_status=source_run.get('status'), source_unchanged=True,
                             boundary='completed epochs; incomplete legacy weights restart their stage')
    atomic_json(output / 'run_pin.json', run)
    atomic_json(output / 'config_pin.json', config)
    atomic_json(output / 'manifest_pin.json', manifest)
    atomic_json(output / 'model_sources_pin.json', json.loads(
        (ROOT / 'final_exam/models/SOURCES_pin.json').read_text()))
    if saved_preprocessing is None and preprocessing_path is not None:
        saved_preprocessing = json.loads(Path(preprocessing_path).read_text())
    results, stages = [], []
    op_pretraining = None
    try:
        with log_to(logs / 'experiment_pin.log'):
            try:
                context_config = copy.deepcopy(config)
                context_config['model']['max_devices'] = max(capacities.values())
                ctx = PinDataContext(dataset, manifest, context_config, device, {}, output,
                                     preprocessing=saved_preprocessing)
                if campaign_mode:
                    ctx.evaluation_split = evaluation_split
                ctx.compact_stage_checkpoints = bool(compact_stage_checkpoints)
                stage_identity = dict(dataset_fingerprint=fingerprint, manifest=manifest, cohort=ctx.selection)
                if resume_source:
                    print(f'Resume source: {resume_source}; completed stages will be reused; RAM caches are rebuilt', flush=True)
                for seed in seeds:
                    ctx.output = output / f'seed_{seed}_pin'
                    ctx.output.mkdir()
                    shared, dependencies = {}, {}
                    # One cache per frozen predictor in this seed. Keep both
                    # families distinct and activate the right one for each run.
                    prediction_caches = {}
                    selected_op_digest = None

                    def save(model, mode, deps, model_cfg, kind='op_transfer', shared_stage=False):
                        mode = _pin_name(mode)
                        path = ctx.output / 'shared_pin' / mode if shared_stage else ctx.output / mode
                        save_checkpoint_pin(path, model, ctx, mode, seed, deps, engine.settings(model_cfg), model_cfg, kind)

                    def stage(model, name, epoch_key, model_cfg, objective=engine.performance_objective,
                              *, log_name=None, **kwargs):
                        name = _pin_name(name)
                        if log_name:
                            log_name = '/'.join(_pin_name(p) for p in log_name.split('/'))
                        path = logs / f'seed_{seed}_pin' / (log_name or name) / 'train_pin.log'
                        original_config = ctx.config
                        ctx.config = model_cfg
                        stage_options = engine.settings(model_cfg) if epoch_key == 'op_predictor' else options
                        try:
                            with log_to(path):
                                print(f'seed={seed} stage={name} budget={stage_options["epochs"][epoch_key]}', flush=True)
                                prepare_model_pin(model, ctx, stage_options)
                                resume_args = {}
                                if campaign_mode or (set(models) & set(RESUMABLE_MODELS_PIN) and name in RECOVERABLE_STAGES_PIN):
                                    identity = copy.deepcopy(stage_identity)
                                    if selected_op_digest is not None:
                                        identity['selected_op_state_digest'] = selected_op_digest
                                    if name in WIDTH_MODELS_PIN or name == WIDTH_PREDICTOR_PIN:
                                        identity['width_architecture'] = (model.head.architecture_contract
                                            if name == WIDTH_PREDICTOR_PIN else model.architecture_contract)
                                    if name in LASD_MOE_MODELS_PIN:
                                        identity['lasd_moe_architecture'] = model.architecture_contract
                                    if name in ACCFORMER_LASD_PIN:
                                        identity['accformer_lasd_pin'] = model.architecture_contract
                                    if name in FUSION_STAGED_GATE_MODELS_PIN:
                                        identity['attention_scope'] = staged_gate_spec_pin(name)['attention_scope']
                                    if name in VERSIONED_GATE_MODELS_PIN:
                                        gate_version = gate_version_pin(name)
                                        identity.update(gate_version=gate_version,
                                            attention_scope=gate_contract_pin(name)['attention_scope'])
                                        if gate_version in ('v2', 'v3', 'v4', 'v5', 'v6', 'v7'):
                                            identity['gate_normalization'] = copy.deepcopy(model.gate.normalization_contract)
                                        if gate_version in ('v3', 'v4', 'v5', 'v6', 'v7'):
                                            identity['gate_architecture'] = copy.deepcopy(model.gate.architecture_contract)
                                    if hasattr(model, 'teacher_scaler'):
                                        identity['teacher_scaler_digest'] = scaler_digest_pin(model.teacher_scaler.state_dict())
                                    resume_args = dict(resume_identity=identity,
                                        resume_from=resume_source / f'seed_{seed}_pin' / 'stages_pin' / name if resume_source else None)
                                if campaign_mode and epoch_key in ('readout', 'teacher', 'gate', 'student_predicted_op', 'predicted_op_distill_decoder'):
                                    kwargs['selection_callback'] = lambda m: negative_macro_r2_pin(
                                        ctx, getattr(m, 'student', m), options, measured_op=kwargs.get('op', False))
                                model, cost = engine.fit_stage(ctx, model, name, stage_options['epochs'][epoch_key],
                                                              stage_options, seed, objective, artifact_suffix='_pin',
                                                              **resume_args, **kwargs)
                        finally:
                            ctx.config = original_config
                        cost.update(stage_id=f'seed_{seed}_pin/{name}', seed=seed)
                        stages.append(cost)
                        if resume_source:
                            atomic_json(output / 'resume_pin.json', dict(**run['resume'],
                                stages=[dict(stage_id=s['stage_id'], **s.get('resume', {'policy': 'fresh_or_cache'}))
                                        for s in stages]))
                        atomic_json(ctx.output / 'stages_pin' / name / 'config_pin.json', model_cfg)
                        if not campaign_mode:
                            engine.export_summary(output, results, stages, artifact_suffix='_pin')
                        return model, cost['stage_id']

                    def fit_predictor(model, name, cfg, *, kind='op_transfer'):
                        """Train a prerequisite or reuse the search-seed OP winner only."""
                        from final_exam.models.op_transfer_pin import describe_model_pin
                        import math
                        nonlocal selected_op_digest
                        name = _pin_name(name)
                        resolved = resolved_op_predictor_pin(cfg, name)
                        if pretrained_op_checkpoint is None:
                            model, dep = stage(model, name, 'op_predictor', cfg, op_objective_pin,
                                               op=True, log_name='shared_pin/' + name)
                            cost = stages[-1]
                            metadata = dict(predictor_name=name, resolved_op_predictor=resolved,
                                score=float(cost['selection']['best_value']),
                                selection_objective='validation_normalized_op_field_equal_mse',
                                cost=copy.deepcopy(cost), state_digest=state_digest(model),
                                search_stage=bool(op_pretrain_only))
                        else:
                            path = Path(pretrained_op_checkpoint).resolve()
                            saved = torch.load(path, map_location='cpu', weights_only=True)
                            metadata = saved.get('op_pretraining')
                            if (saved.get('format') != 'final_exam_pin_v1' or saved.get('kind') != kind
                                    or saved.get('mode') != name or saved.get('seed') != seed
                                    or saved.get('manifest') != ctx.full_manifest
                                    or saved.get('selected_sample_ids') != ctx.selection
                                    or saved.get('preprocessing') != ctx.prep):
                                raise ValueError('OP checkpoint family, seed, dataset, split or preprocessing mismatch')
                            if (not isinstance(metadata, dict) or metadata.get('predictor_name') != name
                                    or metadata.get('resolved_op_predictor') != resolved
                                    or metadata.get('search_stage') is not True
                                    or metadata.get('selection_objective') != 'validation_normalized_op_field_equal_mse'
                                    or type(metadata.get('score')) not in (float, int)
                                    or not math.isfinite(metadata['score'])):
                                raise ValueError('OP checkpoint search settings or validation selection mismatch')
                            if kind == 'op_transfer' and saved.get('recipe') != describe_model_pin(model):
                                raise ValueError('OP checkpoint recipe differs from the requested predictor')
                            if kind == 'deepgen_op_predictor' and saved.get('support') != model.support_metadata:
                                raise ValueError('OP checkpoint training support differs')
                            model.load_state_dict(saved['state_dict'], strict=True)
                            if metadata.get('state_digest') != state_digest(model):
                                raise ValueError('OP checkpoint weights disagree with their recorded digest')
                            selected_op_digest = metadata['state_digest']
                            dep = f'seed_{seed}_pin/{name}'
                            stages.append(dict(stage_id=dep, seed=seed, epochs=0, planned_epochs=0,
                                optimizer_steps=0, examples_seen=0, seconds=0.,
                                parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=0,
                                selection=copy.deepcopy(metadata['cost']['selection']),
                                reused_op_checkpoint=str(path), reuse='selected_op_search_seed_only'))
                            print(f'Reusing selected OP checkpoint: {path}', flush=True)
                        model._op_pretraining_metadata_pin = copy.deepcopy(metadata)
                        return model, dep

                    def predictor():
                        if 'op_predictor' not in shared:
                            cfg = effective_config_pin(config, 'op_predictor', seed)
                            seed_everything(seed, engine.settings(cfg)['torch_threads'])
                            model = OPPredictorPin(design_encoder_pin(cfg['model'], ctx.prep), ctx.prep,
                                                fit_op_support_pin(ctx.rows['train'], ctx.prep)).to(device)
                            model, dep = fit_predictor(model, 'op_predictor', cfg)
                            shared['op_predictor'] = freeze(model)
                            dependencies['op_predictor'] = [dep]
                            save(model, 'op_predictor', [dep], cfg, shared_stage=True)
                        return shared['op_predictor']

                    def teacher(use_design):
                        mode = 'design_op_oracle_pin' if use_design else 'op_oracle_pin'
                        if mode not in shared:
                            cfg = effective_config_pin(config, mode, seed)
                            seed_everything(seed, options['torch_threads'])
                            model = ReadoutModelPin(op_encoder_pin(cfg['model'], ctx.prep, use_design=use_design),
                                                 decoder_pin(cfg['model'], ctx.prep),
                                                 source='design_op' if use_design else 'op').to(device)
                            model, dep = stage(model, mode, 'teacher', cfg, op=True, log_name=f'shared_pin/{mode}')
                            shared[mode] = freeze(model)
                            dependencies[mode] = [dep]
                            save(model, mode, [dep], cfg, shared_stage=True)
                        return shared[mode]

                    def device_predictor(wide=False, *, lasd_variant=None):
                        name = (LASD_OP_PREDICTOR_NAMES_PIN[lasd_variant] if lasd_variant else
                                WIDTH_PREDICTOR_PIN if wide else 'device_op_predictor_pin')
                        if name not in shared:
                            cfg = effective_config_pin(config, name, seed)
                            seed_everything(seed, engine.settings(cfg)['torch_threads'])
                            support = fit_op_support_pin(ctx.rows['train'], ctx.prep)
                            if lasd_variant:
                                model = LASDDeviceOPPredictorPin(lasd_variant, cfg['model'], ctx.prep,
                                    support, cfg.get('op_predictor', {}).get('lasd')).to(device)
                            else:
                                cls = WidthDeviceOPPredictorPin if wide else DeviceOPPredictorPin
                                extra = {'width_config': cfg['width_decoder_pin']} if wide else {}
                                model = cls(cfg['model'], ctx.prep, support, **extra).to(device)
                            model, dep = fit_predictor(model, name, cfg)
                            shared[name] = freeze(model)
                            dependencies[name] = [dep]
                            save(model, name, [dep], cfg, shared_stage=True)
                            started = time.perf_counter()
                            with log_to(logs / f'seed_{seed}_pin' / 'shared_pin' / name / 'cache_pin.log'):
                                # No measured OP or performance labels are used in this forward-only pass.
                                if not campaign_mode:
                                    prepare_device_predictions_pin(ctx, model, engine.settings(cfg), splits=('train', 'val', 'test'))
                            prediction_caches[name] = (ctx.device_prediction_digest_pin, ctx.device_predictions_pin)
                            if device.type == 'cuda':
                                torch.cuda.synchronize(device)
                            cache_id = f'seed_{seed}_pin/' + (f'frozen_{name}_cache_pin' if lasd_variant else
                                'frozen_width_device_op_cache_pin' if wide else 'frozen_device_op_cache_pin')
                            cache_cost = dict(stage_id=cache_id, seed=seed, epochs=0, planned_epochs=0,
                                optimizer_steps=0, examples_seen=0 if campaign_mode else sum(len(ctx.rows[s]) for s in ('train','val','test')),
                                seconds=time.perf_counter()-started, parameters=sum(p.numel() for p in model.parameters()),
                                trainable_parameters=0, device=str(device),
                                selection={'kind': 'forward_only_preparation', 'uses_measured_op': False})
                            if campaign_mode:
                                cache_cost['selection']['kind'] = ('single_search_on_demand_no_global_cache'
                                    if single_search else 'joint_on_demand_no_global_cache')
                            cache_cost = recover_cache_cost_pin(resume_source, seed, cache_cost, predictor_name=name)
                            stages.append(cache_cost)
                            dependencies[name].append(cache_id)
                            atomic_json(ctx.output / 'shared_pin' / name / 'prediction_cache_pin.json', cache_cost)
                        ctx.device_prediction_digest_pin, ctx.device_predictions_pin = prediction_caches[name]
                        return shared[name]

                    def deepgen_predictor():
                        name = 'deepgen_op_predictor_pin'
                        if name not in shared:
                            from experiments.op_transfer.predictor_config import predictor_config
                            cfg = predictor_config(effective_config_pin(config, 'deepgen_op_pretrained_pin', seed))
                            seed_everything(seed, engine.settings(cfg)['torch_threads'])
                            model = OPPredictorPin(build_encoder_pin('deepgen_supervised_pin', cfg['model'], ctx.prep),
                                ctx.prep, fit_op_support_pin(ctx.rows['train'], ctx.prep), encoder_name='deepgen_supervised_pin').to(device)
                            model, dep = fit_predictor(model, name, cfg, kind='deepgen_op_predictor')
                            shared[name], dependencies[name] = model, [dep]
                            save(model, name, [dep], cfg, 'deepgen_op_predictor', True)
                        return shared[name]

                    def shuffle_bank():
                        if 'shuffle_bank_pin' not in shared:
                            predictor_model = device_predictor()
                            shared['shuffle_bank_pin'] = build_shuffle_bank_pin(ctx, predictor_model,
                                options['batch_size'], seed)
                        return shared['shuffle_bank_pin']

                    def staged_base(distilled):
                        """Prepare one ungated base per family/seed, independent of model order."""
                        name = 'device_op_distilled_base_pin' if distilled else 'device_op_supervised_base_pin'
                        if name in shared:
                            return shared[name], name
                        canonical_mode = ('device_op_distill_gate_pin' if distilled else
                                          'device_op_supervised_gate_pin')
                        cfg = effective_config_pin(config, canonical_mode, seed)
                        op_model = device_predictor()
                        predictor_digest = state_digest(op_model)
                        source = teacher(True) if distilled else None
                        teacher_digest = state_digest(source) if source is not None else None
                        # Dependencies may have trained in a different requested model order.
                        # Reset before construction so both the base and dormant gate are identical.
                        seed_everything(seed, options['torch_threads'])
                        model = StagedOPGateModelPin(cfg['model'], ctx.prep, op_model,
                            mode=canonical_mode, gate_config=cfg.get('op_gate_pin')).to(device)
                        deps = dependencies['device_op_predictor_pin'][:]
                        gate_digest = state_digest(model.gate)
                        audit = dict(base_family='distilled' if distilled else 'supervised',
                            gate_was_disabled_during_base=True, gate_initial_digest=gate_digest,
                            predictor_digest=predictor_digest, teacher_digest=teacher_digest,
                            teacher_checkpoint='../design_op_oracle_pin/checkpoint_pin.pt' if distilled else None,
                            inference_requires_measured_op=False)
                        base_directory = ctx.output / 'shared_pin' / name
                        base_directory.mkdir(parents=True, exist_ok=True)
                        if distilled:
                            deps += dependencies['design_op_oracle_pin']
                            model.initialize_from_teacher(source)
                            model.set_phase('distill_encoder')
                            decoder_digest = state_digest(model.decoder)
                            scale = restore_scaler_pin(resume_source, seed, name, ctx, cfg, options)
                            if scale is None:
                                scale = engine.fit_scaler(ctx, source.encoder, options, 'design_op',
                                    input_filter=lambda batch: op_input_pin(batch, use_design=True))
                            atomic_torch_save(base_directory / 'alignment_scales_pin.pt', scale.state_dict())
                            pair = StagedOPEncoderDistillationPin(model, source, scale).to(device)
                            metadata = lambda m: dict(teacher_scaler=scale.state_dict(),
                                teacher_checkpoint='../../shared_pin/design_op_oracle_pin/checkpoint_pin.pt',
                                gate_disabled=True, selection_objective='validation latent alignment')
                            pair, dep = stage(pair, 'device_op_distill_encoder_pin',
                                'predicted_op_distill_encoder', cfg, lambda m,b: m.objective(b),
                                op=True, log_name=f'shared_pin/{name}/encoder_pin', checkpoint_extra=metadata)
                            deps.append(dep)
                            model = pair.student
                            if state_digest(model.decoder) != decoder_digest:
                                raise AssertionError('Decoder changed during staged encoder-only distillation')
                            if state_digest(source) != teacher_digest:
                                raise AssertionError('Frozen staged teacher changed')
                            del pair
                            model.set_phase('readout')
                            encoder_digest = state_digest(model.encoder)
                            model, dep = stage(model, 'device_op_distill_readout_pin',
                                'predicted_op_distill_decoder', cfg,
                                log_name=f'shared_pin/{name}/decoder_pin')
                            deps.append(dep)
                            if state_digest(model.encoder) != encoder_digest:
                                raise AssertionError('Encoder changed during staged decoder-only training')
                            audit.update(teacher_frozen=True, decoder_unchanged_during_encoder=True,
                                encoder_unchanged_during_decoder=True,
                                encoder_selection='validation alignment', decoder_selection='validation performance')
                        else:
                            model.set_phase('supervised')
                            model, dep = stage(model, 'device_op_supervised_readout_pin', 'readout', cfg,
                                log_name=f'shared_pin/{name}/supervised_pin')
                            deps.append(dep)
                        if state_digest(model.gate) != gate_digest:
                            raise AssertionError('Disabled gate changed during base training')
                        if state_digest(op_model) != predictor_digest:
                            raise AssertionError('Frozen OP predictor changed during base training')
                        shared[name] = freeze(model)
                        dependencies[name] = deps
                        save(model, name, deps, cfg, shared_stage=True)
                        audit.update(base_state_digest=state_digest(model),
                            encoder_digest=state_digest(model.encoder), decoder_digest=state_digest(model.decoder),
                            predictor_frozen=True)
                        atomic_json(base_directory / 'base_audit_pin.json', audit)
                        # Validation is observable before gate fitting; test is deferred until it finishes.
                        with log_to(logs / f'seed_{seed}_pin' / 'shared_pin' / name / 'evaluate_val_pin.log'):
                            validation = engine.evaluate_model(ctx, model, 'val', options)
                            validation.update(circuit=circuit, granularity='pin')
                            atomic_json(base_directory / 'val_pin.json', validation)
                        return shared[name], name

                    for mode in models:
                        print(f'=== {circuit} seed={seed} model={mode} ===', flush=True)
                        cfg = effective_config_pin(config, mode, seed)
                        if op_pretrain_only:
                            name = op_predictor_name_pin(mode)
                            if name == 'op_predictor_pin':
                                op_model = predictor()
                            elif name == 'deepgen_op_predictor_pin':
                                op_model = deepgen_predictor()
                            else:
                                variant = LASD_OP_VARIANTS_PIN.get(mode, (None, None))[1]
                                op_model = device_predictor(mode == 'width_decoder_op_pin', lasd_variant=variant)
                            metadata = op_model._op_pretraining_metadata_pin
                            op_pretraining = dict(metadata,
                                checkpoint=str((ctx.output / 'shared_pin' / name / 'checkpoint_pin.pt').resolve()))
                            atomic_json(output / 'op_pretraining_pin.json', op_pretraining)
                            print(f'OP validation loss: {metadata["score"]:.8g}; checkpoint: {op_pretraining["checkpoint"]}', flush=True)
                            continue
                        seed_everything(seed, options['torch_threads'])
                        directory = ctx.output / mode
                        kind, deps = 'baseline', []
                        if (mode in ALL_GATE_MODELS_PIN and mode != 'device_op_gate_only_base_pin'
                                and 'device_op_predictor_pin' in shared):
                            # A previously built staged base can return without
                            # invoking device_predictor(); restore its cache too.
                            device_predictor()
                        if mode == 'xgboost_pin':
                            if campaign_mode:
                                from final_exam.multi_circuit.tree_pin import fit_xgboost_joint_pin as fit_xgboost_pin
                            else:
                                from final_exam.tree_pin import fit_xgboost_pin
                            with log_to(logs / f'seed_{seed}_pin' / mode / 'train_pin.log'):
                                model, cost = fit_xgboost_pin(ctx, cfg, options, seed, directory)
                            cost.update(stage_id=f'seed_{seed}_pin/xgboost_pin', seed=seed)
                            stages.append(cost)
                            deps = [cost['stage_id']]
                            atomic_json(directory / 'config_pin.json', cfg)
                            atomic_json(directory / 'preprocessing_pin.json', ctx.prep)
                            atomic_json(directory / 'manifest_pin.json', manifest)
                        elif mode in LASD_MOE_MODELS_PIN:
                            from final_exam.lasd_moe_diagnostics_pin import EncoderGradientNormsPin
                            kind = 'op_transfer'
                            op_variant = LASD_OP_VARIANTS_PIN.get(mode, (None, None))[1]
                            predictor_name = op_predictor_name_pin(mode)
                            op_model = device_predictor(False, lasd_variant=op_variant)
                            predictor_digest = state_digest(op_model)
                            deps = dependencies[predictor_name][:]
                            seed_everything(seed, options['torch_threads'])
                            model = LASDMoEModelPin(mode, cfg['model'], ctx.prep, op_model,
                                                   cfg['lasd_moe_pin']).to(device)
                            initial_encoder = state_digest(model.encoder)
                            initial_model = state_digest(model)
                            observer = EncoderGradientNormsPin(model)
                            model, dep = stage(model, mode, 'readout', cfg, gradient_observer=observer)
                            deps.append(dep)
                            if state_digest(op_model) != predictor_digest:
                                raise AssertionError('Frozen OP predictor changed during LASD-MoE training')
                            directory.mkdir(parents=True, exist_ok=True)
                            atomic_json(directory / 'lasd_moe_audit_pin.json', dict(
                                architecture=model.architecture_contract,
                                initial_encoder_digest=initial_encoder, initial_model_digest=initial_model,
                                predictor_digest=predictor_digest,
                                predictor_checkpoint=f'../shared_pin/{predictor_name}/checkpoint_pin.pt'))
                        elif mode in WIDTH_MODELS_PIN:
                            kind = 'op_transfer'
                            wide = mode == 'width_decoder_op_pin'
                            predictor_name = WIDTH_PREDICTOR_PIN if wide else 'device_op_predictor_pin'
                            op_model = device_predictor(wide)
                            predictor_digest = state_digest(op_model)
                            deps = dependencies[predictor_name][:]
                            seed_everything(seed, options['torch_threads'])
                            model = WidthDecoderModelPin(mode, cfg['model'], ctx.prep, op_model,
                                                         cfg['width_decoder_pin'],
                                                         cfg.get('low_rank_decoder_pin'),
                                                         cfg.get('shared_decoder_pin'),
                                                         cfg.get('lasd_pin')).to(device)
                            initial_encoder = state_digest(model.encoder)
                            model, dep = stage(model, mode, 'readout', cfg)
                            deps.append(dep)
                            if state_digest(op_model) != predictor_digest:
                                raise AssertionError('Frozen OP predictor changed during wide readout training')
                            directory.mkdir(parents=True, exist_ok=True)
                            atomic_json(directory / 'width_audit_pin.json', dict(
                                **model.architecture_contract, initial_encoder_digest=initial_encoder,
                                predictor_digest=predictor_digest,
                                predictor_checkpoint=f'../shared_pin/{predictor_name}/checkpoint_pin.pt',
                                decoder_parameters=sum(p.numel() for p in model.decoder.parameters())))
                        elif mode in ALL_STAGED_GATE_MODELS_PIN:
                            kind = 'op_transfer'
                            spec = staged_gate_spec_pin(mode)
                            base, base_name = staged_base(spec['base_training'] == 'distilled')
                            base_digest = state_digest(base)
                            deps = dependencies[base_name][:]
                            model = copy.deepcopy(base)
                            # A new gate version is initialized independently of preceding training.
                            # This pairs all-layer/fusion-only variants at identical gate weights.
                            if mode in VERSIONED_GATE_MODELS_PIN:
                                seed_everything(seed, options['torch_threads'])
                            if gate_version_pin(mode) in ('v2', 'v3', 'v4', 'v5', 'v6', 'v7'):
                                model.set_mode_pin(mode, gate_config=cfg.get('op_gate_pin'))
                            else:
                                model.set_mode_pin(mode)
                            phase = spec['final_phase']
                            model.set_phase(phase)
                            before = {key: state_digest(getattr(model, key))
                                      for key in ('predictor', 'encoder', 'decoder', 'gate')}
                            model, dep = stage(model, mode, 'gate', cfg,
                                checkpoint_extra=lambda m: dict(base_checkpoint=f'../../shared_pin/{base_name}/checkpoint_pin.pt',
                                    base_state_digest=base_digest, final_phase=phase,
                                    attention_scope=spec['attention_scope'],
                                    selection_objective='validation performance'))
                            deps.append(dep)
                            after = {key: state_digest(getattr(model, key))
                                     for key in ('predictor', 'encoder', 'decoder', 'gate')}
                            for key in ('predictor', 'encoder') + (('decoder',) if phase == 'gate_only' else ()):
                                if after[key] != before[key]:
                                    raise AssertionError(f'Frozen {key} changed during staged gate training')
                            if state_digest(base) != base_digest:
                                raise AssertionError('Shared ungated base changed while training a copied gate model')
                            directory.mkdir(parents=True, exist_ok=True)
                            audit = gate_contract_pin(mode)
                            audit.update(base_checkpoint=f'../shared_pin/{base_name}/checkpoint_pin.pt',
                                base_state_digest=base_digest, final_phase=phase,
                                predictor_frozen=True, encoder_frozen=True, decoder_frozen=phase == 'gate_only',
                                gate_was_disabled_during_base=True,
                                predictor_checkpoint='../shared_pin/device_op_predictor_pin/checkpoint_pin.pt',
                                teacher_checkpoint='../shared_pin/design_op_oracle_pin/checkpoint_pin.pt'
                                    if spec['base_training'] == 'distilled' else None,
                                op_embedding_dim=cfg['model']['dim'] if model.gate_version == 'v0' else None,
                                gate_input_dim=_gate_input_dim_pin(model),
                                gate_hidden_dim=cfg['model']['dim'], gate_heads=cfg['model']['heads'],
                                **{f'initial_{key}_digest': value for key, value in before.items()},
                                **{f'final_{key}_digest': value for key, value in after.items()})
                            audit.update(_gate_metadata_pin(model))
                            atomic_json(directory / 'op_gate_audit_pin.json', audit)
                        elif mode == 'device_op_cascade_pin' and versioned_gate_study:
                            # The supervised no-gate control IS the shared supervised base.
                            # Do not train a second, nominally equivalent baseline.
                            kind = 'op_transfer'
                            base, base_name = staged_base(False)
                            model = copy.deepcopy(base)
                            deps = dependencies[base_name][:]
                            directory.mkdir(parents=True, exist_ok=True)
                            atomic_json(directory / 'op_gate_audit_pin.json', dict(
                                **gate_contract_pin(mode), predictor_frozen=True,
                                reused_ungated_base=True,
                                base_checkpoint=f'../shared_pin/{base_name}/checkpoint_pin.pt',
                                base_state_digest=state_digest(base),
                                predictor_checkpoint='../shared_pin/device_op_predictor_pin/checkpoint_pin.pt'))
                        elif mode in GATE_MODELS_PIN:
                            kind = 'op_transfer'
                            needs_predictor = mode != 'device_op_gate_only_base_pin'
                            op_model = device_predictor() if needs_predictor else None
                            bank = shuffle_bank() if '_shuffle_' in mode else None
                            predictor_digest = state_digest(op_model) if op_model is not None else None
                            deps = dependencies['device_op_predictor_pin'][:] if needs_predictor else []
                            # Shared dependencies must not consume the paired downstream initialization RNG.
                            seed_everything(seed, options['torch_threads'])
                            model = DeviceOPGateModelPin(mode, cfg['model'], ctx.prep,
                                predictor=op_model, gate_config=cfg.get('op_gate_pin'), shuffle_bank=bank).to(device)
                            initial_state = state_digest(model.encoder)
                            initial_decoder = state_digest(model.decoder)
                            model, dep = stage(model, mode, 'readout', cfg, op=mode in REFERENCES_PIN)
                            deps.append(dep)
                            if op_model is not None and state_digest(op_model) != predictor_digest:
                                raise AssertionError('Frozen device OP predictor changed during downstream training')
                            directory.mkdir(parents=True, exist_ok=True)
                            audit = gate_contract_pin(mode)
                            audit.update(predictor_frozen=needs_predictor, predictor_digest=predictor_digest,
                                initial_encoder_digest=initial_state, initial_decoder_digest=initial_decoder,
                                op_embedding_dim=cfg['model']['dim'] if model.gate_version == 'v0' else None,
                                gate_input_dim=_gate_input_dim_pin(model),
                                gate_hidden_dim=cfg['model']['dim'], gate_heads=cfg['model']['heads'],
                                protected_edges='same net, self, external ports, non-MOS',
                                predictor_checkpoint='../shared_pin/device_op_predictor_pin/checkpoint_pin.pt'
                                    if needs_predictor else None)
                            audit.update(_gate_metadata_pin(model))
                            atomic_json(directory / 'op_gate_audit_pin.json', audit)
                        elif mode in REFERENCES_PIN:
                            model = teacher(mode == 'design_op_oracle_pin')
                            deps, kind = dependencies[mode], 'op_transfer'
                        elif mode in CASCADE_MODELS_PIN:
                            op_model = copy.deepcopy(predictor())
                            predictor_digest = state_digest(op_model)
                            kind = 'op_transfer'
                            deps = dependencies['op_predictor'][:]
                            if mode == 'predicted_op_pin':
                                seed_everything(seed, options['torch_threads'])
                                downstream = ReadoutModelPin(op_encoder_pin(cfg['model'], ctx.prep, use_design=True),
                                                          decoder_pin(cfg['model'], ctx.prep), source='design_op')
                                model = PredictedOPCascadePin(op_model, downstream).to(device)
                                model, dep = stage(model, mode, 'readout', cfg)
                                deps.append(dep)
                            else:
                                source = teacher(True)
                                teacher_digest = state_digest(source)
                                downstream = copy.deepcopy(source).requires_grad_(True)
                                cascade = PredictedOPCascadePin(op_model, downstream).to(device)
                                scale = engine.fit_scaler(ctx, source.encoder, options, 'design_op',
                                    input_filter=lambda batch: op_input_pin(batch, use_design=True))
                                sequential = mode == 'student_predicted_op_distill_pin'
                                pair_type = PredictedOPEncoderDistillationPin if sequential else PredictedOPDistillationPin
                                pair = pair_type(cascade, source, scale).to(device)
                                deps += dependencies['design_op_oracle_pin']
                                audit = dict(teacher_digest=teacher_digest, predictor_digest=predictor_digest,
                                             initialization='copy complete teacher encoder and decoder_pin',
                                             inference_requires_measured_op=False)
                                metadata = lambda m: dict(teacher_scaler=scale.state_dict(),
                                                           teacher_checkpoint='../../shared_pin/design_op_oracle_pin/checkpoint_pin.pt')
                                if sequential:
                                    before_decoder = state_digest(downstream.decoder)
                                    pair, dep = stage(pair, 'predicted_op_distill_encoder',
                                                      'predicted_op_distill_encoder', cfg, lambda m,b: m.objective(b),
                                                      op=True, log_name=mode+'/encoder', checkpoint_extra=metadata)
                                    deps.append(dep)
                                    if state_digest(downstream.decoder) != before_decoder:
                                        raise AssertionError('Decoder changed during encoder-only distillation')
                                    model = pair.student
                                    model.downstream.frozen = True
                                    freeze(model.downstream.encoder)
                                    before_encoder = state_digest(model.downstream.encoder)
                                    model.downstream.decoder.requires_grad_(True)
                                    model.zero_grad(set_to_none=True)
                                    model, dep = stage(model, 'predicted_op_distill_decoder',
                                                       'predicted_op_distill_decoder', cfg, log_name=mode+'/decoder_pin')
                                    deps.append(dep)
                                    if state_digest(model.downstream.encoder) != before_encoder:
                                        raise AssertionError('Encoder changed during decoder_pin-only training')
                                    audit.update(decoder_unchanged_during_encoder=True,
                                                 encoder_unchanged_during_decoder=True,
                                                 encoder_selection='validation alignment', decoder_selection='validation performance')
                                else:
                                    objective = lambda m,b: m.objective(b,
                                        alignment_weight=options['student_alignment_weight'],
                                        performance_weight=options['student_performance_weight'])
                                    pair, dep = stage(pair, mode, 'student_predicted_op', cfg, objective,
                                                       op=True, checkpoint_extra=metadata)
                                    model = pair.student
                                    deps.append(dep)
                                if state_digest(source) != teacher_digest:
                                    raise AssertionError('Frozen teacher changed')
                                directory.mkdir(parents=True, exist_ok=True)
                                audit.update(teacher_frozen=True, predictor_frozen=True)
                                atomic_json(directory / 'distillation_pin.json', audit)
                                atomic_torch_save(directory / 'alignment_scales_pin.pt', scale.state_dict())
                                del pair
                            if state_digest(model.predictor) != predictor_digest:
                                raise AssertionError('Frozen OP predictor changed')
                        else:
                            if mode == 'deepgen_op_pretrained_pin':
                                op_model = deepgen_predictor()
                                deps.extend(dependencies['deepgen_op_predictor_pin'])
                                seed_everything(seed, options['torch_threads'])
                                model = build_model_pin('deepgen_supervised_pin', cfg['model'], ctx.prep).to(device)
                                model.encoder = copy.deepcopy(op_model.encoder)
                                del op_model
                            else:
                                model = build_model_pin(mode, cfg['model'], ctx.prep,
                                                        lasd_moe_config=cfg.get('lasd_moe_pin')).to(device)
                            model, dep = stage(model, mode, 'readout', cfg)
                            deps.append(dep)
                        if mode != 'xgboost_pin':
                            save(model, mode, deps, cfg, kind)
                        with log_to(logs / f'seed_{seed}_pin' / mode / 'evaluate_pin.log'):
                            if campaign_mode:
                                prepare_model_pin(model, ctx, options, splits=(evaluation_split,))
                                report = evaluate_joint_pin(ctx, model, evaluation_split, options,
                                    measured_op=mode in REFERENCES_PIN, destination=directory)
                                report.update(granularity='pin', model=mode, seed=seed)
                                if mode in ACCFORMER_LASD_PIN:
                                    report['accformer_lasd_pin'] = model.architecture_contract
                                atomic_json(directory / f'{evaluation_split}_pin.json', report)
                            else:
                                prepare_model_pin(model, ctx, options, splits=('test',))
                                report = engine.evaluate_model(ctx, model, 'test', options, measured_op=mode in REFERENCES_PIN)
                                report.update(circuit=circuit, granularity='pin')
                                if mode in ACCFORMER_LASD_PIN:
                                    report['accformer_lasd_pin'] = model.architecture_contract
                                if mode in LASD_MOE_MODELS_PIN:
                                    from final_exam.lasd_moe_diagnostics_pin import export_lasd_moe_diagnostics_pin
                                    report['lasd_moe_pin'] = model.architecture_contract
                                    report['lasd_moe_diagnostics_pin'] = export_lasd_moe_diagnostics_pin(
                                        ctx, model, options, directory)
                                if mode in WIDTH_MODELS_PIN:
                                    report['width_decoder_pin'] = model.architecture_contract
                                    if any(key in config for key in ('low_rank_decoder_pin', 'shared_decoder_pin', 'lasd_pin')):
                                        from final_exam.benchmark_decoder_pin import benchmark_low_rank_pin
                                        benchmark = benchmark_low_rank_pin(ctx, model, options)
                                        report['low_rank_benchmark_pin'] = benchmark
                                        atomic_json(directory / 'benchmark_pin.json', benchmark)
                                    if mode in LASD_MODELS_PIN:
                                        from final_exam.lasd_diagnostics_pin import export_lasd_scores_pin
                                        report['lasd_diagnostics_pin'] = export_lasd_scores_pin(ctx, model, options, directory)
                                if mode == 'device_op_cascade_pin' and versioned_gate_study:
                                    report['ungated_base_checkpoint_pin'] = 'shared_pin/device_op_supervised_base_pin/checkpoint_pin.pt'
                                if mode in ALL_GATE_MODELS_PIN:
                                    report['op_gate_pin'] = {**gate_contract_pin(mode), **_gate_metadata_pin(model)}
                                    if mode in REFERENCES_PIN:
                                        report['oracle_gate_coverage_pin'] = oracle_gate_coverage_pin(
                                            ctx, model.predictor, 'test', options['batch_size'])
                                if mode in ALL_STAGED_GATE_MODELS_PIN:
                                    # Both test reports are produced only after final validation selection.
                                    # The ungated report is diagnostic and never selects a training checkpoint.
                                    base_report_key = base_name + '_test_report'
                                    if base_report_key not in shared:
                                        base_report = engine.evaluate_model(ctx, base, 'test', options)
                                        base_report.update(circuit=circuit, granularity='pin')
                                        shared[base_report_key] = base_report
                                        atomic_json(ctx.output / 'shared_pin' / base_name / 'test_pin.json', base_report)
                                    atomic_json(directory / 'gate_comparison_pin.json', dict(
                                        base_checkpoint=f'../shared_pin/{base_name}/checkpoint_pin.pt',
                                        base_family=staged_gate_spec_pin(mode)['base_training'],
                                        gate_version=gate_version_pin(mode),
                                        attention_scope=staged_gate_spec_pin(mode)['attention_scope'],
                                        final_phase=phase, base_test=shared[base_report_key], post_gate_test=report))
                                atomic_json(directory / 'test_pin.json', report)
                            print(json.dumps(report, allow_nan=False), flush=True)
                        results.append(dict(mode=mode, seed=seed, stage_ids=deps, report=report))
                        atomic_json(output / 'results_pin.json', results)
                        if not campaign_mode:
                            engine.export_summary(output, results, stages, artifact_suffix='_pin')
                        del model
                    shared.clear()
                    prediction_caches.clear()
                run['status'] = 'ready_to_export'
                atomic_json(output / 'run_pin.json', run)
                if not campaign_mode:
                    export_results_pin(output, finalizing=True)
                else:
                    atomic_json(output / 'stages_pin.json', stages)
                run.update(status='complete', elapsed_seconds=time.time()-run['started_unix'])
                atomic_json(output / 'run_pin.json', run)
                print(f'Completed. Reports: {output}' if campaign_mode else f'Completed. Excel: {output / "summary_pin.xlsx"}', flush=True)
            except BaseException:
                traceback.print_exc()
                run['status'] = 'failed_export' if run['status'] == 'ready_to_export' else 'failed'
                run['elapsed_seconds'] = time.time()-run['started_unix']
                atomic_json(output / 'run_pin.json', run)
                raise
    except BaseException:
        # Log acquisition itself can fail before entering the logged try block.
        if run['status'] in ('running', 'ready_to_export'):
            run['status'] = 'failed_export' if run['status'] == 'ready_to_export' else 'failed'
            run['elapsed_seconds'] = time.time()-run['started_unix']
            atomic_json(output / 'run_pin.json', run)
        raise
    result = dict(output=str(output), results=results, stages=stages)
    if op_pretraining is not None:
        result['op_pretraining'] = op_pretraining
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-models', action='store_true')
    parser.add_argument('--data')
    parser.add_argument('--config', default=str(ROOT / 'final_exam/configs/default_pin.json'))
    parser.add_argument('--output')
    parser.add_argument('--log-dir')
    parser.add_argument('--manifest')
    parser.add_argument('--models', nargs='+', choices=MODEL_NAMES_PIN)
    parser.add_argument('--seeds', nargs='+', type=int, default=[17, 29, 43])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume-from', help='Recover staged gate training from an old run into a new output')
    args = parser.parse_args(argv)
    if args.list_models:
        print('\n'.join(MODEL_NAMES_PIN))
        return
    if not args.data or not args.output:
        parser.error('--data and --output are required')
    run_experiment_pin(args.data, args.config, args.output, args.models, args.seeds, args.device,
                   log_dir=args.log_dir, manifest_path=args.manifest, smoke=args.smoke,
                   resume_from=args.resume_from)


if __name__ == '__main__':
    main()
