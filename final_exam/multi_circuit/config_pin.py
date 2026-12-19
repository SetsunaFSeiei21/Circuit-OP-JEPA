"""Deterministic Cartesian grids and independent model defaults (stdlib only)."""
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
from final_exam.accformer_lasd_registry_pin import ACCFORMER_LASD_PIN
from final_exam.run_pin import (
    MODEL_NAMES_PIN, BASELINE_MODELS_PIN, MULTI_NORM_BASELINES_PIN,
    CASCADE_MODELS_PIN, ALL_GATE_MODELS_PIN, WIDTH_MODELS_PIN,
)
from final_exam.lasd_moe_registry_pin import (
    ATTENTION_TV_LAGS_PIN, GRAPH_LAYER_POWER_MODELS_PIN, GRAPH_LAYER_STE_MODEL_PIN,
    LASD_MOE_MODELS_PIN, LASD_OP_VARIANTS_PIN, lasd_moe_settings_pin,
)

BASELINES_PIN = BASELINE_MODELS_PIN
MULTI_MODEL_ALIASES_PIN = {
    'multi_accformer': 'multi_accformer_pin',
    'multi_deepgen_supervised': 'multi_deepgen_supervised_pin',
}
ROOT = Path(__file__).resolve().parent
OP_MODELS_PIN = frozenset(CASCADE_MODELS_PIN) | (frozenset(ALL_GATE_MODELS_PIN) -
    {'device_op_gate_only_base_pin'}) | frozenset(WIDTH_MODELS_PIN) | frozenset(LASD_MOE_MODELS_PIN) | {
        'deepgen_op_pretrained_pin'}
OP_TRAINING_DEFAULTS_PIN = dict(epochs=30, lr=1e-4, batch_size=32, weight_decay=1e-4,
    grad_clip=1., patience=10, progress_every=100, torch_threads=1)


def materialize_op_predictor_pin(config, model):
    """Freeze current defaults in new templates; remain usable without torch."""
    if model not in OP_MODELS_PIN:
        return config
    existing = config.setdefault('op_predictor', {})
    existing['model'] = {**copy.deepcopy(config['model']), **existing.get('model', {})}
    tr, transfer = config.get('training', {}), config.get('op_transfer', {})
    training = dict(OP_TRAINING_DEFAULTS_PIN)
    training.update({key: tr[key] for key in ('batch_size', 'weight_decay', 'grad_clip', 'torch_threads') if key in tr})
    training['lr'] = tr.get('decoder_lr', training['lr'])
    training.update({key: transfer[key] for key in training if key != 'epochs' and key in transfer})
    training['epochs'] = transfer.get('epochs', {}).get('op_predictor', training['epochs'])
    existing['training'] = {**training, **existing.get('training', {})}
    if model == 'width_decoder_op_pin':
        width = dict(n_experts=4, hidden_dim=config['model']['dim'], dropout=config['model']['dropout'])
        width.update(config.get('width_decoder_pin', {}))
        existing['width_decoder_pin'] = {**width, **existing.get('width_decoder_pin', {})}
    if model in LASD_OP_VARIANTS_PIN:
        defaults = {'aggregation_distance': 2, 'diagnostic_samples': 0}
        # Preserve older materialized settings; the new normalization-only OP
        # architecture has no Hyper-Connection module to configure.
        if LASD_OP_VARIANTS_PIN[model][1] != 'op_device_lasd_v_12':
            defaults['hyper_connection_streams'] = 4
        existing['lasd'] = lasd_moe_settings_pin({**defaults, **existing.get('lasd', {})})
    return config


def read_pin(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest_pin(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_pin(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def set_path_pin(config, path, value):
    target = config
    keys = path.split('.')
    for key in keys[:-1]:
        if key not in target or not isinstance(target[key], dict):
            raise ValueError(f'Unknown grid path: {path}')
        target = target[key]
    if keys[-1] not in target:
        raise ValueError(f'Unknown grid path: {path}')
    target[keys[-1]] = copy.deepcopy(value)


def allowed_grid_pin(model):
    if model in ACCFORMER_LASD_PIN:
        # ACCFormer's encoder depth sets the number of fused layers. The
        # additional graph/depth router uses ffn_dim but has no OP or PE stage.
        base, version = ACCFORMER_LASD_PIN[model]
        result = allowed_grid_pin(base) | {'model.ffn_dim', 'lasd_moe_pin.hidden_dim',
                                          'lasd_moe_pin.dropout', 'lasd_moe_pin.aggregation_distance'}
        if version == 3:
            result.add('lasd_moe_pin.hyper_connection_streams')
        return result
    # These variants change normalization only; keep precisely the same active
    # hyperparameters and absence of OP pretraining as their source baselines.
    model = MULTI_NORM_BASELINES_PIN.get(model, model)
    if model == 'xgboost_pin':
        return {'final_exam_pin.xgboost.' + k for k in ('num_boost_round', 'eta', 'max_depth',
            'min_child_weight', 'subsample', 'colsample_bytree', 'reg_lambda', 'reg_alpha', 'max_bin')}
    result = {'op_transfer.' + k for k in ('lr', 'weight_decay', 'batch_size', 'grad_clip')}
    arch = {'dropout', 'encoder_layers'}
    if model == 'mlp_pin':
        arch |= {'ffn_dim'}
    else:
        arch |= {'dim'}
        if model not in ('deepgen_supervised_pin', 'deepgen_op_pretrained_pin'):
            arch |= {'heads'}
        if model not in ('gat_pin', 'gtn_pin', 'accformer_pin', 'deepgen_supervised_pin', 'deepgen_op_pretrained_pin'):
            arch |= {'ffn_dim'}
        if model in ('accformer_pin', 'deepgen_supervised_pin', 'deepgen_op_pretrained_pin'):
            arch |= {'decoder_layers'}
        if model not in BASELINES_PIN or model == 'zerosim_supervised_pin':
            arch |= {'cross_layers', 'decoder_layers', 'decoder_ffn_dim', 'terminal_bias'}
    result |= {'model.' + k for k in arch}
    if model.startswith('width_decoder'):
        result |= {'width_decoder_pin.' + k for k in ('n_experts', 'hidden_dim', 'dropout')}
    if model.startswith('lasd_'):
        result |= {'lasd_moe_pin.' + k for k in ('hidden_dim', 'dropout')}
    if model in GRAPH_LAYER_POWER_MODELS_PIN or model in LASD_OP_VARIANTS_PIN:
        result.add('lasd_moe_pin.aggregation_distance')
    if model in OP_MODELS_PIN:
        op_arch = {'dim', 'encoder_layers', 'dropout'}
        if model != 'deepgen_op_pretrained_pin':
            op_arch |= {'heads', 'cross_layers', 'ffn_dim', 'terminal_bias'}
        if model == 'width_decoder_op_pin':
            op_arch |= {'decoder_layers', 'decoder_ffn_dim'}
            result |= {'op_predictor.width_decoder_pin.' + key
                       for key in ('n_experts', 'hidden_dim', 'dropout')}
        result |= {'op_predictor.model.' + key for key in op_arch}
        result |= {'op_predictor.training.' + key for key in
                   ('epochs', 'lr', 'batch_size', 'weight_decay', 'grad_clip', 'patience')}
        if model in LASD_OP_VARIANTS_PIN:
            result |= {'op_predictor.lasd.' + key for key in
                       ('aggregation_distance', 'hidden_dim', 'dropout')}
            if LASD_OP_VARIANTS_PIN[model][1] == 'op_device_lasd_v9':
                result.add('op_predictor.lasd.hyper_connection_streams')
    return result


def model_config_pin(model, config_dir, protocol):
    if model not in MODEL_NAMES_PIN or '_shuffle_' in model:
        raise ValueError(f'Unsupported joint model: {model}')
    source = Path(config_dir)/'models'/f'{model}.json'
    if not source.is_file():
        raise ValueError(f'Missing model config {source}; run --init-model {model} first')
    config = read_pin(source)
    config['dataset'] = copy.deepcopy(protocol['dataset'])
    config['normalization'] = copy.deepcopy(protocol['normalization'])
    config['final_exam_pin']['models'] = [model]
    if config['final_exam_pin'].get('model_overrides'):
        raise ValueError('Multi-circuit model files must set model directly, without hidden model_overrides')
    return config


def expand_grid_pin(model, config, space, *, defer_transfer_compatibility=False):
    if set(space) != {'grid'} or not isinstance(space['grid'], dict):
        raise ValueError('Search file must contain exactly a grid object')
    grid = space['grid']
    unknown = set(grid) - allowed_grid_pin(model)
    if unknown:
        raise ValueError(f'Inactive/unapproved search dimensions for {model}: {sorted(unknown)}')
    for key, values in grid.items():
        if not isinstance(values, list) or not values or len({digest_pin(v) for v in values}) != len(values):
            raise ValueError(f'Grid {key} needs distinct nonempty choices')
    trials, skipped = [], []
    # Older files can opt into the new grid namespace without being edited in
    # place. Materialize once, before applying any downstream trial overrides.
    config = copy.deepcopy(config)
    if any(path.startswith('op_predictor.') for path in grid):
        materialize_op_predictor_pin(config, model)
    for values in itertools.product(*grid.values()):
        cfg = copy.deepcopy(config)
        params = dict(zip(grid, values))
        for path, value in params.items():
            set_path_pin(cfg, path, value)
        if model in ACCFORMER_LASD_PIN:
            lasd_moe_settings_pin(cfg.get('lasd_moe_pin'))
        m = cfg['model']
        if any(type(m[k]) is not int or m[k] < 1 for k in ('dim', 'heads', 'cross_layers', 'encoder_layers')):
            raise ValueError('Dimensions, heads and depths must be positive integers')
        if m['dim'] < 2 or m['dim'] % m['heads'] or not 0 < m['cross_layers'] < m['encoder_layers']:
            skipped.append({'parameters': params, 'reason': 'head divisibility or PE/encoder depth'})
            continue
        if model in OP_MODELS_PIN:
            op_model = {**m, **cfg.get('op_predictor', {}).get('model', {})}
            if any(type(op_model[k]) is not int or op_model[k] < 1
                   for k in ('dim', 'heads', 'cross_layers', 'encoder_layers')):
                raise ValueError('OP dimensions, heads and depths must be positive integers')
            if (op_model['dim'] < 2 or op_model['dim'] % op_model['heads'] or
                    not 0 < op_model['cross_layers'] < op_model['encoder_layers']):
                skipped.append({'parameters': params, 'reason': 'OP head divisibility or PE/encoder depth'})
                continue
            if model == 'deepgen_op_pretrained_pin' and not defer_transfer_compatibility and any(
                    op_model[k] != m[k] for k in ('dim', 'encoder_layers', 'dropout', 'max_devices')):
                skipped.append({'parameters': params, 'reason':
                    'DeepGEN transfers its encoder: OP and downstream encoder settings must match'})
                continue
        trials.append({'id': 'trial_' + digest_pin(params)[:12] + '_pin', 'parameters': params, 'config': cfg})
    if not trials:
        raise ValueError(f'No valid grid combinations for {model}')
    return trials, skipped


TRANSFER_KEYS_PIN = ('dim', 'encoder_layers', 'dropout', 'max_devices')


def with_selected_op_pin(model, trial, selected_op):
    """Install a locked OP config; never overwrite explicit downstream choices."""
    cfg = copy.deepcopy(trial['config'])
    cfg['op_predictor'] = copy.deepcopy(selected_op)
    if model == 'deepgen_op_pretrained_pin':
        for key in TRANSFER_KEYS_PIN:
            if 'model.' + key not in trial['parameters']:
                cfg['model'][key] = selected_op['model'][key]
        if any(cfg['model'][key] != selected_op['model'][key] for key in TRANSFER_KEYS_PIN):
            return None
    return cfg


def expand_staged_grid_pin(model, config, space):
    """New campaigns: OP-validation search, then conditional performance search.

    Legacy flat op_predictor.* choices are accepted, but are searched only in
    the OP stage. Saved legacy plans remain untouched by the worker.
    """
    if (not isinstance(space, dict) or set(space) - {'grid', 'op_grid'}
            or 'grid' not in space or not isinstance(space['grid'], dict)
            or not isinstance(space.get('op_grid', {}), dict)):
        raise ValueError('Search file needs grid and optional op_grid objects')
    downstream = {k: v for k, v in space['grid'].items() if not k.startswith('op_predictor.')}
    op_grid = {k: v for k, v in space['grid'].items() if k.startswith('op_predictor.')}
    for key, values in space.get('op_grid', {}).items():
        if not key.startswith('op_predictor.'):
            raise ValueError('op_grid accepts only op_predictor.* paths')
        if key in op_grid:
            raise ValueError(f'Duplicate OP grid path in grid and op_grid: {key}')
        op_grid[key] = values
    if model not in OP_MODELS_PIN:
        if op_grid:
            raise ValueError(f'{model} has no OP pretraining stage')
        trials, skipped = expand_grid_pin(model, config, {'grid': downstream})
        return dict(config=config, trials=trials, skipped=skipped)
    config = materialize_op_predictor_pin(copy.deepcopy(config), model)
    if model in GRAPH_LAYER_POWER_MODELS_PIN or model in LASD_OP_VARIANTS_PIN:
        config.setdefault('lasd_moe_pin', {}).setdefault('aggregation_distance', 2)
    # DeepGEN transfers the encoder: evaluate each OP candidate with that same
    # architecture, then condition downstream candidates on the selected one.
    op_expansion = dict(op_grid)
    if model == 'deepgen_op_pretrained_pin':
        unknown = set(op_grid) - allowed_grid_pin(model)
        if unknown:
            raise ValueError(f'Inactive/unapproved OP search dimensions: {sorted(unknown)}')
        for key, values in op_grid.items():
            if not isinstance(values, list) or not values or len({digest_pin(v) for v in values}) != len(values):
                raise ValueError(f'Grid {key} needs distinct nonempty choices')
        op_trials, op_skipped = [], []
        for values in itertools.product(*op_grid.values()):
            cfg = copy.deepcopy(config)
            params = dict(zip(op_grid, values))
            for key, value in params.items():
                set_path_pin(cfg, key, value)
            for key in TRANSFER_KEYS_PIN:
                cfg['model'][key] = cfg['op_predictor']['model'][key]
            try:
                valid, skipped = expand_grid_pin(model, cfg, {'grid': {}})
            except ValueError as exc:
                if str(exc).startswith('No valid grid combinations'):
                    op_skipped.append(dict(parameters=params, reason='OP head divisibility or PE/encoder depth'))
                    continue
                raise
            op_trials.append(dict(id='trial_' + digest_pin(params)[:12] + '_pin', parameters=params, config=valid[0]['config']))
        if not op_trials:
            raise ValueError(f'No valid OP grid combinations for {model}')
    else:
        op_trials, op_skipped = expand_grid_pin(model, config, {'grid': op_expansion})
    trials, skipped = expand_grid_pin(model, config, {'grid': downstream}, defer_transfer_compatibility=True)
    return dict(config=config, trials=trials, skipped=skipped, op_search=dict(
        version=1, selection='op_validation_normalized_field_mse', direction='minimize',
        trials=op_trials, skipped=op_skipped))


def init_model_pin(model, config_dir):
    if model not in MODEL_NAMES_PIN or '_shuffle_' in model:
        raise ValueError('Choose a registered, non-shuffle pin model')
    cfg = read_pin(ROOT/'configs_pin'/'template_pin.json')
    cfg['final_exam_pin']['models'] = [model]
    materialize_op_predictor_pin(cfg, model)
    if model in ACCFORMER_LASD_PIN:
        cfg['model']['cross_layers'] = 1  # Unused ACCFormer compatibility field.
        cfg['lasd_moe_pin']['aggregation_distance'] = 2
        if ACCFORMER_LASD_PIN[model][1] != 3:
            cfg['lasd_moe_pin'].pop('hyper_connection_streams', None)
    if model in GRAPH_LAYER_POWER_MODELS_PIN or model in LASD_OP_VARIANTS_PIN:
        cfg['lasd_moe_pin']['aggregation_distance'] = 2
    if model in ('lasd_graph_layer_headwise_detach_pin_v_12',
                 'lasd_graph_layer_headwise_detach_pin_v_13'):
        cfg['lasd_moe_pin'].pop('hyper_connection_streams', None)
    path = Path(config_dir)/'models'/f'{model}.json'
    gridpath = Path(config_dir)/'search_spaces'/f'{model}.json'
    if path.exists() or gridpath.exists():
        raise ValueError('Refusing to overwrite existing model/search configuration')
    atomic_pin(path, cfg)
    if model in ACCFORMER_LASD_PIN:
        space = {'grid': {'model.dim': [64, 128], 'lasd_moe_pin.aggregation_distance': [1, 2, 3]}}
    elif model in ATTENTION_TV_LAGS_PIN or model == GRAPH_LAYER_STE_MODEL_PIN:
        space = {'op_grid': {'op_predictor.training.lr': [0.0001, 0.0003],
                             'op_predictor.lasd.aggregation_distance': [1, 2]},
                 'grid': {'model.dim': [64, 128], 'lasd_moe_pin.aggregation_distance': [1, 2, 3]}}
    elif model == 'xgboost_pin':
        space = {'grid': {'final_exam_pin.xgboost.eta': [0.03, 0.1]}}
    else:
        space = {'grid': {'op_transfer.lr': [0.0001, 0.0003]}}
    atomic_pin(gridpath, space)
    return path, gridpath
