"""OP-only settings; no downstream performance architecture is consulted."""
from copy import deepcopy


def resolve_config(value, circuits, *, smoke=False):
    from device_jepa.model import ModelConfig
    from device_jepa.sampling import sampling_options
    from experiments.op_transfer.predictor_config import predictor_config
    from final_exam.lasd_moe_registry_pin import lasd_moe_settings_pin

    if not isinstance(value, dict):
        raise ValueError('OP test configuration must be an object')
    unknown = set(value) - {'op_predictor', 'dataset', 'normalization', 'op_test'}
    if unknown:
        raise ValueError(f'Unknown OP-test sections: {sorted(unknown)}')
    section = value.get('op_predictor', {})
    if not isinstance(section, dict) or set(section) - {'model', 'training'}:
        raise ValueError('op_predictor accepts model and training in this OP-only experiment')
    cfg = deepcopy(value)
    cfg['model'] = ModelConfig(cross_layers=3).to_dict()
    cfg = predictor_config(cfg, smoke=smoke)
    # Explicit OP settings override all defaults. Decoder settings are retained
    # for compatibility with ModelConfig but the OP head is a shared MLP.
    data = dict(split_ratios=[.8, .1, .1], split_seed=17,
                max_samples_per_circuit=None, sampling_seed=17)
    if not isinstance(cfg.get('dataset', {}), dict):
        raise ValueError('dataset must be an object')
    allowed = set(data) | {'train_circuits', 'ood_circuits', 'finetune_label_fraction'}
    if set(cfg.get('dataset', {})) - allowed:
        raise ValueError('Unknown OP dataset settings')
    data.update(cfg.get('dataset', {}))
    if data.get('ood_circuits'):
        raise ValueError('op_test compares ID prediction; held-out-circuit OOD is not enabled')
    if data.get('finetune_label_fraction', 1.) != 1.:
        raise ValueError('OP-only training uses all observed training OP labels')
    data.update(train_circuits=list(circuits), ood_circuits=[], finetune_label_fraction=1.)
    sampling_options(data)
    ratios = data['split_ratios']
    if (not isinstance(ratios, list) or len(ratios) != 3 or
            any(type(x) not in (float, int) or not 0 < x < 1 for x in ratios) or
            abs(sum(ratios) - 1.) > 1e-9):
        raise ValueError('split_ratios must contain three positive fractions summing to one')
    if type(data['split_seed']) is not int or data['split_seed'] < 0:
        raise ValueError('split_seed must be a nonnegative integer')
    cfg['dataset'] = data
    options = cfg.get('op_test', {})
    if not isinstance(options, dict) or set(options) - {'lasd', 'save_predictions'}:
        raise ValueError('op_test accepts lasd and save_predictions')
    if type(options.get('save_predictions', False)) is not bool:
        raise ValueError('op_test.save_predictions must be boolean')
    if not isinstance(options.get('lasd', {}), dict):
        raise ValueError('op_test.lasd must be an object')
    cfg['op_test'] = dict(save_predictions=options.get('save_predictions', False),
        lasd=lasd_moe_settings_pin({'aggregation_distance': 2, **options.get('lasd', {})}))
    return cfg
