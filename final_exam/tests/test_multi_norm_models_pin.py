"""LayerNorm variants preserve native models and remove cross-sample statistics."""
import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from device_jepa.baselines import fit_pin_vocabulary
from device_jepa.data import build_manifest, fit_preprocessor, synthetic_dataset
from final_exam.data_pin import make_preprocessing_pin
from final_exam.models.common import MaskedBatchNorm
from final_exam.models.models_pin import build_model_pin
from final_exam.models.multi_norm_pin import MaskedLayerNormPin
from final_exam.tests.test_models_pin import make_pin_batch, pad_pin


PAIRS = [('accformer_pin', 'multi_accformer_pin'),
         ('deepgen_supervised_pin', 'multi_deepgen_supervised_pin')]


@pytest.fixture(scope='module')
def inputs():
    torch.set_num_threads(1)
    data = synthetic_dataset(10)
    manifest = build_manifest(data, 'synthetic_4')
    device_prep = fit_preprocessor(data, manifest, True)
    pin_vocab = fit_pin_vocabulary(data, manifest, device_prep['input_contract_version'])
    train = [row for row in data['samples'] if row['sample_id'] in manifest['train']]
    prep = make_preprocessing_pin(device_prep, train)
    circuits = sorted({row['circuit_id'] for row in train})[:3]
    rows = [next(row for row in train if row['circuit_id'] == circuit) for circuit in circuits]
    cfg = dict(dim=16, heads=4, encoder_layers=3, cross_layers=2, ffn_dim=40,
        decoder_layers=3, decoder_ffn_dim=48, dropout=0., max_devices=200, terminal_bias=True)
    return dict(prep=prep, config=cfg,
        batch=make_pin_batch(rows, device_prep, pin_vocab),
        single=make_pin_batch(rows[:1], device_prep, pin_vocab))


@pytest.mark.parametrize('base_name,new_name', PAIRS)
@pytest.mark.parametrize('decoder_layers', [1, 3])
def test_only_batchnorm_modules_and_their_running_buffers_change(inputs, base_name, new_name, decoder_layers):
    cfg = {**inputs['config'], 'decoder_layers': decoder_layers}
    torch.manual_seed(43)
    base = build_model_pin(base_name, cfg, inputs['prep'])
    base_rng = torch.get_rng_state().clone()
    torch.manual_seed(43)
    new = build_model_pin(new_name, cfg, inputs['prep'])
    torch.testing.assert_close(torch.get_rng_state(), base_rng, rtol=0, atol=0)

    old_modules, new_modules = dict(base.named_modules()), dict(new.named_modules())
    assert old_modules.keys() == new_modules.keys(), 'native module positions must be preserved'
    old_bn = {path for path, module in old_modules.items() if isinstance(module, MaskedBatchNorm)}
    new_ln = {path for path, module in new_modules.items() if isinstance(module, MaskedLayerNormPin)}
    assert old_bn and old_bn == new_ln
    assert not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in new.modules())
    for path, module in old_modules.items():
        replacement = new_modules[path]
        if path in old_bn:
            assert replacement.normalized_shape == (module.num_features,)
            assert replacement.eps == module.eps
        elif path in ('encoder', 'decoder'):
            assert isinstance(replacement, type(module)), 'new adapters must inherit the native family'
        else:
            assert type(replacement) is type(module), path
        if isinstance(module, nn.Dropout):
            assert replacement.p == module.p
        if isinstance(module, nn.LayerNorm):
            assert replacement.normalized_shape == module.normalized_shape
            assert replacement.eps == module.eps

    old_state, new_state = base.state_dict(), new.state_dict()
    removed = {f'{path}.{key}' for path in old_bn
               for key in ('running_mean', 'running_var', 'num_batches_tracked')}
    assert set(old_state) - set(new_state) == removed
    assert not set(new_state) - set(old_state)
    assert dict(base.named_parameters()).keys() == dict(new.named_parameters()).keys()
    for key, value in new_state.items():
        torch.testing.assert_close(value, old_state[key], rtol=0, atol=0, msg=key)
    assert sum(parameter.numel() for parameter in base.parameters()) == sum(
        parameter.numel() for parameter in new.parameters())
    assert len(new.encoder.layers) == cfg['encoder_layers']
    if base_name == 'deepgen_supervised_pin':
        assert len(new.decoder.pool) == len(base.decoder.pool) == 3
        assert tuple(new.decoder.query.shape) == (1, 16, 16)
        assert sum(isinstance(module, nn.Linear) for module in new.decoder.output) == decoder_layers
        assert isinstance(new.encoder.layers[0].norm, nn.LayerNorm)
        assert not isinstance(new.encoder.layers[0].norm, MaskedLayerNormPin)
    else:
        assert len(new.decoder.layers) == len(base.decoder.layers) == decoder_layers
        assert new.decoder.metric_queries.shape == base.decoder.metric_queries.shape


@pytest.mark.parametrize('shape', [(4, 8), (3, 5, 8)])
def test_masked_layernorm_matches_feature_axis_normalization_and_has_no_running_statistics(shape):
    torch.manual_seed(29)
    norm = MaskedLayerNormPin(shape[-1], eps=3e-4)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(.5, 1.5, shape[-1]))
        norm.bias.copy_(torch.linspace(-.3, .2, shape[-1]))
    values = torch.randn(shape, dtype=torch.float32)
    expected = F.layer_norm(values, (shape[-1],), norm.weight, norm.bias, norm.eps)
    norm.train()
    torch.testing.assert_close(norm(values), expected, atol=0, rtol=0)
    norm.eval()
    torch.testing.assert_close(norm(values), expected, atol=0, rtol=0)
    assert not list(norm.named_buffers())

    valid = torch.ones(shape[:-1], dtype=torch.bool)
    valid.reshape(-1)[::3] = False
    poisoned = values.clone()
    poisoned[~valid] = float('nan')
    poisoned.requires_grad_()
    output = norm(poisoned, valid)
    assert torch.isfinite(output).all()
    assert torch.equal(output[~valid], torch.zeros_like(output[~valid]))
    torch.testing.assert_close(output[valid], expected[valid], atol=0, rtol=0)
    output.square().sum().backward()
    assert torch.isfinite(poisoned.grad).all()
    assert torch.equal(poisoned.grad[~valid], torch.zeros_like(poisoned.grad[~valid]))
    assert poisoned.grad[valid].abs().sum() > 0
    empty = norm(values, torch.zeros_like(valid))
    assert torch.equal(empty, torch.zeros_like(values))


@pytest.mark.parametrize('base_name,new_name', PAIRS)
def test_predictions_do_not_depend_on_batch_companions_padding_or_train_eval_mode(inputs, base_name, new_name):
    torch.manual_seed(17)
    model = build_model_pin(new_name, inputs['config'], inputs['prep'])
    batch = inputs['batch']
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        model.train()
        together = model(batch)
        alone = model(inputs['single'])
        padded = model(pad_pin(batch, 17))
        unrelated = copy.deepcopy(batch)
        unrelated['parameters'][1:] = -100 * unrelated['parameters'][1:] + 300
        changed_companion = model(unrelated)
        model.eval()
        evaluated = model(batch)
    assert torch.isfinite(together).all()
    torch.testing.assert_close(together[:1], alone, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(together[:1], changed_companion[:1], atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(together, padded, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(together, evaluated, atol=3e-6, rtol=3e-6)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0, msg=key)


@pytest.mark.parametrize('base_name,new_name', PAIRS)
def test_pin_design_gradients_are_finite_and_checkpoint_roundtrip_is_exact(inputs, tmp_path, base_name, new_name):
    torch.manual_seed(29)
    model = build_model_pin(new_name, inputs['config'], inputs['prep']).train()
    batch = dict(inputs['batch'])
    batch['parameters'] = batch['parameters'].clone().requires_grad_()
    prediction = model(batch)
    assert prediction.shape == (len(batch['device_mask']), len(inputs['prep']['feature_spec']['metric_names']))
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert torch.isfinite(batch['parameters'].grad).all()
    assert batch['parameters'].grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        expected = model(batch)
    checkpoint = tmp_path / f'{new_name}.pt'
    torch.save(dict(model_name=new_name, config=inputs['config'], preprocessing=inputs['prep'],
                    state_dict=model.state_dict()), checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored = build_model_pin(saved['model_name'], saved['config'], saved['preprocessing']).eval()
    restored.load_state_dict(saved['state_dict'], strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(batch), expected, atol=0, rtol=0)
    assert not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in restored.modules())
