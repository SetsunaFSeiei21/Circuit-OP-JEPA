"""Real joint training, checkpoint replay, and completed-stage continuation."""
import json
import math

import pytest
import torch

from final_exam.multi_circuit.tests.test_joint_pin import (
    joint,
    test_joint_model_replay_two_topologies_and_search_boundary as check_joint_replay,
)
from final_exam.run_pin import load_checkpoint_pin


@pytest.mark.parametrize('name', ['multi_accformer_pin', 'multi_deepgen_supervised_pin'])
def test_layernorm_variants_train_replay_resume_and_evaluate(joint, name):
    _, config, root, run = joint
    # Exercise multiple replaced readout norms as well as the encoder norms.
    config['model']['decoder_layers'] = 3
    (root / 'input.json').write_text(json.dumps(config))
    check_joint_replay(joint, name)

    checkpoint = root / 'run_pin' / 'seed_17_pin' / name / 'checkpoint_pin.pt'
    model, metadata = load_checkpoint_pin(checkpoint)
    assert metadata['kind'] == 'baseline'
    assert metadata['mode'] == metadata['factory_name'] == name
    sources = json.loads((root / 'run_pin' / 'model_sources_pin.json').read_text())
    assert sources['models'][name]['normalization_variant_of'] == name.removeprefix('multi_')
    assert not any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                   for module in model.modules())
    assert not any('running_mean' in key or 'running_var' in key
                   or 'num_batches_tracked' in key for key in metadata['state_dict'])

    # A fresh formal run evaluates test, while the earlier search stayed on val.
    output, result = run([name], name='formal', split='test')
    report = result['results'][0]['report']
    assert report['split'] == 'test'
    assert math.isfinite(report['macro_r2'])
    assert set(report['per_circuit']) == {'synthetic_0', 'synthetic_1'}
    assert (output / 'seed_17_pin' / name / 'test_predictions_pin.npz').is_file()
    assert result['stages'][0]['optimizer_steps'] > 0
