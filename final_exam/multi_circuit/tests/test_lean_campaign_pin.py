"""Space-saving campaigns preserve selection, predictions and interrupted recovery."""
import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from device_jepa.training import state_digest
from experiments.op_transfer import engine
from final_exam.multi_circuit.config_pin import atomic_pin, read_pin
from final_exam.multi_circuit.tests.test_campaign_pin import campaign_fixture
from final_exam.multi_circuit.tests.test_joint_pin import joint
from final_exam.multi_circuit.worker_pin import prepare_pin, model_worker_pin, canonical_path_pin
from final_exam.multi_circuit.summarize_pin import export_pin
from final_exam.run_pin import run_experiment_pin, load_checkpoint_pin


def fixture(joint, name, lean):
    campaign, record = campaign_fixture(joint)
    target = campaign.with_name(name)
    campaign.rename(target)
    record['protocol']['seeds'] = [17, 29]
    record['log_dir'] = str(target.parent / (name + '_logs_pin'))
    record['storage'] = dict(mode='lean' if lean else 'full',
                             data_cache_root=str(target.parent / 'cache_pin'))
    atomic_pin(target/'campaign_pin.json', record)
    return target


def states(campaign, split):
    root = campaign / ('search_pin' if split == 'val' else 'training_pin')
    return [read_pin(p) for p in sorted(root.glob('*/*/status_pin.json'))]


def unique_bytes(root):
    seen, total = set(), 0
    for path in root.rglob('*'):
        if path.is_file():
            info = path.stat()
            key = (info.st_dev, info.st_ino)
            if key not in seen:
                seen.add(key)
                total += info.st_size
    return total


def test_lean_search_formal_replay_and_full_numerical_equivalence(joint):
    full = fixture(joint, 'full_pin', False)
    lean = fixture(joint, 'lean_pin', True)
    for campaign in (full, lean):
        prepare_pin(campaign)
        model_worker_pin(campaign, 0, 'all')
        export_pin(campaign)
    assert canonical_path_pin(lean).name == 'data_pin.json.gz'
    assert canonical_path_pin(full).name == 'data_pin.json'
    assert read_pin(full/'selected_pin/mlp_pin.json')['trial'] == read_pin(lean/'selected_pin/mlp_pin.json')['trial']
    search_states = states(lean, 'val')
    assert len(search_states) == 2 and all(s['status'] == 'complete' for s in search_states)
    assert sum(s['retention']['final_checkpoint_retained'] for s in search_states) == 1
    assert len(list((lean/'search_pin').rglob('checkpoint_pin.pt'))) == 1
    assert len(list((lean/'training_pin').rglob('checkpoint_pin.pt'))) == 2
    assert not list(lean.rglob('best_pin.pt'))
    assert not list(lean.rglob('last_pin.pt'))
    for split in ('val', 'test'):
        full_states, lean_states = states(full, split), states(lean, split)
        assert len(full_states) == len(lean_states)
        for a, b in zip(full_states, lean_states):
            assert a['macro_r2'] == b['macro_r2']
            with np.load(a['predictions']) as x, np.load(b['predictions']) as y:
                for key in x.files:
                    np.testing.assert_array_equal(x[key], y[key])
            assert os.path.samefile(lean/'data_pin/preprocessing_pin.json',
                                    Path(b['training_output'])/'preprocessing_pin.json')
            if split == 'test':
                filename = f'seed_{a["seed"]}_pin/mlp_pin/checkpoint_pin.pt'
                ma, _ = load_checkpoint_pin(Path(a['training_output'])/filename)
                mb, _ = load_checkpoint_pin(Path(b['training_output'])/filename)
                assert state_digest(ma) == state_digest(mb)
    assert unique_bytes(lean) < unique_bytes(full)
    # Finished tasks remain idempotent even after loser/stage checkpoints vanish.
    with patch('final_exam.multi_circuit.worker_pin.subprocess.run', side_effect=AssertionError('retrained complete task')):
        prepare_pin(lean)
        model_worker_pin(lean, 0, 'all')
    summary = export_pin(lean)
    assert all(row['completed_seeds'] == 2 for row in summary['PooledTest'])


def test_two_lean_campaigns_share_compressed_data_and_ignore_downstream_lr(joint):
    first = fixture(joint, 'one_pin', True)
    second = fixture(joint, 'two_pin', True)
    prepare_pin(first)
    prepare_pin(second)
    assert os.path.samefile(canonical_path_pin(first), canonical_path_pin(second))
    assert read_pin(first/'data_pin/manifest_pin.json') == read_pin(second/'data_pin/manifest_pin.json')


def test_interrupted_lean_stage_keeps_last_then_matches_uninterrupted(joint):
    _, cfg, root, _ = joint
    cfg = copy.deepcopy(cfg)
    cfg['op_transfer']['epochs'].update(readout=3, student_predicted_op=3,
        predicted_op_distill_encoder=1, predicted_op_distill_decoder=2)
    cfg['op_transfer']['patience'] = 0
    config = root/'lean_config.json'
    config.write_text(json.dumps(cfg))
    def run(name, resume=None):
        out = root/(name+'_pin')
        result = run_experiment_pin(root/'data.json', config, out, ['mlp_pin'], [17], 'cpu',
            joint=True, evaluation_split='val', resume_from=resume, compact_stage_checkpoints=True)
        return out, result
    reference, _ = run('reference')
    original = engine.fit_stage
    def interrupt(ctx, model, *args, **kwargs):
        def before(_):
            before.count += 1
            if before.count == 2:
                raise RuntimeError('simulated outage')
        before.count = 0
        return original(ctx, model, *args, **kwargs, before_epoch=before)
    with patch.object(engine, 'fit_stage', side_effect=interrupt):
        with pytest.raises(RuntimeError, match='simulated outage'):
            run('interrupted')
    interrupted = root/'interrupted_pin'
    assert list(interrupted.rglob('last_pin.pt'))
    resumed, result = run('resumed', interrupted)
    assert result['stages'][0]['resume']['optimizer_state_restored']
    assert result['stages'][0]['resume']['restored_epoch'] == 1
    assert not list(resumed.rglob('last_pin.pt'))
    a, _ = load_checkpoint_pin(reference/'seed_17_pin/mlp_pin/checkpoint_pin.pt')
    b, _ = load_checkpoint_pin(resumed/'seed_17_pin/mlp_pin/checkpoint_pin.pt')
    assert state_digest(a) == state_digest(b)


def test_new_launcher_defaults_to_lean_without_torch_imports():
    import subprocess
    result = subprocess.run(['python', '-S', 'final_exam/multi_circuit/launch_pin.py',
        '--models', 'mlp_pin', '--dry-run'], text=True, capture_output=True, check=True)
    assert '"mode": "lean"' in result.stdout
    assert '"search_checkpoints": "best"' in result.stdout


def test_full_campaign_accepts_compressed_canonical_input(joint):
    from device_jepa.cli import _write
    data, _, root, _ = joint
    campaign = fixture(joint, 'full_gzip_pin', False)
    source = root/'supplied.json.gz'
    _write(source, data)
    record = read_pin(campaign/'campaign_pin.json')
    record['canonical_data'] = str(source)
    atomic_pin(campaign/'campaign_pin.json', record)
    prepare_pin(campaign)
    assert canonical_path_pin(campaign).name == 'data_pin.json.gz'
    assert (campaign/'data_pin/ready_pin.json').is_file()
