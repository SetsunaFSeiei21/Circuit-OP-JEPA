"""One shared cohort, isolated search trials, fresh formal seeds and safe replay."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from final_exam.common.file_lock_pin import exclusive_lock_pin
from final_exam.multi_circuit.config_pin import atomic_pin, read_pin, digest_pin, with_selected_op_pin


def lean_storage_pin(record):
    # Missing policy means a legacy campaign: never silently prune old results.
    return record.get('storage', {}).get('mode') == 'lean'


def metadata_storage_pin(campaign, record):
    if not lean_storage_pin(record):
        return nullcontext()
    from final_exam.multi_circuit.artifacts_pin import shared_json_artifacts_pin
    return shared_json_artifacts_pin(campaign/'data_pin/artifacts_pin')


def canonical_path_pin(campaign):
    root = campaign/'data_pin'
    for name in ('data_pin.json', 'data_pin.json.gz'):
        if (root/name).is_file():
            return root/name
    raise FileNotFoundError(f'Prepared canonical dataset missing in {root}')


def finite_score_pin(score):
    return isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score)


def select_best_trial_pin(model, results, score_key, *, minimize=False):
    """Select only successful finite validation scores, retaining every trial record."""
    eligible = [row for row in results
                if row['status'] == 'complete' and finite_score_pin(row.get(score_key))]
    phase = 'OP' if score_key == 'op_val_loss' else 'downstream'
    if not eligible:
        raise RuntimeError(f'{model}: no successful {phase} trials with finite validation scores; '
                           'see trial status/logs and resume after resolving failures')
    eligible_ids = {row['trial'] for row in eligible}
    excluded = [row['trial'] for row in results if row['trial'] not in eligible_ids]
    if excluded:
        print(f'WARNING: {model} {phase} selection uses {len(eligible)}/{len(results)} trials; '
              f'excluded failed or invalid-score trials: {excluded}', flush=True)
    best = min(eligible, key=lambda row: (
        row[score_key] if minimize else -row[score_key], row['trial']))
    summary = dict(policy='best_successful_finite_validation', total_trials=len(results),
                   successful_trials=len(eligible), excluded_trial_ids=excluded)
    return best, summary


def compact_search_pin(campaign, model, plan):
    """Keep the deterministic validation leader; no test data or seed selection."""
    from final_exam.multi_circuit.retention_pin import compact_completed_task_pin
    completed = []
    for trial in plan['trials']:
        root = campaign/'search_pin'/model/trial['id']
        path = root/'status_pin.json'
        if not path.is_file():
            continue
        state = read_pin(path)
        score = state.get('macro_r2')
        if state.get('status') == 'complete' and finite_score_pin(score):
            completed.append((float(score), trial['id'], root))
    if not completed:
        return
    best = min(completed, key=lambda row: (-row[0], row[1]))[1]
    for _, trial, root in completed:
        compact_completed_task_pin(campaign, root, keep_final=(trial == best))


def compact_op_search_pin(campaign, model, plan):
    from final_exam.multi_circuit.retention_pin import compact_completed_op_task_pin
    completed = []
    for trial in plan['op_search']['trials']:
        root = campaign/'op_search_pin'/model/trial['id']
        path = root/'status_pin.json'
        if path.exists():
            state = read_pin(path)
            score = state.get('op_val_loss')
            if state.get('status') == 'complete' and finite_score_pin(score):
                completed.append((score, trial['id'], root))
    if completed:
        best = min(completed, key=lambda item: (item[0], item[1]))[1]
        for _, trial, root in completed:
            compact_completed_op_task_pin(campaign, root, keep_checkpoint=(trial == best))


def checkpoint_digest_pin(path):
    import hashlib
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


@contextmanager
def lock_pin(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock_pin(path, blocking=False) as acquired:
        if not acquired:
            raise RuntimeError(f'Task is already running: {path}') from None
        yield


def verify_snapshot_pin(campaign):
    record = read_pin(campaign/'campaign_pin.json')
    if digest_pin(read_pin(campaign/'plan_pin.json')) != record['plan_digest']:
        raise ValueError('Submitted grid/configuration plan changed; use a new campaign')
    import hashlib
    for name, expected in record['source_files'].items():
        path = campaign/'source_pin'/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Submitted source snapshot changed: {name}')
    return record


def verify_shared_pin(campaign):
    ready = read_pin(campaign/'data_pin/ready_pin.json')
    for name, expected in ready['artifact_digests'].items():
        if digest_pin(read_pin(campaign/'data_pin'/name)) != expected:
            raise ValueError(f'Shared split/normalization artifact changed: {name}')
    return ready


def prepare_pin(campaign):
    record = verify_snapshot_pin(campaign)
    root = campaign/'data_pin'
    with lock_pin(root/'prepare_pin.lock'), metadata_storage_pin(campaign, record):
        identity_value = {'protocol': record['protocol'], 'source': record['source_digest']}
        if record.get('single_search', False):
            identity_value['single_search'] = True
        identity = digest_pin(identity_value)
        ready = root/'ready_pin.json'
        if ready.is_file():
            if read_pin(ready)['identity'] != identity:
                raise ValueError('Prepared data identity changed')
            verify_shared_pin(campaign)
            return
        from device_jepa.data import load_dataset, build_manifest
        from final_exam.multi_circuit.summarize_pin import export_pin  # dependency preflight before long jobs
        from final_exam.multi_circuit.context_pin import MultiCircuitContextPin
        from final_exam.run_pin import validate_request_pin
        import torch
        torch.set_num_threads(1)
        plan = read_pin(campaign/'plan_pin.json')
        # Fail all bad architecture/settings before any long model job starts.
        for model, item in plan.items():
            op_trials = item.get('op_search', {}).get('trials', [])
            for trial in op_trials:
                validate_request_pin(trial['config'], [model], [record['protocol']['search_seed']],
                                     'cpu', record['smoke'], joint=not record.get('single_search', False),
                                     single_search=record.get('single_search', False))
            for trial in item['trials']:
                config = trial['config']
                if op_trials:
                    candidates = [with_selected_op_pin(model, trial, t['config']['op_predictor']) for t in op_trials]
                    config = next((c for c in candidates if c is not None), None)
                    if config is None:  # Conditional DeepGEN mismatch, recorded after OP selection.
                        continue
                validate_request_pin(config, [model], [record['protocol']['search_seed']],
                                     'cpu', record['smoke'], joint=not record.get('single_search', False),
                                     single_search=record.get('single_search', False))
        cfg = copy.deepcopy(next(iter(plan.values()))['config'])
        cfg['model']['max_devices'] = max(t['config']['model']['max_devices'] for v in plan.values() for t in v['trials'])
        atomic_pin(root/'import_config_pin.json', cfg)
        data_path = root/'data_pin.json'
        if record.get('canonical_data') and Path(record['canonical_data']).suffix == '.gz':
            data_path = root/'data_pin.json.gz'
        if lean_storage_pin(record):
            from final_exam.multi_circuit.data_cache_pin import ensure_canonical_data_pin
            data_path = ensure_canonical_data_pin(campaign, record, cfg)
        elif not data_path.is_file():
            temporary = root/('data_importing_pin.json.gz' if data_path.suffix == '.gz' else 'data_importing_pin.json')
            if record.get('canonical_data'):
                import shutil
                shutil.copyfile(record['canonical_data'], temporary)
            else:
                command = [sys.executable, '-u', '-m', 'device_jepa', 'import_analog_agent',
                    '--input', *[str(Path(record['raw_root'])/c) for c in cfg['dataset']['train_circuits']],
                    '--config', str(root/'import_config_pin.json'), '--output', str(temporary), '--max-table-rows', 'none']
                subprocess.run(command, check=True)
            temporary.replace(data_path)
        dataset = load_dataset(data_path, sampling_config=cfg['dataset'])
        if {row['circuit_id'] for row in dataset['samples']} != set(cfg['dataset']['train_circuits']):
            scope = 'single-search' if record.get('single_search', False) else 'joint'
            raise ValueError(f'Data must contain exactly the configured {scope} circuits')
        representatives = {row['circuit_id']: row for row in dataset['samples']}
        maximum_pins = max(len(row.get('ports', {})) + sum(len(d['terminals']) for d in row['devices'])
                           for row in representatives.values())
        for model, item in plan.items():
            if any(t['config']['model']['max_devices'] < maximum_pins for t in item['trials']):
                raise ValueError(f'{model}: max_devices must cover {maximum_pins} pins; no truncation')
        manifest = build_manifest(dataset, config=cfg['dataset'])
        for split in ('train', 'val', 'test'):
            ids = set(manifest[split])
            if {row['circuit_id'] for row in dataset['samples'] if row['sample_id'] in ids} != set(cfg['dataset']['train_circuits']):
                raise ValueError(f'Every circuit needs a nonempty {split} split')
        from experiments.op_transfer.resume import atomic_json
        atomic_json(root/'manifest_pin.json', manifest)
        ctx = MultiCircuitContextPin(dataset, manifest, cfg, 'cpu', {}, root)
        from device_jepa.comparison import regression_metrics
        eligibility = {}
        for circuit in cfg['dataset']['train_circuits']:
            eligibility[circuit] = {}
            for name, active in zip(ctx.prep['feature_spec']['metric_names'], ctx.metric_mask):
                values = [row.get('performance', {}).get(name) for row in ctx.rows['val'] if row['circuit_id'] == circuit]
                metric = regression_metrics(values, values)
                eligibility[circuit][name] = bool(active and metric['r2'] is not None)
            if not any(eligibility[circuit].values()):
                raise ValueError(f'No eligible validation R2 in {circuit}')
        atomic_pin(ready, dict(identity=identity, dataset_fingerprint=manifest['dataset_fingerprint'],
            artifact_digests={name: digest_pin(read_pin(root/name)) for name in
                ('manifest_pin.json','preprocessing_pin.json','pin_schema_pin.json')},
            validation_r2_eligibility=eligibility,
            split_counts={s: {c: sum(r['circuit_id'] == c for r in rows) for c in cfg['dataset']['train_circuits']}
                          for s, rows in ctx.rows.items()},
            normalization='train only, before expansion to pins', timestamp=time.time()))


def fit_task_pin(task_path):
    task = read_pin(task_path)
    campaign = Path(task['campaign'])
    record = verify_snapshot_pin(campaign)
    verify_shared_pin(campaign)
    if task.get('pretrained_op_checkpoint') and checkpoint_digest_pin(task['pretrained_op_checkpoint']) != task['pretrained_op_sha256']:
        raise ValueError('Selected OP checkpoint changed before downstream training')
    from final_exam.run_pin import run_experiment_pin
    with metadata_storage_pin(campaign, record):
        run_experiment_pin(canonical_path_pin(campaign), task['config'], task['output'],
            [task['model']], [task['seed']], record['device'], log_dir=task['logs'],
            manifest_path=campaign/'data_pin/manifest_pin.json', smoke=record['smoke'],
            resume_from=task['resume_from'], joint=not record.get('single_search', False),
            single_search=record.get('single_search', False), evaluation_split=task['split'],
            preprocessing_path=campaign/'data_pin/preprocessing_pin.json',
            compact_stage_checkpoints=lean_storage_pin(record),
            op_pretrain_only=task.get('op_pretrain_only', False),
            pretrained_op_checkpoint=task.get('pretrained_op_checkpoint'))


def run_task_pin(campaign, model, seed, config, root, split, *,
                 op_pretrain_only=False, pretrained_op_checkpoint=None):
    record = read_pin(campaign/'campaign_pin.json')
    ready = verify_shared_pin(campaign)
    identity_value = dict(config=config, seed=seed, model=model, split=split,
        source=record['source_digest'], cohort=digest_pin(ready), smoke=record['smoke'])
    if record.get('single_search', False):
        identity_value['single_search'] = True
    if op_pretrain_only:
        if split != 'val' or pretrained_op_checkpoint is not None:
            raise ValueError('OP search is validation-only and cannot inject an OP checkpoint')
        identity_value['task_kind'] = 'op_pretraining'
    if pretrained_op_checkpoint is not None:
        if split != 'val':
            raise ValueError('Formal seeds must retrain OP; search checkpoints cannot be injected')
        identity_value['pretrained_op_sha256'] = checkpoint_digest_pin(pretrained_op_checkpoint)
    identity = digest_pin(identity_value)
    status_path = root/'status_pin.json'
    with lock_pin(root/'task_pin.lock'):
        status = read_pin(status_path) if status_path.exists() else dict(identity=identity, attempts=[])
        if status['identity'] != identity:
            raise ValueError('Task config/cohort/code changed; use a new campaign')
        if status.get('status') == 'complete':
            if not Path(status['report']).is_file() or (not op_pretrain_only and not Path(status['predictions']).is_file()):
                raise ValueError('Completed task has missing artifacts')
            return status
        resume = None
        # Try the latest recoverable attempt, preserving all sources read-only.
        for attempt in reversed(status['attempts']):
            source = Path(attempt['output'])
            if all((source/f'{name}_pin.json').is_file() for name in ('run', 'config', 'preprocessing', 'cohort', 'manifest')):
                resume = str(source)
                break
        number = len(status['attempts']) + 1
        destination = root/f'attempt_{number:03d}_pin'
        output = destination/'training_pin'
        relative = root.relative_to(campaign)
        logs = Path(record['log_dir'])/relative/f'attempt_{number:03d}_pin'
        config_path = root/'config_pin.json'
        atomic_pin(config_path, config)
        task = dict(campaign=str(campaign), model=model, seed=seed, config=str(config_path),
            output=str(output), logs=str(logs), resume_from=resume, split=split)
        if op_pretrain_only:
            task['op_pretrain_only'] = True
        if pretrained_op_checkpoint is not None:
            task['pretrained_op_checkpoint'] = str(pretrained_op_checkpoint)
            task['pretrained_op_sha256'] = identity_value['pretrained_op_sha256']
        task_path = destination/'task_pin.json'
        atomic_pin(task_path, task)
        status['attempts'].append(dict(output=str(output), started_unix=time.time(), resume_from=resume))
        status.update(status='running', seed=seed, model=model, split=split)
        if op_pretrain_only:
            status['task_kind'] = 'op_pretraining'
        atomic_pin(status_path, status)
        logs.mkdir(parents=True, exist_ok=True)
        with (logs/'worker_pin.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', '-m', 'final_exam.multi_circuit.worker_pin',
                                     'fit', '--task', str(task_path)], stdout=log, stderr=subprocess.STDOUT)
        status['attempts'][-1].update(returncode=result.returncode, ended_unix=time.time())
        directory = output/f'seed_{seed}_pin'/model
        report_path = output/'op_pretraining_pin.json' if op_pretrain_only else directory/f'{split}_pin.json'
        if result.returncode == 0 and report_path.exists():
            report = read_pin(report_path)
            if op_pretrain_only:
                score = report.get('score')
                if not finite_score_pin(score):
                    status.update(status='failed', log=str(logs/'worker_pin.log'), error='Nonfinite OP validation loss')
                else:
                    status.update(status='complete', report=str(report_path), training_output=str(output),
                        op_val_loss=score, checkpoint=report['checkpoint'],
                        checkpoint_sha256=checkpoint_digest_pin(report['checkpoint']),
                        resolved_op_predictor=report['resolved_op_predictor'])
            elif split == 'val' and not finite_score_pin(report.get('macro_r2')):
                status.update(status='failed', log=str(logs/'worker_pin.log'),
                              error='Invalid or nonfinite validation macro R2')
            else:
                status.update(status='complete', report=str(report_path), predictions=str(directory/report['predictions_file']),
                              training_output=str(output), macro_r2=report['macro_r2'])
        else:
            status.update(status='failed', log=str(logs/'worker_pin.log'))
        atomic_pin(status_path, status)
        return status


def model_worker_pin(campaign, index, mode):
    record = verify_snapshot_pin(campaign)
    if not (campaign/'data_pin/ready_pin.json').is_file():
        raise ValueError('Shared data preparation is incomplete')
    model = record['models'][index]
    plan = read_pin(campaign/'plan_pin.json')[model]
    selected_path = campaign/'selected_pin'/f'{model}.json'
    with lock_pin(campaign/'locks_pin'/f'{model}.lock'):
        if selected_path.is_file():
            selected = read_pin(selected_path)
            if digest_pin(selected['config']) != selected['configuration_digest']:
                raise ValueError('Locked configuration was modified')
            if mode in ('all', 'search'):
                print(f'Reusing locked selection for {model}; search trials are not rerun', flush=True)
        if mode in ('all', 'search') and not selected_path.is_file():
            selected_op = None
            candidates = plan['trials']
            if 'op_search' in plan:
                op_path = campaign/'selected_op_pin'/f'{model}.json'
                if op_path.is_file():
                    selected_op = read_pin(op_path)
                    state = read_pin(campaign/'op_search_pin'/model/selected_op['trial']/'status_pin.json')
                    if (selected_op['source_digest'] != record['source_digest'] or
                            selected_op['op_predictor'] != state['resolved_op_predictor'] or
                            selected_op['checkpoint_sha256'] != state['checkpoint_sha256']):
                        raise ValueError('Locked OP configuration changed; start a new campaign')
                    print(f'Reusing locked OP selection for {model}; OP trials are not rerun', flush=True)
                else:
                    op_results = []
                    if lean_storage_pin(record):
                        compact_op_search_pin(campaign, model, plan)
                    for trial in plan['op_search']['trials']:
                        print(f'OP search {model} {trial["id"]}', flush=True)
                        state = run_task_pin(campaign, model, record['protocol']['search_seed'], trial['config'],
                            campaign/'op_search_pin'/model/trial['id'], 'val', op_pretrain_only=True)
                        op_results.append(dict(trial=trial['id'], parameters=trial['parameters'],
                            status=state['status'], op_val_loss=state.get('op_val_loss')))
                        atomic_pin(campaign/'op_search_pin'/model/'trials_pin.json', op_results)
                        if lean_storage_pin(record):
                            compact_op_search_pin(campaign, model, plan)
                    best_op, op_summary = select_best_trial_pin(model, op_results, 'op_val_loss', minimize=True)
                    state = read_pin(campaign/'op_search_pin'/model/best_op['trial']/'status_pin.json')
                    selected_op = dict(model=model, trial=best_op['trial'], op_predictor=state['resolved_op_predictor'],
                        validation_loss=best_op['op_val_loss'], selection='OP validation only; normalized field MSE',
                        search_seed=record['protocol']['search_seed'], checkpoint=state['checkpoint'],
                        checkpoint_sha256=state['checkpoint_sha256'], source_digest=record['source_digest'],
                        search_summary=op_summary)
                if (not Path(selected_op['checkpoint']).is_file() or
                        checkpoint_digest_pin(selected_op['checkpoint']) != selected_op['checkpoint_sha256']):
                    raise ValueError('Winning OP checkpoint missing or changed; cannot start downstream search')
                if not op_path.is_file():
                    atomic_pin(op_path, selected_op)
                candidates, conditional_skips = [], []
                for trial in plan['trials']:
                    config = with_selected_op_pin(model, trial, selected_op['op_predictor'])
                    if config is None:
                        conditional_skips.append(dict(trial=trial['id'], parameters=trial['parameters'],
                            reason='DeepGEN downstream encoder differs from selected pretrained encoder'))
                    else:
                        candidates.append({**trial, 'config': config})
                atomic_pin(campaign/'search_pin'/model/'conditional_skipped_pin.json', conditional_skips)
                if not candidates:
                    raise ValueError(f'{model}: no downstream grid candidate matches the selected OP encoder')
            results = []
            if lean_storage_pin(record):
                compact_search_pin(campaign, model, plan)
            for trial in candidates:
                print(f'Search {model} {trial["id"]}', flush=True)
                extra = {'pretrained_op_checkpoint': selected_op['checkpoint']} if selected_op else {}
                status = run_task_pin(campaign, model, record['protocol']['search_seed'], trial['config'],
                                      campaign/'search_pin'/model/trial['id'], 'val', **extra)
                results.append(dict(trial=trial['id'], parameters=trial['parameters'],
                                    status=status['status'], macro_r2=status.get('macro_r2')))
                atomic_pin(campaign/'search_pin'/model/'trials_pin.json', results)
                if lean_storage_pin(record):
                    compact_search_pin(campaign, model, plan)
            atomic_pin(campaign/'search_pin'/model/'trials_pin.json', results)
            best, search_summary = select_best_trial_pin(model, results, 'macro_r2')
            winning = next(t for t in candidates if t['id'] == best['trial'])
            selection = dict(model=model, config=winning['config'], trial=best['trial'],
                validation_macro_r2=best['macro_r2'], selection='validation only', search_seed=record['protocol']['search_seed'],
                source_digest=record['source_digest'], configuration_digest=digest_pin(winning['config']),
                search_summary=search_summary)
            if selected_op:
                selection['op_selection'] = dict(trial=selected_op['trial'], validation_loss=selected_op['validation_loss'],
                    config_path=str(campaign/'selected_op_pin'/f'{model}.json'),
                    formal_seed_policy='retrain OP and downstream from scratch per seed')
            if selected_path.is_file() and read_pin(selected_path) != selection:
                raise ValueError('Locked winning configuration changed; start a new campaign')
            atomic_pin(selected_path, selection)
        if mode == 'search':
            return
        if not selected_path.exists():
            if not record['fixed_config']:
                raise ValueError('Training needs a selected configuration or explicit --fixed-config')
            config = plan['config']
            atomic_pin(selected_path, dict(model=model, config=config, trial=None,
                selection='user fixed, no search', configuration_digest=digest_pin(config), source_digest=record['source_digest']))
        selected = read_pin(selected_path)
        if digest_pin(selected['config']) != selected['configuration_digest']:
            raise ValueError('Locked configuration was modified')
        failures = []
        for seed in record['protocol']['seeds']:
            print(f'Formal training {model} seed={seed}', flush=True)
            status = run_task_pin(campaign, model, seed, selected['config'],
                                 campaign/'training_pin'/f'seed_{seed}_pin'/model, 'test')
            if status['status'] != 'complete':
                failures.append(seed)
            elif lean_storage_pin(record):
                from final_exam.multi_circuit.retention_pin import compact_completed_task_pin
                compact_completed_task_pin(campaign, campaign/'training_pin'/f'seed_{seed}_pin'/model)
        if failures:
            raise RuntimeError(f'{model}: failed formal seeds {failures}; completed seeds are preserved')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'model', 'fit', 'summary'])
    parser.add_argument('--campaign', type=Path)
    parser.add_argument('--mode', choices=['all', 'search', 'train'], default='all')
    parser.add_argument('--index', type=int)
    parser.add_argument('--task', type=Path)
    args = parser.parse_args()
    if args.action == 'fit':
        fit_task_pin(args.task)
    elif args.action == 'prepare':
        prepare_pin(args.campaign)
    elif args.action == 'model':
        index = args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
        model_worker_pin(args.campaign, index, args.mode)
    else:
        from final_exam.multi_circuit.summarize_pin import export_pin
        export_pin(args.campaign)


if __name__ == '__main__':
    main()
