"""One circuit job: prepare, serial model searches/formal seeds, then reports."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

from final_exam.multi_circuit.config_pin import atomic_pin
from final_exam.multi_circuit.worker_pin import lock_pin, model_worker_pin, prepare_pin
from final_exam.single_circuit_search.launch_pin import verify_campaign_pin


def run_circuit_pin(campaign, index, mode='all'):
    campaign = Path(campaign).resolve()
    record = verify_campaign_pin(campaign)
    if mode not in ('all', 'search', 'train'):
        raise ValueError('Unknown execution mode')
    if type(index) is not int or not 0 <= index < len(record['circuits']):
        raise ValueError('Circuit array index is outside the saved campaign')
    circuit = record['circuits'][index]
    child = campaign / record['children'][circuit]
    status_path = child / 'status_pin.json'
    with lock_pin(child / 'circuit_pin.lock'):
        status = dict(circuit=circuit, status='running', mode=mode, started_unix=time.time(),
                      models=record['models'], failures=[])
        atomic_pin(status_path, status)
        phase = 'report'
        try:
            # Load report dependencies before any expensive training.
            from final_exam.multi_circuit.summarize_pin import export_pin as export_child
            from final_exam.single_circuit_search.summarize_pin import export_pin as export_parent
            export_parent(campaign)
            phase = 'prepare'
            prepare_pin(child)
            for model_index, model in enumerate(record['models']):
                phase = 'train'
                print(f'=== Circuit {circuit} | Model {model} | Mode {mode} ===', flush=True)
                try:
                    model_worker_pin(child, model_index, mode)
                except Exception as error:
                    traceback.print_exc()
                    status['failures'].append(dict(model=model, error=f'{type(error).__name__}: {error}'))
                atomic_pin(status_path, status)
                phase = 'report'
                export_child(child)
                export_parent(campaign)
            phase = 'train'
            if status['failures']:
                raise RuntimeError(f'{circuit}: failed models {[x["model"] for x in status["failures"]]}')
            status['status'] = 'complete'
        except BaseException as error:
            status.update(status='failed_export' if phase == 'report' and not status['failures'] else 'failed',
                          error=f'{type(error).__name__}: {error}')
            if phase == 'report' and status['failures']:
                # A later report error must not replace the known training failure.
                message = f'{circuit}: failed models {[x["model"] for x in status["failures"]]}'
                status['error'] = message
                raise RuntimeError(message) from error
            raise
        finally:
            unwinding = sys.exc_info()[0] is not None
            status['ended_unix'] = time.time()
            atomic_pin(status_path, status)
            # Refresh both reports even if preparation/training failed. No extra Slurm job.
            first_export_error = None
            for scope in ('circuit', 'campaign'):
                try:
                    if scope == 'circuit':
                        from final_exam.multi_circuit.summarize_pin import export_pin as export_child
                        export_child(child)
                    else:
                        from final_exam.single_circuit_search.summarize_pin import export_pin as export_parent
                        export_parent(campaign)
                except Exception as error:
                    traceback.print_exc()
                    first_export_error = first_export_error or error
                    detail = f'{type(error).__name__}: {error}'
                    status.setdefault('export_errors', []).append(dict(scope=scope, error=detail))
                    if status['status'] == 'complete':
                        status.update(status='failed_export', error=detail)
                    # Publish a child export failure before the parent reads status.
                    atomic_pin(status_path, status)
                    if scope == 'campaign':
                        # A publisher might have failed after replacing one artifact.
                        # Retry once with the failed status rather than leave a stale
                        # "complete" parent report. Never mask a training exception.
                        try:
                            export_parent(campaign)
                        except Exception:
                            traceback.print_exc()
            if first_export_error is not None and not unwinding:
                raise first_export_error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--index', type=int)
    parser.add_argument('--mode', choices=['all', 'search', 'train'], default='all')
    args = parser.parse_args(argv)
    index = args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    run_circuit_pin(args.campaign, index, args.mode)


if __name__ == '__main__':
    main()
