#!/usr/bin/env python3
"""Submit independent single-circuit or jointly trained OP experiments.

Planning uses only the standard library. Every run saves its source/configuration
before submitting; resubmission uses that snapshot and never changes the cohort.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid


ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "final_exam/op_test"
MODEL_NAMES = ("op_device_baseline", "op_device_lasd_v7", "op_device_lasd_v9",
               "op_device_lasd_v_12")
EXCLUDED_PARTS = frozenset({
    "results", "logs", "hpc_logs", "data_cache", "results_pin", "logs_pin",
    "hpc_logs_pin", "cache_pin", "cache", "__pycache__", ".pytest_cache", ".git",
})


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                       allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def snapshot_source(destination, root=ROOT):
    """Copy source, including local source edits, but never datasets/results."""
    root, destination = Path(root), Path(destination)
    conflicts = subprocess.run(["git", "diff", "--name-only", "--diff-filter=U"],
                               cwd=root, text=True, capture_output=True, check=True)
    if conflicts.stdout.strip():
        raise ValueError("Resolve Git conflicts before submission: " + conflicts.stdout.strip())
    names = subprocess.run(["git", "ls-files", "-z", "--cached", "--others",
                            "--exclude-standard"], cwd=root, capture_output=True,
                           check=True).stdout.decode().split("\0")
    roots = {"device_jepa", "final_exam", "experiments", "scripts", "configs",
             "pyproject.toml", "requirements.txt"}
    extensions = {".py", ".sh", ".json", ".toml", ".txt"}
    files = {}
    for name in sorted(set(names)):
        relative = Path(name)
        if (not name or relative.parts[0] not in roots or
                any(part in EXCLUDED_PARTS for part in relative.parts) or
                relative.suffix not in extensions):
            continue
        source = root / relative
        if not source.is_file():
            continue
        if source.is_symlink():
            raise ValueError("Source snapshots require regular files: " + name)
        content = source.read_bytes()
        if any(line.startswith((b"<<<<<<< ", b">>>>>>> ")) for line in content.splitlines()):
            raise ValueError("Unresolved conflict markers in " + name)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        target.chmod(0o555 if os.access(source, os.X_OK) else 0o444)
        files[name] = hashlib.sha256(content).hexdigest()
    if "final_exam/op_test/run.py" not in files or "scripts/run/slurm_run.sh" not in files:
        raise ValueError("Snapshot is missing the OP runner or environment wrapper")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                            capture_output=True, check=True).stdout.strip()
    return files, commit


def verify_launch(run):
    run = Path(run).resolve()
    record = read_json(run / "launch.json")
    if Path(record["output"]).resolve() != run:
        raise ValueError("Saved run directory changed; resume at its original path")
    if digest(read_json(run / "submitted_config.json")) != record["config_digest"]:
        raise ValueError("Submitted OP configuration changed; use a new run")
    files = record["source_files"]
    if digest(files) != record["source_digest"]:
        raise ValueError("Submitted source manifest changed")
    source = run / "source"
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid source path in launch record")
        path = source / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Submitted source snapshot changed: " + name)
    return record


def training_command(run, record, *, resume=False, python=None):
    run = Path(run).resolve()
    command = [python or sys.executable, "-u", "-m", "final_exam.op_test.run",
        "--config", str(run / "submitted_config.json"), "--output", str(run),
        "--raw-root", record["raw_root"], "--mode", record["mode"],
        "--circuits", *record["circuits"], "--models", *record["models"],
        "--seeds", *map(str, record["seeds"]), "--device", record["device"],
        "--data-cache", record["data_cache"], "--log-dir", record["log_dir"]]
    if record["smoke"]:
        command.append("--smoke")
    if resume:
        command.append("--resume")
    return command


def submission_command(run, record, *, local=False, resume=False):
    run = Path(run).resolve()
    source = run / "source"
    runner = [str(source / "final_exam/op_test/run.sh"), str(source), str(run),
              record["conda_home"], record["conda_env"], record["python"],
              "resume" if resume else "fresh"]
    if local:
        return ["bash", *runner]
    resource = record["resources"]
    label = record["circuits"][0] if record["mode"] == "single" else "joint"
    command = ["sbatch", "--parsable", "--job-name=op-test-" + label,
        "--chdir=" + str(source), "--output=" + record["hpc_dir"] + "/%j.out",
        "--error=" + record["hpc_dir"] + "/%j.err", "--nodes=1", "--ntasks=1",
        "--cpus-per-task=" + str(resource["cpus"]), "--mem=" + resource["mem"],
        "--time=" + resource["time"], "--export=ALL"]
    if record["device"].startswith("cuda"):
        command.append("--gres=gpu:" + str(resource["gpus"]))
    for key in ("account", "partition"):
        if resource[key]:
            command.append("--" + key + "=" + resource[key])
    return command + runner


def validate_request(args):
    if not args.circuits or len(set(args.circuits)) != len(args.circuits):
        raise ValueError("Select distinct, nonempty CIRCUITS")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", c) for c in args.circuits):
        raise ValueError("Each circuit must be one directory name")
    if args.mode == "multi" and len(args.circuits) < 2:
        raise ValueError("Joint multi-circuit training requires at least two circuits")
    if not args.models or len(set(args.models)) != len(args.models):
        raise ValueError("Select distinct, nonempty MODELS")
    if set(args.models) - set(MODEL_NAMES):
        raise ValueError("Supported OP models: " + ", ".join(MODEL_NAMES))
    if (not args.seeds or len(set(args.seeds)) != len(args.seeds) or
            any(not 0 <= seed < 2**32 for seed in args.seeds)):
        raise ValueError("Use distinct nonnegative 32-bit SEEDS")
    if args.cpus < 1 or args.gpus < 0:
        raise ValueError("CPUs must be positive and GPUs nonnegative")
    if args.device.startswith("cuda") and args.gpus < 1 and not args.local:
        raise ValueError("CUDA training requires a requested GPU")
    config = read_json(args.config)
    if not isinstance(config, dict):
        raise ValueError("The OP configuration must be a JSON object")
    if config.get("dataset", {}).get("ood_circuits"):
        raise ValueError("This experiment is joint ID prediction, not held-out-circuit OOD")
    return config


def make_record(args, circuits, run, config):
    run = Path(run).resolve()
    base = run.parent.parent
    return dict(format_version=1, output=str(run), mode=args.mode, circuits=circuits,
        models=args.models, seeds=args.seeds, device=args.device, smoke=args.smoke,
        raw_root=str(args.raw_root.resolve()), data_cache=str(args.data_cache.resolve()),
        log_dir=str(base / "logs" / run.name), hpc_dir=str(base / "hpc_logs" / run.name),
        config_source=str(args.config.resolve()), config_digest=digest(config),
        conda_home=os.environ.get("JEPA_CONDA_HOME", "/share/software/anaconda3"),
        conda_env=os.environ.get("JEPA_CONDA_ENV", "newbase"),
        python=os.environ.get("JEPA_PYTHON", "python"),
        resources=dict(account=args.account, partition=args.partition, cpus=args.cpus,
                       gpus=args.gpus, mem=args.mem, time=args.time),
        source_files={}, source_digest=digest({}), code_commit="DRY_RUN")


def submit(run, record, *, local=False, resume=False, dry_run=False):
    command = submission_command(run, record, local=local, resume=resume)
    print(shlex.join(command), flush=True)
    print("Results:", run, "\nTraining logs:", record["log_dir"],
          "\nSlurm logs:", record["hpc_dir"], flush=True)
    if dry_run:
        return
    Path(record["log_dir"]).mkdir(parents=True, exist_ok=True)
    Path(record["hpc_dir"]).mkdir(parents=True, exist_ok=True)
    if local:
        subprocess.run(command, check=True)
        return
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout or "sbatch failed")
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise RuntimeError("Unexpected sbatch result: " + result.stdout)
    submitted = dict(job_id=job_id, resume=resume, submitted_unix=time.time(),
                     command=command, output=str(run))
    atomic_json(Path(record["hpc_dir"]) / ("submission_" + job_id + ".json"), submitted)
    print("Submitted OP job", job_id, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("single", "multi"), default="single")
    p.add_argument("--circuits", nargs="+", default=["two_stage_folded_opamp"])
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES))
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    p.add_argument("--config", type=Path, default=HERE / "configs/default.json")
    p.add_argument("--raw-root", type=Path, default=ROOT / "runs/raw/full_data")
    p.add_argument("--output-root", type=Path, default=HERE / "results")
    p.add_argument("--data-cache", type=Path, default=HERE / "data_cache")
    p.add_argument("--resume-run", type=Path, help="Existing result directory; saved settings win")
    p.add_argument("--device", default="cuda")
    p.add_argument("--local", action="store_true", help="Run inside the current compute allocation")
    p.add_argument("--dry-run", action="store_true", help="Print commands without creating files or jobs")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT", "b_phzhwu"))
    p.add_argument("--partition", default=os.environ.get("SLURM_PARTITION", "ex01A800"))
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--mem", default=os.environ.get("SLURM_MEM", "80G"))
    p.add_argument("--time", default=os.environ.get("SLURM_TIME", "10-00:00:00"))
    p.add_argument("--execute-run", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.execute_run:
        record = verify_launch(args.execute_run)
        source = args.execute_run.resolve() / "source"
        os.chdir(source)
        os.environ["JEPA_CODE_COMMIT"] = record["code_commit"]
        command = training_command(args.execute_run, record, resume=args.resume)
        os.execv(sys.executable, command)
        return
    if args.resume_run:
        run = args.resume_run.resolve()
        record = verify_launch(run)
        print("Resuming saved models, circuits, seeds, configuration and source; current script edits are ignored.")
        if not args.local and not args.dry_run and shutil.which("sbatch") is None:
            raise ValueError("sbatch unavailable; use --local inside a compute allocation")
        submit(run, record, local=args.local, resume=True, dry_run=args.dry_run)
        return
    config = validate_request(args)
    # Validate all raw inputs before submitting the first independent circuit.
    if not args.dry_run:
        if not args.local and shutil.which("sbatch") is None:
            raise ValueError("sbatch unavailable; use --local inside a compute allocation")
        for circuit in args.circuits:
            source = args.raw_root / circuit / "sampling_history.sqlite3"
            if not source.is_file():
                raise FileNotFoundError("Missing raw source: " + str(source))
    groups = [[c] for c in args.circuits] if args.mode == "single" else [args.circuits]
    for circuits in groups:
        prefix = circuits[0] if args.mode == "single" else "multi"
        tag = prefix + "_op_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
        run = args.output_root.resolve() / tag
        record = make_record(args, circuits, run, config)
        if not args.dry_run:
            run.mkdir(parents=True, exist_ok=False)
            files, commit = snapshot_source(run / "source")
            record.update(source_files=files, source_digest=digest(files), code_commit=commit)
            atomic_json(run / "submitted_config.json", config)
            (run / "submitted_config.json").chmod(0o444)
            atomic_json(run / "launch.json", record)
            (run / "launch.json").chmod(0o444)
        print(json.dumps(dict(mode=record["mode"], circuits=circuits, models=record["models"],
                              seeds=record["seeds"], smoke=record["smoke"])), flush=True)
        submit(run, record, local=args.local, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
