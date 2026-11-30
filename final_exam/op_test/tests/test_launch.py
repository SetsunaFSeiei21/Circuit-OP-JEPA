"""Submission is source-isolated, resumable and safe to preview on login nodes."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from final_exam.op_test import launch


def small_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"dataset": {"split_seed": 17},
                               "op_predictor": {"model": {"dim": 16}}}))
    return path


def example_record(tmp_path, *, mode="single", device="cuda"):
    args = launch.parser().parse_args([
        "--config", str(small_config(tmp_path)), "--mode", mode,
        "--circuits", "A", "B", "--models", "op_device_baseline", "op_device_lasd_v9",
        "--seeds", "17", "29", "--device", device, "--data-cache", str(tmp_path / "shared"),
    ])
    run = tmp_path / "results" / "run"
    return run, launch.make_record(args, ["A"] if mode == "single" else ["A", "B"],
                                  run, launch.read_json(args.config))


def fake_source_repository(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    for name, content in {
        "final_exam/op_test/run.py": "print('saved')\n",
        "final_exam/op_test/run.sh": "#!/bin/bash\ntrue\n",
        "scripts/run/slurm_run.sh": "#!/bin/bash\ntrue\n",
        "final_exam/op_test/results/huge.json": "[]",
        "final_exam/op_test/data_cache/large.json": "[]",
        "final_exam/multi_circuit/results_pin/huge.json": "[]",
    }.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if path.suffix == ".sh":
            path.chmod(0o755)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], cwd=source, check=True)
    return source


def test_preview_creates_nothing_and_needs_no_scheduler_or_raw_data(tmp_path, capsys):
    config = small_config(tmp_path)
    with patch.object(launch.shutil, "which", side_effect=AssertionError("dry run probed scheduler")):
        launch.main(["--dry-run", "--mode", "single", "--circuits", "A", "B",
                     "--config", str(config), "--output-root", str(tmp_path / "results"),
                     "--raw-root", str(tmp_path / "missing")])
    output = capsys.readouterr().out
    assert output.count("sbatch --parsable") == 2
    assert "--job-name=op-test-A" in output and "--job-name=op-test-B" in output
    assert not (tmp_path / "results").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]


def test_joint_submission_is_one_job_and_keeps_absolute_shared_cache(tmp_path, capsys):
    config = small_config(tmp_path)
    launch.main(["--dry-run", "--mode", "multi", "--circuits", "A", "B",
                 "--config", str(config), "--output-root", str(tmp_path / "results")])
    assert capsys.readouterr().out.count("sbatch --parsable") == 1
    run, record = example_record(tmp_path, mode="multi")
    command = launch.training_command(run, record)
    assert command[command.index("--data-cache") + 1] == str(tmp_path / "shared")
    assert command[command.index("--circuits") + 1:command.index("--models")] == ["A", "B"]
    assert command[command.index("--mode") + 1] == "multi"
    assert "--resume" not in command
    assert launch.training_command(run, record, resume=True)[-1] == "--resume"


def test_submit_cpu_does_not_request_gpu(tmp_path):
    run, record = example_record(tmp_path, device="cpu")
    command = launch.submission_command(run, record)
    assert not any(arg.startswith("--gres") for arg in command)
    assert "--chdir=" + str(run / "source") in command
    assert str(run / "source/final_exam/op_test/run.sh") in command
    record["device"] = "cuda"
    assert "--gres=gpu:1" in launch.submission_command(run, record)


def test_snapshot_copies_local_source_edits_excludes_data_and_detects_tampering(tmp_path):
    source = fake_source_repository(tmp_path)
    (source / "final_exam/op_test/run.py").write_text("print('uncommitted source')\n")
    run, record = example_record(tmp_path)
    files, commit = launch.snapshot_source(run / "source", root=source)
    assert len(commit) == 40
    assert files.keys() == {"final_exam/op_test/run.py", "final_exam/op_test/run.sh",
                            "scripts/run/slurm_run.sh"}
    copied = run / "source/final_exam/op_test/run.py"
    assert "uncommitted source" in copied.read_text()
    assert not copied.stat().st_mode & 0o222
    assert (run / "source/final_exam/op_test/run.sh").stat().st_mode & 0o111
    config = launch.read_json(tmp_path / "config.json")
    launch.atomic_json(run / "submitted_config.json", config)
    record.update(source_files=files, source_digest=launch.digest(files), code_commit=commit)
    launch.atomic_json(run / "launch.json", record)
    (source / "final_exam/op_test/run.py").write_text("print('future checkout')\n")
    assert launch.verify_launch(run)["source_digest"] == launch.digest(files)
    copied.chmod(0o644)
    copied.write_text("print('modified snapshot')\n")
    with pytest.raises(ValueError, match="snapshot changed"):
        launch.verify_launch(run)


def test_changed_configuration_blocks_resume(tmp_path):
    run, record = example_record(tmp_path)
    launch.atomic_json(run / "launch.json", record)
    launch.atomic_json(run / "submitted_config.json", {})
    with pytest.raises(ValueError, match="configuration changed"):
        launch.main(["--resume-run", str(run), "--dry-run"])


def test_resume_uses_saved_experiment_settings(tmp_path, capsys):
    run, record = example_record(tmp_path)
    launch.atomic_json(run / "launch.json", record)
    launch.atomic_json(run / "submitted_config.json", launch.read_json(tmp_path / "config.json"))
    with patch.object(launch, "submit") as submit:
        launch.main(["--resume-run", str(run), "--dry-run", "--circuits", "DIFFERENT",
                     "--models", "op_device_lasd_v7", "--seeds", "999", "--config", "/absent"])
    submitted = submit.call_args
    assert submitted.args[1]["circuits"] == ["A"]
    assert submitted.args[1]["seeds"] == [17, 29]
    assert submitted.kwargs["resume"] is True
    assert "ignored" in capsys.readouterr().out


def test_all_raw_sources_are_checked_before_first_submission(tmp_path):
    config = small_config(tmp_path)
    source = tmp_path / "raw/A"
    source.mkdir(parents=True)
    (source / "sampling_history.sqlite3").touch()
    with patch.object(launch.shutil, "which", return_value="/usr/bin/sbatch"), \
            patch.object(launch, "submit") as submit:
        with pytest.raises(FileNotFoundError, match="Missing raw source"):
            launch.main(["--circuits", "A", "B", "--config", str(config),
                         "--raw-root", str(tmp_path / "raw"), "--output-root", str(tmp_path / "results")])
    submit.assert_not_called()
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("arguments,match", [
    (["--mode", "multi"], "at least two"),
    (["--seeds", "17", "17"], "distinct"),
    (["--seeds", "-1"], "32-bit"),
    (["--models", "device_op_cascade_pin"], "Supported OP"),
    (["--circuits", "../A"], "directory name"),
    (["--circuits", "A", "A"], "distinct"),
    (["--gpus", "0"], "requested GPU"),
])
def test_invalid_request_is_rejected_before_submitting(tmp_path, arguments, match):
    with pytest.raises(ValueError, match=match):
        launch.main(["--dry-run", "--config", str(small_config(tmp_path)), *arguments])


def test_slurm_result_is_recorded_and_failure_not_reported_as_success(tmp_path):
    run, record = example_record(tmp_path)
    with patch.object(launch.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "12345;cluster\n", "")):
        launch.submit(run, record)
    saved = launch.read_json(Path(record["hpc_dir"]) / "submission_12345.json")
    assert saved["job_id"] == "12345" and saved["resume"] is False
    with patch.object(launch.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "Invalid account")):
        with pytest.raises(RuntimeError, match="Invalid account"):
            launch.submit(run, record)


def test_shell_entrypoints_have_valid_syntax_and_no_hardcoded_old_home():
    for name in ("train_single.sh", "train_multi.sh", "run.sh"):
        path = launch.HERE / name
        subprocess.run(["bash", "-n", str(path)], check=True)
        assert "/share/home/202411094934" not in path.read_text()
        assert "/public/home/202411094934" not in path.read_text()
