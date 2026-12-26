"""Run the official Docker grader in a separate process outside the agent workspace."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .lite import verify


def preflight():
    if not shutil.which("docker"):
        raise RuntimeError("Docker CLI unavailable")
    subprocess.run(["docker", "info"], capture_output=True, check=True, timeout=20)
    if importlib.util.find_spec("swebench") is None:
        raise RuntimeError("SWE-bench harness unavailable")


def grade(task, path, patch):
    import duckdb

    verify(path)
    with duckdb.connect() as db:
        row = db.execute("SELECT to_json(t) FROM read_parquet(?) AS t "
                         "WHERE instance_id=? AND base_commit=?",
                         [str(path), task.instance_id, task.base_commit]).fetchone()
    if row is None:
        raise RuntimeError("Missing judge data")
    with TemporaryDirectory(prefix="judge-") as tmp:
        root = Path(tmp)
        (root / "task.jsonl").write_text(row[0] + "\n", encoding="utf-8")
        predictions = "gold"
        if patch is not None:
            predictions = "prediction.jsonl"
            prediction = dict(instance_id=task.instance_id, model_name_or_path="B0", model_patch=patch)
            (root / predictions).write_text(json.dumps(prediction) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, "-m", "swebench.harness.run_evaluation",
                        "--dataset_name", str(root / "task.jsonl"),
                        "--predictions_path", predictions, "--max_workers", "1",
                        "--run_id", "b0"], cwd=root, check=True, timeout=3600,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Harness versions write the aggregate to the cwd or under logs/run_evaluation.
        files = [*root.glob("*.b0.json"), *root.glob("logs/run_evaluation/b0/results.json")]
        if len(files) != 1:
            raise RuntimeError("Missing or ambiguous harness report")
        return outcome(json.loads(files[0].read_bytes()), task.instance_id)


def outcome(results, instance):
    if instance in results.get("infra_failure_ids", []) or instance in results.get("error_ids", []):
        raise RuntimeError("SWE-bench infrastructure failure")
    if instance in results.get("resolved_ids", []):
        return True
    if instance in results.get("unresolved_ids", []):
        return False
    raise RuntimeError("No completed evaluation")


def validate(task, path):
    # The harness skips empty strings. Add an inert file to actually run the base tests.
    noop = ("diff --git a/.patchpilot-empty b/.patchpilot-empty\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/.patchpilot-empty\n@@ -0,0 +1 @@\n+control\n")
    if grade(task, path, noop) or not grade(task, path, None):
        raise RuntimeError("SWE-bench base/gold control failed")
