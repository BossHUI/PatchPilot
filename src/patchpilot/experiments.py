"""Task-level checkpoints and offline reconstruction of repair decisions."""
from __future__ import annotations

import hashlib
import json
import platform
import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from .llm.client import Usage
from .runner.failure_parser import FailureParser


@dataclass(frozen=True)
class Task:
    instance_id: str
    repo: str
    base_commit: str
    issue: str
    split: str


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def patch_hash(diff):
    return hashlib.sha256(diff.encode()).hexdigest()


def safe(text):
    text = re.sub(r"(?i)(?:sk-|bearer\s+|(?:key|password|token|secret)\s*[:=]\s*)\S+",
                  "[redacted]", text)
    text = re.sub(r"(?:[A-Za-z]:[\\/]|/)(?:[^\s]+[/\\])+[^\s]*", "[path]", text)
    return text.splitlines()[0][:240] if text else ""


def observe(result, candidate_id=None):
    return dict(kind="observation", stage=result.stage, candidate_id=candidate_id,
                exit_code=result.exit_code, duration_ms=round(result.duration * 1000),
                test_ids=[safe(t.split("[")[0]) for t in result.test_ids[:200]],
                test_count=len(result.test_ids), usage=None,
                failure_signature=safe(result.environment_error) or
                (digest(FailureParser.signature(result)) if result.failures else
                 "incomplete" if not result.complete else ""))


def replay(events):
    """Recompute selection and usage without Git, a model, or the judge."""
    usage = Usage()
    attempts = {}
    eligible = []
    tested = rounds = 0
    for event in events:
        kind = event["kind"]
        if kind == "request" and "prompt_tokens" in event:
            usage.add(event["prompt_tokens"], event["completion_tokens"])
            usage.estimated_calls += int(event["estimated"])
        elif kind == "attempt":
            attempts[event["candidate_id"]] = event
            rounds = max(rounds, event["round"])
        elif kind == "decision":
            tested += int(event["tested"])
            if event["eligible"]:
                eligible.append(attempts[event["candidate_id"]])
    if events[-1]["kind"] != "exit":
        raise ValueError("Incomplete trace")
    winner = min(eligible, key=lambda a: (a["files"], a["lines"], int(a["candidate_id"].split(".")[-1])),
                 default={})
    result = dict(candidate_id=winner.get("candidate_id"), patch_hash=winner.get("patch_hash"),
                  stop_reason=events[-1]["stop_reason"], iterations=rounds,
                  candidates_tested=tested, cost=asdict(usage))
    if result != events[-1]["summary"]:
        raise ValueError("Trace does not match recorded outcome")
    return result


def write_atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode())
    tmp.replace(path)


class RunStore:
    """One writer per directory. A complete task is the atomic resume unit."""

    def __init__(self, root, tasks, strategy, config):
        self.root = Path(root)
        self.tasks = list(tasks)
        if len({t.instance_id for t in self.tasks}) != len(self.tasks):
            raise ValueError("Duplicate task ID")
        snapshot = deepcopy(config)
        llm = snapshot["llm"]
        llm.pop("api_key", None)
        llm["endpoint_digest"] = digest(llm.pop("base_url", None))
        self.model = llm["model"]
        self.config_digest = digest(snapshot)
        self.strategy = strategy
        self.cache = self.root / "checkpoints"
        self.cache.mkdir(parents=True, exist_ok=True)
        manifest = dict(version=1, strategy=strategy, config=snapshot, python=platform.python_version(),
                        config_digest=self.config_digest, tasks=[
                            dict(instance_id=t.instance_id, repo=t.repo, base_commit=t.base_commit,
                                 split=t.split, run_id=self.key(t)) for t in self.tasks])
        write_atomic(self.root / "manifest.json", encode(manifest) + "\n")
        self.export()

    def key(self, task):
        return digest([asdict(task), self.strategy, self.config_digest])

    def run(self, execute, retry_infra=False):
        for task in self.tasks:
            run_id = self.key(task)
            path = self.cache / (run_id + ".json")
            if path.exists():
                saved = json.loads(path.read_bytes())
                if not (retry_infra and saved["verdict"]["infra_error"]):
                    continue
            report, resolved, error = execute(task)
            events = [dict(e, instance_id=task.instance_id, run_id=run_id) for e in report.events]
            summary = replay(events)
            selected = report.best_patch or report.prediction
            prediction = dict(instance_id=task.instance_id, model_name_or_path=self.model,
                              model_patch=selected.diff if selected else "")
            verdict = dict(instance_id=task.instance_id, visible_passed=report.visible_passed,
                           resolved=None if error else resolved, infra_error=safe(error or ""),
                           cost=summary["cost"])
            write_atomic(path, encode(dict(events=events, prediction=prediction, verdict=verdict)))
            self.export()

    def export(self):
        rows = []
        for task in self.tasks:
            path = self.cache / (self.key(task) + ".json")
            if path.exists():
                rows.append(json.loads(path.read_bytes()))
        for key in ("events", "prediction", "verdict"):
            values = ([e for row in rows for e in row[key]] if key == "events"
                      else [row[key] for row in rows])
            name = "events" if key == "events" else key + "s"
            write_atomic(self.root / (name + ".jsonl"), "".join(encode(v) + "\n" for v in values))


def replay_run(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if digest(manifest["config"]) != manifest["config_digest"]:
        raise ValueError("Config digest mismatch")
    grouped = {t["run_id"]: [] for t in manifest["tasks"]}
    for line in (root / "events.jsonl").read_bytes().splitlines():
        event = json.loads(line)
        grouped[event["run_id"]].append(event)
    predictions = [json.loads(row) for row in (root / "predictions.jsonl").read_bytes().splitlines()]
    results = {}
    for task, prediction in zip(manifest["tasks"], predictions):
        trace = grouped[task["run_id"]]
        if not trace or any(e["instance_id"] != task["instance_id"] for e in trace):
            raise ValueError("Missing or mismatched task trace")
        result = replay(trace)
        diff = prediction["model_patch"]
        if (prediction["instance_id"] != task["instance_id"] or
                (patch_hash(diff) if diff else None) != result["patch_hash"]):
            raise ValueError("Prediction mismatch")
        results[task["instance_id"]] = result
    if len(results) != len(grouped) or len(results) != len(predictions):
        raise ValueError("Incomplete run")
    return results
