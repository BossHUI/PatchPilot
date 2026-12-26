import json
from types import SimpleNamespace

import pytest

from eval import lite, lite_judge, micro, micro_judge
from eval.benchmark import baseline_config, run_task, summarize
from patchpilot.agent import FixAgent
from patchpilot.experiments import RunStore, Task, replay_run


def test_controls_distinguish_visible_only():
    checks = micro_judge.validate()
    assert len(checks) == 5
    for control in checks.values():
        assert control == {"empty": (False, False), "gold": (True, True),
                           "wrong": (False, False), "visible_only": (True, False)}


def test_b0_agent_boundary_and_outcomes(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("B0 must never run repository code or use the LLM for localization")

    monkeypatch.setattr(FixAgent, "_run", forbidden)
    monkeypatch.setattr("patchpilot.planner.localizer.BugLocalizer._llm_seed", forbidden)
    original = micro.offline_response
    prompts = []

    def capture(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return original(**kwargs)

    monkeypatch.setattr(micro, "offline_response", capture)
    tasks = micro.tasks()
    cfg = baseline_config()
    store = RunStore(tmp_path, tasks, "B0", cfg)
    store.run(lambda t: run_task(t, cfg, None))
    assert len(prompts) == 5
    for task, prompt in zip(tasks, prompts):
        assert task.issue in prompt and "Previous attempt" not in prompt
        assert micro_judge.CONTROLS[task.instance_id][-1] not in prompt
        assert micro.CASES[task.instance_id][-1] not in prompt
    results = replay_run(tmp_path)
    assert all(r["cost"]["calls"] == 1 and r["candidate_id"] == "1.1" for r in results.values())
    stats = summarize(tmp_path)
    assert stats["visible_passed"] == 4 and stats["resolved"] == 2 and stats["failed"] == 3
    assert stats["infra_errors"] == 0 and stats["estimated_calls"] == 5


def test_lite_manifest():
    manifest = json.loads(lite.MANIFEST.read_bytes())
    tasks = manifest["tasks"]
    assert manifest["revision"] == lite.REVISION and manifest["sha256"] == lite.SHA256
    assert len({t["instance_id"] for t in tasks}) == 55
    repos = set()
    for split, size in (("pilot", 5), ("dev", 20), ("holdout", 30)):
        group = [t for t in tasks if t["split"] == split]
        assert len(group) == size
        assert not repos.intersection(t["repo"] for t in group)
        repos.update(t["repo"] for t in group)
        assert all(len(t["base_commit"]) == 40 for t in group)
    assert all(set(t) == {"instance_id", "base_commit", "repo", "split"} for t in tasks)


def test_infra_has_empty_prediction_and_zero_cost(tmp_path, monkeypatch):
    task = Task("p", "repo", "sha", "issue", "pilot")
    store = RunStore(tmp_path, [task], "B0", baseline_config())
    monkeypatch.setattr(lite, "snapshot", lambda *args: 1)
    monkeypatch.setattr("shutil.which", lambda _: None)
    args = SimpleNamespace(archives=tmp_path, live=True)
    store.run(lambda t: run_task(t, baseline_config(), args))
    verdict = json.loads((tmp_path / "verdicts.jsonl").read_bytes())
    assert verdict["resolved"] is None and verdict["infra_error"] == "Docker CLI unavailable"
    assert not json.loads((tmp_path / "predictions.jsonl").read_bytes())["model_patch"]
    assert summarize(tmp_path)["infra_errors"] == 1
    assert replay_run(tmp_path)["p"]["cost"]["total_tokens"] == 0


def test_judge_classification():
    assert lite_judge.outcome({"resolved_ids": ["x"]}, "x")
    assert not lite_judge.outcome({"unresolved_ids": ["x"]}, "x")
    for result in ({}, {"error_ids": ["x"]}, {"infra_failure_ids": ["x"], "unresolved_ids": ["x"]}):
        with pytest.raises(RuntimeError):
            lite_judge.outcome(result, "x")
