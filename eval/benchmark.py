"""Run or replay B0. Offline by default. See eval/README.md."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval import lite, micro, micro_judge
from patchpilot.agent import FixAgent, FixReport
from patchpilot.experiments import RunStore, digest, encode, replay_run, safe, write_atomic
from patchpilot.llm.client import Usage
from patchpilot.utils.config import load_config


def baseline_config(live=False):
    cfg = load_config()
    cfg["agent"].update(num_candidates=1, max_iterations=1, token_budget=24000,
                        context_tokens=4096, heuristic_only=True,
                        prediction_only=True, static_prediction=True)
    if not live:
        cfg["llm"].update(model="offline-rules-v1", base_url=None, api_key=None, offline=True)
    return cfg


def run_task(task, cfg, args):
    report = None
    checks = []
    try:
        with TemporaryDirectory(prefix="b0-") as tmp:
            root = Path(tmp).resolve()
            if task.split == "micro":
                micro.prepare(task, root)
            else:
                from eval import lite_judge
                count = lite.snapshot(task, args.archives, root)
                checks.append(dict(kind="snapshot", base_commit=task.base_commit, python_files=count))
                if not args.live:
                    probe = FixAgent(root, cfg)
                    probe._index(root)
                    found = probe.localizer.localize(task.issue)
                    checks.extend(dict(kind="retrieval", query=safe(task.issue), **item)
                                  for item in found.retrieval)
                lite_judge.preflight()
                if not args.live:
                    report = FixReport(False, stop_reason="Preflight only", visible_passed=None)
                    report.events.extend(checks)
                    return report.finish(Usage()), None, ""
                lite_judge.validate(task, args.data)
            micro.commit_snapshot(root)
            agent = FixAgent(root, cfg)
            if task.split == "micro":
                completion = SimpleNamespace(create=micro.offline_response)
                agent.llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completion))
            report = agent.fix(task.issue, apply=False)
            report.events[:0] = checks

        if report.infra_error:
            return report, None, report.infra_error
        if report.stop_reason == "Model error":
            return report, None, "Model error"
        diff = report.prediction.diff if report.prediction else ""
        if task.split == "micro":
            report.visible_passed, resolved = micro_judge.grade(task.instance_id, diff)
        else:
            report.visible_passed = None
            resolved = lite_judge.grade(task, args.data, diff) if diff else False
        return report, resolved, ""
    except (OSError, ValueError, RuntimeError, tarfile.TarError, subprocess.SubprocessError) as exc:
        error = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        if report is None:
            report = FixReport(False, stop_reason="Environment unavailable", visible_passed=None)
            report.events.extend(checks)
            report.events.append(dict(kind="preflight", status=safe(error)))
            report.finish(Usage())
        return report, None, error


def summarize(root):
    results = replay_run(root)
    rows = [json.loads(line) for line in (root / "verdicts.jsonl").read_bytes().splitlines()]
    if len(results) != len(rows) or any(results[r["instance_id"]]["cost"] != r["cost"] for r in rows):
        raise ValueError("Verdict/trace mismatch")
    return dict(tasks=len(rows), graded=sum(r["resolved"] is not None for r in rows),
                visible_passed=sum(r["visible_passed"] is True for r in rows),
                resolved=sum(r["resolved"] is True for r in rows),
                failed=sum(r["resolved"] is False for r in rows),
                infra_errors=sum(bool(r["infra_error"]) for r in rows),
                tokens=sum(r["cost"]["total_tokens"] for r in rows),
                estimated_calls=sum(r["cost"]["estimated_calls"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("micro", "pilot", "dev", "holdout"), default="micro")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--live", action="store_true", help="explicitly enable paid public-task inference")
    parser.add_argument("--retry-infra", action="store_true")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        print(json.dumps(replay_run(args.replay), indent=2))
        return
    cfg = baseline_config(args.live)
    root = args.output or ROOT / "eval" / "results" / args.suite
    root.mkdir(parents=True, exist_ok=True)
    if args.suite == "micro":
        if args.live:
            parser.error("Micro cases execute only trusted, offline rule edits")
        controls = micro_judge.validate()
        write_atomic(root / "controls.json", encode(controls) + "\n")
        tasks = micro.tasks()
        cfg["dataset"] = "micro-v1"
    else:
        if not args.data:
            parser.error("Pass the pinned parquet with --data")
        tasks = [t for t in lite.load(args.data) if t.split == args.suite]
        cfg["dataset"] = lite.REVISION
        if args.live and not cfg["llm"].get("api_key"):
            parser.error("Set LLM_API_KEY for live inference")
        if not args.live:
            cfg["llm"]["model"] = "preflight-only"
    sources = sorted(p for base in (ROOT / "src" / "patchpilot", ROOT / "eval")
                     for p in base.rglob("*.py") if "results" not in p.parts)
    cfg["implementation"] = digest([p.read_text(encoding="utf-8") for p in sources])
    store = RunStore(root, tasks, "B0", cfg)
    store.run(lambda task: run_task(task, cfg, args), retry_infra=args.retry_infra)
    print(json.dumps(dict(suite=args.suite, **summarize(root)), indent=2))


if __name__ == "__main__":
    main()
