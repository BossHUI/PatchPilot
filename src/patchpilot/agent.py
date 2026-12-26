"""Core agent orchestration: localize -> sample patches -> test -> verify -> iterate."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import CalledProcessError
from typing import Dict, List, Optional

from .indexer.ast_parser import ASTParser
from .indexer.call_graph import CallGraph
from .indexer.symbol_index import SymbolIndex
from .llm.client import LLMClient, Usage
from .runner.workspace import Workspace
from .planner.localizer import BugLocalizer, LocalizationResult
from .planner.patch_gen import CandidatePatch, PatchGenerator
from .runner.failure_parser import FailureDiagnosis, FailureParser
from .runner.test_runner import TestResult, TestRunner
from .safety.guard import LoopGuard
from .safety.impact import ImpactAnalyzer
from .utils.git_utils import GitUtils


@dataclass
class FixReport:
    success: bool
    best_patch: Optional[CandidatePatch] = None
    iterations: int = 0
    candidates_tested: int = 0
    localization: Optional[LocalizationResult] = None
    diagnosis: Optional[FailureDiagnosis] = None
    history: List[CandidatePatch] = field(default_factory=list)

    prediction: Optional[CandidatePatch] = None
    visible_passed: bool = False
    applied: bool = False
    resolved: Optional[bool] = None
    stop_reason: str = ""
    baseline: Optional[TestResult] = None

    def summary(self) -> str:
        return (
            f"{self.stop_reason} ({self.iterations} rounds, {self.candidates_tested} candidates, "
            f"visible_passed={self.visible_passed}, applied={self.applied}, resolved={self.resolved})"
        )


class FixAgent:
    def __init__(self, repo_root: str | Path, config: Dict):
        self.repo_root = Path(repo_root).resolve()
        self.config = config

        # LLM
        llm_cfg = config["llm"]
        self.llm = LLMClient(
            model=llm_cfg["model"],
            base_url=llm_cfg.get("base_url"),
            api_key=llm_cfg.get("api_key"),
            temperature=llm_cfg.get("temperature", 0.2),
            max_tokens=llm_cfg.get("max_tokens", 2048),
            small_model=llm_cfg.get("small_model"),
            request_timeout=llm_cfg.get("request_timeout", 120),
        )

        self.guard = LoopGuard(
            max_iterations=config["agent"]["max_iterations"],
            token_budget=config["agent"]["token_budget"],
            stuck_similarity=config["agent"]["stuck_similarity"],
        )

    def _index(self, root: Path) -> None:
        # Build static understanding of the pinned revision
        parser = ASTParser(
            extensions=self.config["indexer"]["extensions"],
            ignore_dirs=self.config["indexer"]["ignore_dirs"],
        )
        extractions = parser.parse_repository(root)
        self.index = SymbolIndex.build(root, parser, extractions)
        self.call_graph = CallGraph(self.index)
        for ext in extractions:
            self.call_graph.add_extraction(ext)

        self.localizer = BugLocalizer(
            self.index,
            self.call_graph,
            self.llm,
            caller_depth=self.config["indexer"]["caller_depth"],
            callee_depth=self.config["indexer"]["callee_depth"],
        )
        self.patch_gen = PatchGenerator(self.index, self.llm)
        self.failure_parser = FailureParser()
        self.impact = ImpactAnalyzer(self.index, self.call_graph)

    def fix(
        self,
        issue_text: str,
        hint_files: Optional[List[str]] = None,
        hint_symbols: Optional[List[str]] = None,
        apply: bool = True,
    ) -> FixReport:
        self.llm.usage = Usage()
        report = FixReport(success=False)
        try:
            with TemporaryDirectory(prefix="pp-") as tmp:
                workspace = Workspace(self.repo_root, Path(tmp) / "base")
                self._index(workspace.base)
                with workspace.checkout() as root:
                    report.baseline = self._run(root, stage="baseline")
                baseline = report.baseline
                predict = self.config["agent"].get("prediction_only", False)
                if baseline.environment_error or not baseline.complete:
                    report.stop_reason = baseline.environment_error or "Incomplete baseline"
                    if not (predict and baseline.exit_code == 5 and not baseline.total):
                        return report
                elif baseline.passed or not baseline.failures:
                    report.stop_reason = "Defect not reproduced in visible tests"
                    if not predict:
                        return report
                if self.guard.check_token_budget(self.llm):
                    report.stop_reason = "Token budget exhausted"
                    return report
                report.localization = self.localizer.localize(issue_text, hint_files, hint_symbols)
                self._iterate(workspace, issue_text, report)
                if report.visible_passed and apply:
                    error = workspace.deliver(report.best_patch.diff)
                    report.applied = not error
                    if error:
                        report.stop_reason = error
                        report.success = False
        except (ValueError, OSError, CalledProcessError) as exc:
            report.success = False
            report.stop_reason = str(exc)
        return report

    def _iterate(self, workspace: Workspace, issue: str, report: FixReport) -> None:
        while True:
            iteration = report.iterations + 1
            decision = self.guard.evaluate(iteration, self.llm, None, report.history)
            if not decision.should_continue:
                report.stop_reason = decision.reason
                return
            report.iterations = iteration
            candidates = self.patch_gen.generate_candidates(
                issue, report.localization, self.config["agent"]["num_candidates"],
                report.diagnosis, iteration=iteration,
            )
            if not candidates:
                report.stop_reason = ("Model error" if self.patch_gen.model_errors
                                      else "No valid candidates")
                return

            if self.config["agent"].get("prediction_only", False):
                for candidate in candidates:
                    with workspace.checkout() as root:
                        if GitUtils(root).apply_patch(candidate.diff, check_only=True):
                            report.prediction = candidate
                            report.stop_reason = (report.stop_reason or "Prediction only") + ". Awaiting independent grading"
                            return
                report.stop_reason = "No applicable prediction"
                return

            fresh = []
            for candidate in candidates:
                if not self.guard.check_stuck(candidate, report.history + fresh):
                    fresh.append(candidate)
            if not fresh:
                report.stop_reason = "Repeated patch"
                return
            for candidate in fresh:
                self._evaluate(workspace, candidate, report.baseline)
                report.history.append(candidate)
                report.candidates_tested += 1

            winners = [c for c in fresh if c.test_passed]
            if winners:
                report.best_patch = min(winners, key=lambda c: (
                    len(c.changed_files), c.diff.count("\n"), int(c.patch_id.split(".")[-1])
                ))
                report.visible_passed = report.success = True
                report.stop_reason = "Visible regression suite passed"
                return
            results = [c.full or c.screen for c in fresh]
            if all(r and r.environment_error for r in results):
                report.stop_reason = results[0].environment_error
                return
            feedback = max(fresh, key=lambda c: (c.full is not None, c.pass_ratio))
            report.diagnosis = feedback.diagnosis

    def _run(self, root: Path, targets=None, *, stage: str) -> TestResult:
        return TestRunner(root, **self.config["runner"]).run(targets, stage=stage)

    def _evaluate(self, workspace: Workspace, candidate: CandidatePatch, baseline: TestResult):
        with workspace.checkout() as root:
            if not GitUtils(root).apply_patch(candidate.diff):
                candidate.diagnosis = FailureDiagnosis(summary="Patch could not be applied")
                return
            targets = self.impact.analyze(candidate.diff, candidate.changed_files).selected_tests
            if targets:
                screen = self._run(root, targets, stage="screen")
                candidate.screen = screen
                if not screen.passed:
                    candidate.diagnosis = self._diagnose(screen)
                    return

        # Test side effects from screening must not influence the full suite.
        with workspace.checkout() as root:
            if not GitUtils(root).apply_patch(candidate.diff):
                candidate.diagnosis = FailureDiagnosis(summary="Patch could not be applied")
                return
            full = self._run(root, stage="full")
            candidate.full = full
            if (sorted(full.test_ids) != sorted(baseline.test_ids)
                    or sorted(full.skipped) != sorted(baseline.skipped)):
                candidate.diagnosis = FailureDiagnosis(
                    summary=full.environment_error or "Visible test set changed"
                )
                return
            candidate.pass_ratio = full.pass_ratio
            candidate.test_passed = full.complete and full.passed
            if not candidate.test_passed:
                candidate.diagnosis = self._diagnose(full)

    def _diagnose(self, result: TestResult) -> FailureDiagnosis:
        failed = result.failed_tests[0] if result.failed_tests else ""
        diagnosis = self.failure_parser.parse(result.stdout, failed_test=failed)
        if not diagnosis.summary:
            diagnosis.summary = result.environment_error or result.stdout[-400:] or "Test failed"
        return diagnosis
