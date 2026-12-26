"""Core agent orchestration: localize -> sample patches -> test -> verify -> iterate."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import CalledProcessError
from typing import Dict, List, Optional

from .indexer.ast_parser import ASTParser
from .indexer.call_graph import CallGraph
from .indexer.symbol_index import SymbolIndex
from .llm.client import BudgetExceeded, LLMClient, Usage, estimate_tokens
from .experiments import observe, patch_hash, safe
from .runner.workspace import Workspace
from .planner.selection import VisibleCandidate, select
from .planner.feedback import RetryState, anchor_diagnosis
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

    pool: tuple[VisibleCandidate, ...] = ()
    prediction: Optional[CandidatePatch] = None
    visible_passed: Optional[bool] = False
    applied: bool = False
    resolved: Optional[bool] = None
    stop_reason: str = ""
    baseline: Optional[TestResult] = None

    events: List[dict] = field(default_factory=list)
    infra_error: str = ""

    def finish(self, usage: Usage):
        winner = self.best_patch or self.prediction
        reason = safe(self.stop_reason)
        summary = dict(candidate_id=winner.patch_id if winner else None,
                       patch_hash=patch_hash(winner.diff) if winner else None,
                       iterations=self.iterations, candidates_tested=self.candidates_tested,
                       stop_reason=reason, cost=asdict(usage))
        self.events.append(dict(kind="exit", stop_reason=reason, summary=summary))
        return self

    @property
    def candidate_counts(self):
        return dict(Counter(e["status"] for e in self.events if e["kind"] == "attempt"))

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
            offline=llm_cfg.get("offline", False),
            max_calls=config["agent"].get("max_calls"),
        )

        self.guard = LoopGuard(
            max_iterations=config["agent"]["max_iterations"],
            token_budget=config["agent"]["token_budget"],
            stuck_similarity=config["agent"].get("stuck_similarity", 0.8),
        )

    def _index(self, root: Path) -> None:
        # Build static understanding of the pinned revision
        parser = ASTParser(
            extensions=self.config["indexer"]["extensions"],
            ignore_dirs=self.config["indexer"]["ignore_dirs"],
        )
        extractions = parser.parse_repository(root)
        self.index = SymbolIndex.build(root, parser, extractions)
        self.call_graph = CallGraph(
            self.index, self.config["indexer"].get("include_low_confidence", False)
        )
        for ext in self.index.files.values():
            self.call_graph.add_extraction(ext)

        count = estimate_tokens
        encoding = self.config["indexer"].get("token_encoding")
        if encoding:
            try:
                import tiktoken
            except ImportError as exc:
                raise ValueError("Install tiktoken to use indexer.token_encoding") from exc
            codec = tiktoken.get_encoding(encoding)
            count = lambda text: len(codec.encode_ordinary(text))
        self.localizer = BugLocalizer(
            self.index,
            self.call_graph,
            None if self.config["agent"].get("heuristic_only") else self.llm,
            context_tokens=self.config["agent"].get("context_tokens"),
            strategy=self.config["indexer"].get("strategy", "heuristic"),
            top_files=self.config["indexer"].get("top_files", 5),
            count_tokens=count,
            caller_depth=self.config["indexer"]["caller_depth"],
            callee_depth=self.config["indexer"]["callee_depth"],
        )
        self.patch_gen = PatchGenerator(
            self.index, self.llm, self.config["agent"].get("edit_format", "full")
        )
        self.failure_parser = FailureParser()
        self.impact = ImpactAnalyzer(self.index, self.call_graph)

    def locate(self, issue: str, hint_files=None, hint_symbols=None) -> LocalizationResult:
        """Inspect a committed snapshot without executing code or making model requests."""
        with TemporaryDirectory(prefix="pp-") as tmp:
            workspace = Workspace(self.repo_root, Path(tmp) / "base")
            self._index(workspace.base)
            self.localizer.llm = None
            return self.localizer.localize(issue, hint_files, hint_symbols)

    def fix(
        self,
        issue_text: str,
        hint_files: Optional[List[str]] = None,
        hint_symbols: Optional[List[str]] = None,
        apply: bool = True,
    ) -> FixReport:
        self.llm.reset(self.guard.token_budget)
        report = FixReport(success=False)
        try:
            with TemporaryDirectory(prefix="pp-") as tmp:
                workspace = Workspace(self.repo_root, Path(tmp) / "base")
                self._index(workspace.base)
                static = self.config["agent"].get("static_prediction", False)
                if static:
                    if not self.config["agent"].get("prediction_only") or apply or hint_files or hint_symbols:
                        raise ValueError("Static prediction requires no hints, no delivery and prediction_only")
                elif not self._baseline(workspace, report):
                    return report
                if self.guard.check_token_budget(self.llm):
                    report.stop_reason = "Token budget exhausted"
                    return report
                query = issue_text
                if report.baseline and self.localizer.strategy != "heuristic":
                    query += "\n" + report.baseline.stdout[-4000:]
                report.localization = self.localizer.localize(query, hint_files, hint_symbols)
                self._record_retrieval(report, query)
                self._requests(report)
                self._iterate(workspace, issue_text, report)
                if report.visible_passed and apply:
                    error = workspace.deliver(report.best_patch.diff)
                    report.applied = not error
                    if error:
                        report.stop_reason = error
                        report.success = False
        except BudgetExceeded as exc:
            report.stop_reason = str(exc)
        except (ValueError, OSError, CalledProcessError) as exc:
            report.infra_error = type(exc).__name__
            report.success = False
            report.stop_reason = str(exc)
        finally:
            self._requests(report)
            report.finish(self.llm.usage)
        return report

    def _baseline(self, workspace, report):
        with workspace.checkout() as root:
            baseline = report.baseline = self._run(root, stage="baseline")
        report.events.append(observe(baseline))
        predict = self.config["agent"].get("prediction_only", False)
        if baseline.environment_error or not baseline.complete:
            report.stop_reason = baseline.environment_error or "Incomplete baseline"
            if not (predict and baseline.exit_code == 5 and not baseline.total):
                report.infra_error = report.stop_reason
                return False
        elif baseline.passed or not baseline.failures:
            report.stop_reason = "Defect not reproduced in visible tests"
            return predict
        return True

    def _requests(self, report):
        report.events.extend(dict(kind="request", **e) for e in self.llm.requests)
        self.llm.requests.clear()

    def _record_retrieval(self, report, query):
        if report.localization.file_ranking:
            report.events.append(dict(kind="file_ranking", paths=report.localization.file_ranking,
                                      top_files=self.localizer.top_files, round=report.iterations + 1))
        for item in report.localization.retrieval:
            report.events.append(dict(kind="retrieval", query=safe(query),
                                      round=report.iterations + 1, **item))

    def _iterate(self, workspace: Workspace, issue: str, report: FixReport) -> None:
        parent = None
        config = self.config["agent"]
        state = RetryState(report.baseline, config.get("retry_policy", "feedback")) if report.baseline else None
        correcting = False
        while True:
            iteration = report.iterations + 1
            decision = self.guard.evaluate(iteration, self.llm, None, report.history)
            if not decision.should_continue:
                report.stop_reason = decision.reason
                return
            report.iterations = iteration
            count = 1 if correcting else config["num_candidates"]
            correcting = False
            candidates = self.patch_gen.generate_candidates(
                issue, report.localization, count,
                report.diagnosis, iteration=iteration,
            )
            self._requests(report)
            patches = {c.patch_id: c for c in candidates}
            for i in range(1, max(1, count) + 1):
                cid = f"{iteration}.{i}"
                patch = patches.get(cid)
                report.events.append(dict(
                    kind="attempt", round=iteration, candidate_id=cid, parent_id=parent,
                    action="edit" if patch else "no_patch",
                    **self.patch_gen.outcomes.get(cid, {"status": "invalid"}),
                    patch_hash=patch_hash(patch.diff) if patch else None,
                    files=len(patch.changed_files) if patch else 0,
                    lines=patch.diff.count("\n") if patch else 0,
                ))
            if not candidates and self.llm.budget_blocked:
                report.stop_reason = self.llm.block_reason
                return
            if not candidates:
                if (state and state.policy != "independent" and not state.corrected
                        and self.patch_gen.anchor_error and not config.get("prediction_only")
                        and iteration < self.guard.max_iterations):
                    parent, error = self.patch_gen.anchor_error
                    report.diagnosis = anchor_diagnosis(self.index, error)
                    if report.diagnosis:
                        correcting = state.corrected = True
                        report.events.append(dict(kind="retry", action="correct_anchor",
                                                  parent_id=parent, reason=error.reason))
                        continue
                if any(v["status"] == "duplicate" for v in self.patch_gen.outcomes.values()):
                    report.stop_reason = "Repeated patch"
                    return
                report.stop_reason = ("Model error" if self.patch_gen.model_errors
                                      else "No valid candidates")
                return

            if self.config["agent"].get("prediction_only", False):
                for candidate in candidates:
                    with workspace.checkout() as root:
                        valid = GitUtils(root).apply_patch(candidate.diff, check_only=True)
                        report.events.append(dict(kind="decision", candidate_id=candidate.patch_id,
                                                  tested=False, eligible=valid))
                        if valid:
                            report.prediction = candidate
                            report.stop_reason = (report.stop_reason or "Prediction only") + ". Awaiting independent grading"
                            return
                report.stop_reason = "No applicable prediction"
                return

            batch = []
            for candidate in candidates:
                self._evaluate(workspace, candidate, report.baseline)
                for result in (candidate.screen, candidate.full):
                    if result:
                        report.events.append(observe(result, candidate.patch_id))
                visible = VisibleCandidate.capture(candidate)
                batch.append(visible)
                report.events.append(dict(kind="decision", candidate_id=candidate.patch_id,
                                          tested=candidate.applicable, applicable=candidate.applicable,
                                          eligible=candidate.test_passed,
                                          pass_ratio=visible.pass_ratio))
                report.history.append(candidate)
                report.candidates_tested += int(candidate.applicable)

            report.pool += tuple(batch)
            winner = select(batch)
            if winner:
                report.best_patch = patches[winner]
                report.visible_passed = report.success = True
                report.stop_reason = "Visible regression suite passed"
                return
            viable = []
            for candidate in candidates:
                result = candidate.full or candidate.screen
                if result and result.environment_error:
                    report.infra_error = report.stop_reason = result.environment_error
                    return
                if result:
                    viable.append(candidate)
            if not viable:
                report.stop_reason = "No applicable patch"
                return
            if iteration >= self.guard.max_iterations:
                continue
            limit = self.guard.check_call_budget(self.llm)
            if limit:
                report.stop_reason = limit.reason
                return
            feedback = max(viable, key=lambda c: (c.full is not None, c.pass_ratio))
            parent = feedback.patch_id
            action, report.diagnosis, evidence = state.update(feedback, candidates, self.call_graph)
            report.events.append(dict(kind="retry", action=action, parent_id=parent,
                                      tried=sorted(state.tried)[:32]))
            if action == "relocate":
                query = issue + "\n" + evidence
                report.localization = self.localizer.relocate(query, state.tried)
                self._record_retrieval(report, query)

    def _run(self, root: Path, targets=None, *, stage: str) -> TestResult:
        return TestRunner(root, **self.config["runner"]).run(targets, stage=stage)

    def _evaluate(self, workspace: Workspace, candidate: CandidatePatch, baseline: TestResult):
        with workspace.checkout() as root:
            if not GitUtils(root).apply_patch(candidate.diff):
                candidate.diagnosis = FailureDiagnosis(summary="Patch could not be applied")
                return
            candidate.applicable = True
            targets = self.impact.analyze(candidate.diff, candidate.changed_files).selected_tests
            if targets:
                screen = self._run(root, targets, stage="screen")
                candidate.screen = screen
                candidate.pass_ratio = screen.pass_ratio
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
