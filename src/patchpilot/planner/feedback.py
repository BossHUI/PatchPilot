"""Retry decisions use only the pinned source and visible execution evidence."""
from __future__ import annotations

import re
from pathlib import Path

from ..runner.failure_parser import FailureDiagnosis, FailureParser


def locations(diff):
    """Map changed lines to the old side of each unified diff hunk."""
    path, line = "", None
    deleted = False
    for text in diff.splitlines():
        if text.startswith("--- a/"):
            path, line = text[6:], None
        elif text.startswith("@@ "):
            deleted = False
            line = int(text.split()[1].split(",")[0][1:])
        elif line is not None:
            if text.startswith("-"):
                deleted = True
                yield path, max(1, line)
                line += 1
            elif text.startswith("+") and not deleted:
                yield path, max(1, line)
            elif text.startswith(" "):
                deleted = False
                line += 1


def anchor_diagnosis(index, error):
    # Re-read only indexed source, never a new arbitrary model-supplied path.
    if error.path not in index.files:
        return None
    lines = (Path(index.repo_root) / error.path).read_text(encoding="utf-8").splitlines()
    terms = set(re.findall(r"\w+", error.search))
    focus = max(range(len(lines)), default=0,
                key=lambda i: len(terms.intersection(re.findall(r"\w+", lines[i]))))
    start = max(0, focus - 4)
    excerpt = "\n".join(lines[start:focus + 5])[:1600]
    return FailureDiagnosis(
        summary=f"{error.reason} search block in {error.path}",
        repair_hint="Resubmit all edits with exact, unique, non-overlapping original text.",
        evidence=f"Re-read {error.path} from line {start+1}\n{excerpt}",
    )


def _frames(diagnosis):
    return [f'File "{f.file}", line {f.line}, in {f.function}' for f in diagnosis.frames]


class RetryState:
    def __init__(self, baseline, policy):
        if policy not in ("independent", "feedback", "relocate"):
            raise ValueError("Unknown retry policy")
        self.policy = policy
        self.targets = set(baseline.failed_tests)
        self.remaining = self.targets
        self.previous = FailureParser().parse(baseline.stdout)
        self.signature = None
        self.tried = set()
        self.corrected = False

    def update(self, candidate, batch, graph):
        for item in batch:
            self.tried.update(locations(item.diff))
        if self.policy == "independent":
            return "independent", None, ""

        result = candidate.full or candidate.screen
        diag = candidate.diagnosis
        if not result or not diag:
            return "revise", diag, ""

        failed = set(result.failed_tests)
        # A stopped screen gives no evidence about unexecuted tests.
        observed = set(result.test_ids) - set(result.skipped)
        comparable = result.complete and self.targets <= observed
        remaining = self.targets & failed
        signature = FailureParser.signature(result)
        old = self.previous
        frames = [frame for frame in _frames(diag) if frame not in _frames(old)]
        action = "revise"
        hint = "Revise the proposed fix using the observed failure."
        query = ""
        if comparable and not remaining and failed:
            action = "rollback"
            callers = set()
            for path, line in locations(candidate.diff):
                for symbol in graph.index.symbols_in_file(path):
                    if symbol.start_line <= line <= symbol.end_line:
                        callers.update(graph.callers(symbol.qualname))
            hint = ("Start over from the original baseline. Preserve callers "
                    + ", ".join(sorted(callers)[:12]) + ". Avoid regressions in "
                    + ", ".join(sorted(failed)[:8]))
        elif (comparable and remaining < self.remaining
              and (diag.actual, diag.expected) != (old.actual, old.expected)):
            action = "refine"
            hint = "Keep the working hypothesis. Refine it for the remaining failing input."
        elif signature == self.signature and self.policy == "relocate":
            action = "relocate"
            hint = "No progress. Check a different location and follow the failure stack."
            query = "\n".join([diag.summary, diag.failed_test, *_frames(diag)])

        tried = ", ".join(f"{path}:{line}" for path, line in sorted(self.tried)[:32])
        diag.evidence = (
            f"Action: {action}. {hint}\nAll edits target the original baseline.\n"
            f"Previous assertion: expected {old.expected[:200]}, got {old.actual[:200]}\n"
            f"Already tried: {tried}\nNew frames: " + "\n".join(frames)
            + f"\nPrevious diff:\n{candidate.diff[:2400]}"
        )
        if comparable:
            self.remaining = remaining
        self.previous = diag
        self.signature = signature
        return action, diag, query
