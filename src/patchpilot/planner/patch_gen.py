"""Patch generation: sample candidate fixes and convert them to unified diffs."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from ..indexer.symbol_index import SymbolIndex
from ..llm.client import BudgetExceeded, LLMClient
from ..planner.localizer import LocalizationResult
from ..runner.failure_parser import FailureDiagnosis
from ..runner.test_runner import TestResult
from .edits import InvalidEdit, build_patch


@dataclass
class CandidatePatch:
    patch_id: str
    diff: str
    changed_files: List[str] = field(default_factory=list)
    reasoning: str = ""
    content_hash: str = ""
    applicable: bool = False
    # Filled after running tests
    test_passed: bool = False
    pass_ratio: float = 0.0
    screen: Optional[TestResult] = None
    full: Optional[TestResult] = None
    diagnosis: Optional[FailureDiagnosis] = None


SYSTEM_PROMPT = (
    "You are a senior software engineer. You fix bugs by returning the COMPLETE "
    "corrected file contents. Preserve all unrelated code, formatting and comments. "
    "Make the smallest change that resolves the issue."
)


class PatchGenerator:
    def __init__(self, index: SymbolIndex, llm: LLMClient, edit_format="full"):
        if edit_format not in ("local", "full"):
            raise ValueError("Unknown edit format")
        self.edit_format = edit_format
        self.seen = set()
        self.outcomes = {}
        self.anchor_error = None
        self.index = index
        self.llm = llm

    def generate_candidates(
        self,
        issue_text: str,
        localization: LocalizationResult,
        num_candidates: int = 5,
        diagnosis: Optional[FailureDiagnosis] = None,
        iteration: int = 1,
    ) -> List[CandidatePatch]:
        """Sample N independent fixes in parallel and diff them against originals."""
        self.model_errors = 0
        self.outcomes = {}
        self.anchor_error = None
        if num_candidates < 1:
            return []
        candidates = []
        with ThreadPoolExecutor(max_workers=min(num_candidates, 5)) as pool:
            futures = []
            for seed in range(num_candidates):
                messages = self._build_messages(issue_text, localization, diagnosis, seed)
                futures.append(pool.submit(
                    self.llm.chat_json, messages, candidate_id=f"{iteration}.{seed + 1}"
                ))
            for i, future in enumerate(futures, 1):
                cid = f"{iteration}.{i}"
                try:
                    payload = future.result()
                except BudgetExceeded:
                    self.outcomes[cid] = dict(status="budget")
                    continue
                except json.JSONDecodeError:
                    self.outcomes[cid] = dict(status="invalid")
                    continue
                except Exception:
                    self.model_errors += 1
                    self.outcomes[cid] = dict(status="model_error")
                    continue
                patch = self._payload_to_patch(cid, payload, localization)
                if patch:
                    candidates.append(patch)
        return candidates

    # ---- Prompt construction ---------------------------------------

    def _build_messages(
        self,
        issue_text: str,
        localization: LocalizationResult,
        diagnosis: Optional[FailureDiagnosis],
        seed: int,
    ) -> List[dict]:
        user_parts = [
            f"## Bug report\n{issue_text}\n",
            f"## Relevant code\n{localization.context_text}\n",
        ]
        if any("intervals" in row for row in localization.retrieval):
            user_parts.append("Line numbers and | are display markers. Omit them from output. "
                              "Gaps indicate omitted source. Do not delete unseen code.")
        if diagnosis and diagnosis.summary:
            user_parts.append(
                f"## Previous attempt failed\n{diagnosis.summary}\n"
                f"Failed test: {diagnosis.failed_test}\n"
                f"Assertion: expected {diagnosis.expected}, got {diagnosis.actual}\n"
                f"Hint: {diagnosis.repair_hint}\n{diagnosis.evidence}"
            )
        if self.edit_format == "local":
            system = ("Fix the bug with minimal local edits to existing source files. "
                      "Each search must match exactly once against the ORIGINAL file. "
                      "Include nearby lines to disambiguate. Preserve whitespace. "
                      "Do not overlap edits or edit tests.")
            schema = '{"edits":[{"path":"relative/path.py","search":"exact text","replace":"new text"}]}'
        else:
            system = SYSTEM_PROMPT
            schema = ('{"files": [{"path": "relative/path.py", "content": "<full new file>"}], '
                      '"reasoning": "<one sentence>"}')
        user_parts.append(
            f"## Output\nReturn ONLY JSON with this shape:\n{schema}\n"
            f"You are candidate #{seed + 1}; explore a distinct fix approach."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

    def _payload_to_patch(
        self, patch_id: str, payload: Optional[dict], localization: LocalizationResult
    ) -> Optional[CandidatePatch]:
        try:
            diff, paths, key = build_patch(Path(self.index.repo_root), payload, self.edit_format)
        except InvalidEdit as exc:
            self.outcomes[patch_id] = dict(status="partial" if exc.partial else exc.reason,
                                           reason=exc.reason)
            if exc.reason in ("missing", "ambiguous", "overlap") and not self.anchor_error:
                self.anchor_error = patch_id, exc
            return None
        except (OSError, UnicodeError):
            self.outcomes[patch_id] = dict(status="invalid")
            return None
        if key in self.seen:
            self.outcomes[patch_id] = dict(status="duplicate", content_hash=key)
            return None
        self.seen.add(key)
        self.outcomes[patch_id] = dict(status="valid", content_hash=key)
        return CandidatePatch(patch_id, diff, paths, reasoning=payload.get("reasoning", ""),
                              content_hash=key)
