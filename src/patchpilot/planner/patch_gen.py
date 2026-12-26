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
from ..utils.git_utils import GitUtils
from ..runner.workspace import editable


@dataclass
class CandidatePatch:
    patch_id: str
    diff: str
    changed_files: List[str] = field(default_factory=list)
    reasoning: str = ""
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
    def __init__(self, index: SymbolIndex, llm: LLMClient):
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
                try:
                    payload = future.result()
                except (BudgetExceeded, json.JSONDecodeError):
                    continue
                except Exception:
                    self.model_errors += 1
                    continue
                patch = self._payload_to_patch(f"{iteration}.{i}", payload, localization)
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
                f"Hint: {diagnosis.repair_hint}\n"
            )
        user_parts.append(
            "## Output\nReturn ONLY JSON with this shape:\n"
            '{"files": [{"path": "relative/path.py", "content": "<full new file>"}], '
            '"reasoning": "<one sentence>"}\n'
            f"You are candidate #{seed + 1}; explore a distinct fix approach."
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

    def _payload_to_patch(
        self, patch_id: str, payload: Optional[dict], localization: LocalizationResult
    ) -> Optional[CandidatePatch]:
        if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
            return None
        root = Path(self.index.repo_root)
        edits = {}
        for item in payload["files"]:
            if not isinstance(item, dict):
                return None
            path, content = item.get("path"), item.get("content")
            if not isinstance(path, str) or not isinstance(content, str) or not content:
                return None
            path = path.replace("\\", "/")
            if not editable(root, path) or path in edits or "\x00" in content:
                return None
            edits[path] = content.replace("\r\n", "\n")

        diffs = {}
        for path, content in edits.items():
            try:
                original = (root / path).read_text(encoding="utf-8")
            except (UnicodeError, OSError):
                return None
            if original != content:
                diffs[path] = GitUtils.make_unified_diff(path, original, content)
        if not diffs:
            return None
        return CandidatePatch(patch_id, "".join(diffs.values()), list(diffs),
                              reasoning=payload.get("reasoning", ""))
