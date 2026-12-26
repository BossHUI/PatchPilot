"""Bug localization: prune the repo to a minimal relevant context set."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

from ..indexer.call_graph import CallGraph
from ..indexer.symbol_index import Symbol, SymbolIndex
from ..llm.client import BudgetExceeded, LLMClient, estimate_tokens


@dataclass
class LocalizationResult:
    seed_symbols: List[str] = field(default_factory=list)  # qualnames
    relevant_qualnames: Set[str] = field(default_factory=set)
    relevant_files: List[str] = field(default_factory=list)
    context_text: str = ""
    notes: str = ""
    retrieval: List[dict] = field(default_factory=list)


class BugLocalizer:
    def __init__(
        self,
        index: SymbolIndex,
        call_graph: CallGraph,
        llm: Optional[LLMClient] = None,
        caller_depth: int = 2,
        callee_depth: int = 1,
        context_tokens: Optional[int] = None,
    ):
        self.index = index
        self.call_graph = call_graph
        self.llm = llm
        self.caller_depth = caller_depth
        self.callee_depth = callee_depth
        self.context_tokens = context_tokens

    def localize(
        self,
        issue_text: str,
        hint_files: Optional[List[str]] = None,
        hint_symbols: Optional[List[str]] = None,
    ) -> LocalizationResult:
        seeds = self._seed_symbols(issue_text, hint_files, hint_symbols)
        relevant: Set[str] = set(seeds)
        for qualname in seeds:
            relevant |= self.call_graph.neighborhood(
                qualname, self.caller_depth, self.callee_depth
            )

        files = sorted({self.index.get(q).file for q in relevant if self.index.get(q)})
        context, retrieval = self._assemble_context(relevant, files)
        return LocalizationResult(
            seed_symbols=seeds,
            relevant_qualnames=relevant,
            relevant_files=files,
            context_text=context,
            retrieval=retrieval,
            notes=f"{len(relevant)} symbols across {len(files)} file(s)",
        )

    # ---- Seeding ----------------------------------------------------

    def _seed_symbols(
        self,
        issue_text: str,
        hint_files: Optional[List[str]],
        hint_symbols: Optional[List[str]],
    ) -> List[str]:
        seeds: List[str] = []

        # Explicit symbol hints first
        for name in hint_symbols or []:
            resolved = self.index.resolve_best(name)
            if resolved:
                seeds.append(resolved.qualname)

        # Traceback frames: `File ".../x.py", line N, in func`
        for func in re.findall(r"in ([A-Za-z_][A-Za-z0-9_]*)", issue_text):
            resolved = self.index.resolve_best(func)
            if resolved and resolved.qualname not in seeds:
                seeds.append(resolved.qualname)

        # Hint files: take all symbols defined in them
        for file_path in hint_files or []:
            for sym in self.index.symbols_in_file(file_path):
                if sym.qualname not in seeds:
                    seeds.append(sym.qualname)

        # Identifier-like tokens in the issue matched against symbol names
        if len(seeds) < 2:
            tokens = dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", issue_text))
            for token in tokens:
                resolved = self.index.resolve_best(token)
                if resolved and resolved.qualname not in seeds:
                    seeds.append(resolved.qualname)
                if len(seeds) >= 5:
                    break

        # Fallback: LLM picks the seed from a symbol listing
        if not seeds and self.llm and self.llm.available:
            seeds = self._llm_seed(issue_text)

        return seeds or self._fallback_first_symbols()

    def _llm_seed(self, issue_text: str) -> List[str]:
        listing = "\n".join(s.qualname for s in self.index.all_symbols()[:200])
        messages = [
            {"role": "system", "content": "You pick the function most likely responsible for a bug."},
            {
                "role": "user",
                "content": f"Symbols:\n{listing}\n\nIssue:\n{issue_text}\n\n"
                "Return JSON {\"qualname\": \"...\"}.",
            },
        ]
        try:
            data = self.llm.chat_json(messages, max_tokens=200)
            resolved = self.index.get(data.get("qualname", ""))
            return [resolved.qualname] if resolved else []
        except BudgetExceeded:
            raise
        except Exception:
            return []

    def _fallback_first_symbols(self) -> List[str]:
        syms = [s.qualname for s in self.index.all_symbols() if s.kind in ("function", "method")]
        return syms[:3]

    # ---- Context assembly ------------------------------------------

    def _assemble_context(self, qualnames: Set[str], files: List[str]) -> tuple[str, list]:
        parts = []
        retrieval = []
        for path in files:
            header = f"# File: {path}"
            for sym in self.index.symbols_in_file(path):
                if sym.qualname not in qualnames:
                    continue
                snippet = sym.snippet(self.index.repo_root).rstrip()
                if sym.kind == "class":
                    snippet = snippet.split("\n", 1)[0]
                prefix = [header] if header else []
                tokens = estimate_tokens(snippet)
                if self.context_tokens is not None:
                    size = estimate_tokens("\n".join([*parts, *prefix, snippet]) + "\n")
                    if size > self.context_tokens:
                        snippet = ""
                if snippet:
                    parts.extend([*prefix, snippet])
                    header = ""
                retrieval.append(dict(
                    rank=len(retrieval) + 1, path=path, symbol=sym.qualname,
                    start=sym.start_line, end=sym.end_line,
                    included_end=sym.start_line + snippet.count("\n") if snippet else None,
                    tokens=tokens, included_tokens=tokens if snippet else 0, source="heuristic",
                ))
            if not header:
                parts.append("")
        return "\n".join(parts), retrieval
