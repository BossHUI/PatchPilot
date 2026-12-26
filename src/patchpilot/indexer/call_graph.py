"""Call graph built on NetworkX, mapping caller qualnames to resolved callees."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Set

import networkx as nx

from .ast_parser import ASTParser, FileExtraction
from .symbol_index import SymbolIndex


class CallGraph:
    """Directed graph: edge caller -> callee (both qualnames)."""

    def __init__(self, index: SymbolIndex, include_low_confidence: bool = False):
        self.index = index
        self.include_low_confidence = include_low_confidence
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(sorted(s.qualname for s in index.all_symbols()))
        self.resolutions = []

    def _resolve(self, ext, caller, name):
        module = self.index._module_from_file(ext.file)
        root, _, rest = name.partition(".")
        if name == "<dynamic>":
            return [], 0.0, "dynamic"
        scopes = caller.split(".")
        while scopes:
            binding = ext.imports.get(".".join(scopes), {}).get(root)
            if binding:
                break
            scopes.pop()
        binding = binding or ext.imports.get("<module>", {}).get(root)
        if binding:
            target = binding + ("." + rest if rest else "")
            if self.index.get(target):
                return [target], 1.0, "import"
            if self.index.get("src." + target):
                return ["src." + target], 1.0, "import"
            return [], 0.0, "external"
        if root in ("self", "cls") and rest:
            owner = caller.split(".")[:-1]
            while owner:
                prefix = ".".join([module, *owner])
                symbol = self.index.get(prefix)
                if symbol and symbol.kind == "class":
                    target = f"{prefix}.{rest}"
                    if self.index.get(target):
                        return [target], 1.0, "method"
                    break
                owner.pop()
            return [], 0.0, "unknown_receiver"
        target = f"{module}.{name}"
        if self.index.get(target):
            return [target], 0.95, "module"
        if rest:
            return [], 0.0, "unknown_receiver"
        matches = sorted(s.qualname for s in self.index.find_by_name(name) if not s.parent)
        if not matches:
            return [], 0.0, "unknown"
        return matches, 0.4 / len(matches), "ambiguous" if len(matches) > 1 else "bare"

    def add_extraction(self, extraction: FileExtraction) -> None:
        module = self.index._module_from_file(extraction.file)
        for caller, calls in extraction.calls.items():
            source = f"{module}.{caller}"
            if not self.index.get(source):
                continue
            for name in calls:
                targets, confidence, reason = self._resolve(extraction, caller, name)
                self.resolutions.append(dict(caller=source, call=name, candidates=targets,
                                             confidence=confidence, reason=reason))
                if confidence < 0.5 and not self.include_low_confidence:
                    continue
                for target in targets:
                    prior = self.graph.get_edge_data(source, target, {}).get("weight", 0)
                    if confidence > prior:
                        self.graph.add_edge(source, target, weight=confidence, reason=reason)

    # ---- Queries ----------------------------------------------------

    def callers(self, qualname: str) -> List[str]:
        """Upstream: who calls this symbol."""
        if qualname not in self.graph:
            return []
        return sorted(self.graph.predecessors(qualname))

    def callees(self, qualname: str) -> List[str]:
        """Downstream: symbols this one calls."""
        if qualname not in self.graph:
            return []
        return sorted(self.graph.successors(qualname))

    def upstream(self, qualname: str, depth: int = 2) -> Set[str]:
        """All transitive callers within ``depth`` hops (excludes self)."""
        visited: Set[str] = set()
        frontier = {qualname}
        for _ in range(depth):
            nxt: Set[str] = set()
            for node in frontier:
                nxt.update(self.callers(node))
            nxt -= visited
            nxt.discard(qualname)
            visited |= nxt
            frontier = nxt
        return visited

    def downstream(self, qualname: str, depth: int = 1) -> Set[str]:
        visited: Set[str] = set()
        frontier = {qualname}
        for _ in range(depth):
            nxt: Set[str] = set()
            for node in frontier:
                nxt.update(self.callees(node))
            nxt -= visited
            nxt.discard(qualname)
            visited |= nxt
            frontier = nxt
        return visited

    def neighborhood(self, qualname: str, caller_depth: int = 2, callee_depth: int = 1) -> Set[str]:
        nodes: Set[str] = {qualname}
        nodes |= self.upstream(qualname, caller_depth)
        nodes |= self.downstream(qualname, callee_depth)
        return nodes

    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    @classmethod
    def build(
        cls,
        repo_root: str | Path,
        index: Optional[SymbolIndex] = None,
        parser: Optional[ASTParser] = None,
    ) -> "CallGraph":
        parser = parser or ASTParser()
        extractions = parser.parse_repository(repo_root)
        index = index or SymbolIndex.build(repo_root, parser, extractions)
        graph = cls(index)
        for ext in extractions:
            graph.add_extraction(ext)
        return graph
