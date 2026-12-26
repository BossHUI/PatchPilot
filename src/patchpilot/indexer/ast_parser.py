"""AST parser extracting symbol definitions and call edges.

The parser uses the Python standard-library ``ast`` module by default so the
project works with zero native dependencies. When ``tree-sitter`` is available
it can be enabled for multi-language support via :class:`ASTParser`.
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class RawSymbol:
    """A single definition (function / method / class) discovered in a file."""

    name: str
    kind: str  # "function" | "method" | "class"
    file: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    parent: Optional[str] = None  # enclosing class for methods


@dataclass
class FileExtraction:
    file: str
    symbols: List[RawSymbol] = field(default_factory=list)
    # Preserve receiver expressions and the lexical scope of imports.
    calls: Dict[str, List[str]] = field(default_factory=dict)
    imports: Dict[str, Dict[str, str]] = field(default_factory=dict)
    import_lines: List[Tuple[int, int]] = field(default_factory=list)
    source: str = field(default="", repr=False)


class _PythonVisitor(ast.NodeVisitor):
    def __init__(self, rel_path: str, source_lines: List[str]):
        self.rel_path = rel_path
        self.source_lines = source_lines
        self.extraction = FileExtraction(file=rel_path)
        self._scope_stack: List[str] = []
        self._classes = set()

    @property
    def current_qualname(self) -> str:
        return ".".join(self._scope_stack) if self._scope_stack else "<module>"

    def _docstring(self, node: ast.AST) -> str:
        doc = ast.get_docstring(node)
        return (doc or "").strip().partition("\n")[0]

    def _signature(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
        # Read only header lines. Re-splitting the whole module per symbol is quadratic.
        start = node.lineno - 1
        end = node.body[0].lineno - 1
        lines = self.source_lines[start:max(start + 1, end)]
        return "\n".join(lines).split(":", 1)[0].strip()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        parent = ".".join(self._scope_stack) or None
        kind = "method" if parent in self._classes else "function"
        self._scope_stack.append(node.name)
        qualname = self.current_qualname

        raw = RawSymbol(
            name=node.name,
            kind=kind,
            file=self.rel_path,
            start_line=min([node.lineno, *(d.lineno for d in node.decorator_list)]),
            end_line=getattr(node, "end_lineno", node.lineno),
            signature=self._signature(node),
            docstring=self._docstring(node),
            parent=parent,
        )
        self.extraction.symbols.append(raw)
        self.extraction.calls.setdefault(qualname, [])

        # Visit children to collect calls, then pop scope
        for child in ast.iter_child_nodes(node):
            self.visit(child)
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent = ".".join(self._scope_stack) or None
        self._scope_stack.append(node.name)
        self._classes.add(self.current_qualname)
        raw = RawSymbol(
            name=node.name,
            kind="class",
            file=self.rel_path,
            start_line=min([node.lineno, *(d.lineno for d in node.decorator_list)]),
            end_line=getattr(node, "end_lineno", node.lineno),
            signature=f"class {node.name}",
            docstring=self._docstring(node),
            parent=parent,
        )
        self.extraction.symbols.append(raw)
        for child in ast.iter_child_nodes(node):
            self.visit(child)
        self._scope_stack.pop()

    def visit_Import(self, node):
        self.extraction.import_lines.append((node.lineno, node.end_lineno))
        scope = self.extraction.imports.setdefault(self.current_qualname, {})
        for alias in node.names:
            name = alias.name.split(".")[0]
            scope[alias.asname or name] = alias.name if alias.asname else name

    def visit_ImportFrom(self, node):
        self.extraction.import_lines.append((node.lineno, node.end_lineno))
        scope = self.extraction.imports.setdefault(self.current_qualname, {})
        package = self.rel_path.split("/")[:-node.level] if node.level else []
        for alias in node.names:
            target = [*package, node.module, alias.name]
            scope[alias.asname or alias.name] = ".".join(part for part in target if part)

    def visit_Call(self, node: ast.Call) -> None:
        parts = []
        func = node.func
        while isinstance(func, ast.Attribute):
            parts.append(func.attr)
            func = func.value
        if isinstance(func, ast.Name):
            parts.append(func.id)
            callee = ".".join(reversed(parts))
        else:
            callee = "<dynamic>"
        self.extraction.calls.setdefault(self.current_qualname, []).append(callee)
        self.generic_visit(node)


class ASTParser:
    """Parses a repository into per-file :class:`FileExtraction` objects."""

    def __init__(
        self,
        extensions: Optional[List[str]] = None,
        ignore_dirs: Optional[List[str]] = None,
        use_tree_sitter: bool = False,
    ):
        self.extensions = tuple(extensions or [".py"])
        self.ignore_dirs = set(
            ignore_dirs
            or [".git", "__pycache__", "node_modules", ".venv", "venv", "build", "dist"]
        )
        self.use_tree_sitter = use_tree_sitter
        self._ts_language = None
        if use_tree_sitter:
            self._init_tree_sitter()

    def _init_tree_sitter(self) -> None:
        # Optional path; failures fall back to stdlib ast for Python.
        try:  # pragma: no cover - depends on native install
            import tree_sitter_languages  # type: ignore

            self._ts_language = tree_sitter_languages.get_parser
        except Exception:
            self._ts_language = None

    def parse_file(self, path: str | Path, repo_root: str | Path) -> FileExtraction:
        path = Path(path)
        repo_root = Path(repo_root)
        rel_path = str(path.relative_to(repo_root)).replace(os.sep, "/")
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()
        return self.parse_source(source, rel_path)

    def parse_source(self, source: str, rel_path: str) -> FileExtraction:
        if rel_path.endswith(".py"):
            return self._parse_python(source, rel_path)
        # Non-Python without tree-sitter: return empty extraction
        return FileExtraction(file=rel_path)

    @staticmethod
    def _parse_python(source: str, rel_path: str) -> FileExtraction:
        lines = source.splitlines()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return FileExtraction(file=rel_path, source=source)
        visitor = _PythonVisitor(rel_path, lines)
        visitor.visit(tree)
        visitor.extraction.source = source
        return visitor.extraction

    def parse_repository(self, repo_root: str | Path) -> List[FileExtraction]:
        repo_root = Path(repo_root).resolve()
        results: List[FileExtraction] = []
        for path in self._iter_source_files(repo_root):
            results.append(self.parse_file(path, repo_root))
        return results

    def _iter_source_files(self, repo_root: Path):
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = sorted(d for d in dirnames if d not in self.ignore_dirs)
            for filename in sorted(filenames):
                if filename.endswith(self.extensions):
                    yield Path(dirpath) / filename
