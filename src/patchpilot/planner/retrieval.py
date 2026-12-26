"""Hierarchical file and symbol retrieval with independent rank channels."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from ..indexer.symbol_index import Symbol, SymbolIndex

WORD = re.compile(r"[A-Za-z_]\w*|\d+")
PATH = re.compile(r"[\w./\\-]+\.py\b")
FRAME = re.compile(r'File "([^"]+\.py)", line (\d+)(?:, in ([\w.]+))?')
CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = set("the and for from that with this when not are was have can should but def self return "
           "import class false true none test tests python".split())


@lru_cache(maxsize=65536)
def split_word(word):
    parts = [word.lower(), *(w.lower() for w in CAMEL.findall(word))]
    return tuple(dict.fromkeys(p for p in parts if len(p) > 1 and p not in STOP))


def tokens(text):
    for word in WORD.findall(text):
        yield from split_word(word)


def bm25(docs, query):
    """Project term counts onto the query vocabulary to bound index memory."""
    counts = {}
    frequencies = Counter()
    terms = set(tokens(query))
    for key, text in docs:
        bag = Counter(tokens(text))
        matches = {t: bag[t] for t in terms.intersection(bag)}
        counts[key] = sum(bag.values()), matches
        frequencies.update(matches.keys())
    n = len(counts)
    avg = sum(length for length, _ in counts.values()) / max(n, 1) or 1
    scores = {}
    for key, (length, matches) in counts.items():
        if matches:
            scale = 1.2 * (0.25 + 0.75 * length / avg)
            scores[key] = sum(
                math.log(1 + (n - frequencies[t] + 0.5) / (frequencies[t] + 0.5))
                * matches[t] * 2.2 / (matches[t] + scale) for t in sorted(matches)
            )
    return scores


def fuse(*channels):
    scores = Counter()
    for channel in channels:
        for rank, key in enumerate(sorted(channel, key=lambda k: (-channel[k], k)), 1):
            if channel[key] > 0:
                scores[key] += 1 / (60 + rank)
    return dict(sorted(scores.items(), key=lambda pair: (-pair[1], pair[0])))


def matches_path(path, query):
    return query == path or query.endswith("/" + path) or path.endswith("/" + query)


@dataclass
class Ranking:
    files: dict
    scores: dict
    symbols: dict
    frames: list
    query: str


def rank(index: SymbolIndex, issue, top_files=5, hint_files=(), hint_symbols=(), tried=()):
    query = issue.replace("\\", "/")
    paths = set(PATH.findall(query)) | set(hint_files or ())
    identifiers = set(WORD.findall(query)) | set(hint_symbols or ())
    identifiers = {i for i in identifiers if i.lower() not in STOP and len(i) > 1}
    frames = [(path, int(line), name) for path, line, name in FRAME.findall(query)]
    exact, stack = {}, {}
    lines = {}

    def documents():
        for path, ext in index.files.items():
            syms = index.symbols_in_file(path)
            explicit = any(matches_path(path, p) for p in paths)
            hits = {s.name for s in syms if s.name in identifiers or s.qualname in (hint_symbols or ())}
            score = 100 * explicit + len(hits)
            if score:
                exact[path] = score
            for i, (filename, line, _) in enumerate(frames, 1):
                if matches_path(path, filename):
                    stack[path] = i
            metadata = "\n".join(s.signature + " " + s.docstring for s in syms)
            yield path, f"{path}\n{metadata}\n{ext.source}"

    lexical = bm25(documents(), query)
    files = fuse(exact, stack, lexical)
    if tried:
        attempted = {path for path, _ in tried}
        files = penalize(files, attempted)
    selected = list(files)[:top_files]
    if not selected:
        selected = sorted(index.files)[:top_files]
    symbols = {}
    exact, stack = {}, {}

    def definitions():
        for path in selected:
            lines[path] = index.files[path].source.splitlines()
            defined = index.symbols_in_file(path)
            # Top-level statements remain searchable even in files without definitions.
            covered = set()
            for sym in defined:
                if not sym.parent:
                    covered.update(range(sym.start_line, sym.end_line + 1))
            module = Symbol(index._module_from_file(path) + ".<module>", "<module>", "module",
                            path, 1, len(lines[path]), "", "")
            for sym in [*defined, module]:
                name = sym.qualname
                if sym.kind == "module":
                    body = "\n".join(line for i, line in enumerate(lines[path], 1) if i not in covered)
                    if not body.strip():
                        continue
                else:
                    end = sym.start_line if sym.kind == "class" else sym.end_line
                    body = "\n".join(lines[path][sym.start_line - 1:end])
                symbols[name] = sym
                if sym.name in identifiers or name in (hint_symbols or ()):
                    exact[name] = 2 if name in (hint_symbols or ()) else 1
                for i, (filename, line, func) in enumerate(frames, 1):
                    if matches_path(path, filename) and sym.start_line <= line <= sym.end_line:
                        if sym.kind != "module" or line not in covered:
                            stack[name] = i + int(sym.name == func)
                yield name, f"{path} {sym.signature} {sym.docstring}\n{body}"

    lexical = bm25(definitions(), query)
    scores = fuse(exact, stack, lexical)
    if tried:
        attempted = {name for name, sym in symbols.items()
                     if any(sym.file == path and sym.start_line <= line <= sym.end_line
                            for path, line in tried)}
        scores = penalize(scores, attempted)
    # Keep path-only reports usable even with no matching definitions.
    if not scores:
        scores = {name: 0.0 for name in list(symbols)[:5]}
    return Ranking(files, scores, symbols, frames, query)


def penalize(scores, attempted):
    adjusted = {k: v * 0.25 if k in attempted else v for k, v in scores.items()}
    return dict(sorted(adjusted.items(), key=lambda pair: (-pair[1], pair[0])))
