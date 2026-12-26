"""Build source windows with line numbers and charge overlapping ranges only once."""
from __future__ import annotations

import ast
import textwrap
from collections import defaultdict
from itertools import groupby

from .retrieval import matches_path, tokens


def ranges(numbers):
    for _, group in groupby(enumerate(sorted(numbers)), key=lambda pair: pair[1] - pair[0]):
        lines = [item[1] for item in group]
        yield lines[0], lines[-1]


def header(lines, symbol):
    for end in range(symbol.start_line, symbol.end_line + 1):
        text = lines[end - 1].strip().split("#", 1)[0].rstrip()
        if not text.startswith("@") and (text.endswith(":") or ": " in text and ")" in text.split(": ")[0]):
            return set(range(symbol.start_line, end + 1))
    return {symbol.start_line}


def render(lines, numbers):
    return "\n".join(f"{i:>5} | {lines[i-1]}" for i in sorted(numbers))


def focused(lines, symbol, ranking, limit, count):
    """Prefer the innermost enclosing statement at the most relevant source line."""
    start, end = symbol.start_line, symbol.end_line
    terms = set(tokens(ranking.query))
    focus = next((line for path, line, _ in reversed(ranking.frames)
                  if matches_path(symbol.file, path) and start <= line <= end), None)
    if not focus:
        focus = max(range(start, end + 1),
                    key=lambda i: len(terms.intersection(tokens(lines[i - 1]))))
    try:
        tree = ast.parse(textwrap.dedent("\n".join(lines[start - 1:end])))
    except (SyntaxError, ValueError):
        tree = ast.Module(body=[], type_ignores=[])
    blocks = [(node.lineno + start - 1, node.end_lineno + start - 1)
              for node in ast.walk(tree) if isinstance(node, ast.stmt)
              and node.lineno <= focus - start + 1 <= node.end_lineno]
    for a, b in sorted(blocks, key=lambda pair: pair[0] - pair[1]):
        if count(render(lines, range(a, b + 1))) <= limit:
            return set(range(a, b + 1))
    return set(range(max(start, focus - 3), min(end, focus + 3) + 1))


def window(index, ranking, symbol, lines, limit, count, dependency):
    if symbol.kind == "module":
        numbers = focused(lines, symbol, ranking, limit, count)
    elif dependency or symbol.kind == "class":
        numbers = header(lines, symbol)
    else:
        numbers = set(range(symbol.start_line, symbol.end_line + 1))
        if count(render(lines, numbers)) > limit:
            numbers = focused(lines, symbol, ranking, limit, count) | header(lines, symbol)
    parent = symbol.parent
    while parent:
        owner = index.get(index._module_from_file(symbol.file) + "." + parent)
        if owner:
            numbers.update(header(lines, owner))
        parent = parent.rpartition(".")[0]
    ext = index.files[symbol.file]
    identifiers = set(tokens(render(lines, numbers)))
    for a, b in ext.import_lines:
        if a not in numbers and identifiers.intersection(tokens("\n".join(lines[a-1:b]))):
            numbers.update(range(a, b + 1))
    return numbers


def select(index, ranking, scores, sources, budget, count):
    """Reserve the top edit, then greedily maximize novel relevance per token."""
    lines, pending, trace = {}, {}, []
    selected = defaultdict(set)
    sections = {}
    order = []
    for position, (name, score) in enumerate(scores.items(), 1):
        sym = ranking.symbols.get(name) or index.get(name)
        if not sym:
            continue
        path = sym.file
        reason = sources.get(name, "lexical")
        row = dict(rank=position, symbol=name, path=path, start=sym.start_line, end=sym.end_line,
                   score=score, source=reason, included_end=None, intervals=[], tokens=0,
                   included_tokens=0)
        trace.append(row)
        if position > 64:
            continue
        if path not in lines:
            lines[path] = index.files[path].source.splitlines()
        numbers = window(index, ranking, sym, lines[path], max(1, budget // 2), count,
                         reason != "lexical" and position != 1)
        row["tokens"] = count(render(lines[path], numbers))
        pending[name] = (path, numbers, row)

    def section(path, numbers):
        return f"# File: {path}\n" + render(lines[path], numbers)

    def context(parts):
        return "\n\n".join(parts.values())

    costs = {}
    while pending:
        winner = None
        best = -1
        for name, (path, numbers, row) in list(pending.items()):
            new = numbers - selected[path]
            if not new:
                del pending[name]
                continue
            if name not in costs:
                costs[name] = count(render(lines[path], new)) + (0 if path in sections else count(path) + 4)
            extra = costs[name]
            value = row["score"] * len(new) / len(numbers) / max(extra, 1)
            if value > best:
                winner, best = name, value
            if not order and row["rank"] == 1:
                break
        if winner is None:
            break
        path, numbers, row = pending.pop(winner)
        merged = selected[path] | numbers
        trial = {**sections, path: section(path, merged)}
        total = count(context(trial))
        if total > budget and row["rank"] == 1:
            # Imports or enclosing signatures can exceed the entire budget.
            # Retry the anchor with only the matching statement and its header.
            sym = ranking.symbols.get(winner) or index.get(winner)
            source = lines[path]
            bare = focused(source, sym, ranking, max(1, budget // 2), count)
            signature = set() if sym.kind == "module" else header(source, sym)
            for subset in (bare | signature, bare):
                trial = {path: section(path, subset)}
                total = count(context(trial))
                if total <= budget:
                    numbers = merged = subset
                    break
        if total > budget:
            continue
        row.update(included_tokens=total - count(context(sections)), included_end=max(numbers),
                   intervals=list(ranges(numbers)), selection=len(order) + 1)
        for other, (candidate_path, _, _) in pending.items():
            if candidate_path == path:
                costs.pop(other, None)
        selected[path] = merged
        sections = trial
        order.append(winner)
    return context(sections), trace, order
