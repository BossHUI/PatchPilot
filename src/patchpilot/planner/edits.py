"""Validate a batch against one immutable snapshot before constructing any diff."""
from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

from ..experiments import digest
from ..runner.workspace import editable
from ..utils.git_utils import GitUtils


class InvalidEdit(ValueError):
    def __init__(self, reason, path="", search=""):
        super().__init__(reason)
        self.reason = reason
        self.path = path
        self.search = search
        self.partial = False


def _read(root, path):
    text = (root / path).read_bytes().decode("utf-8")
    if "\x00" in text:
        raise InvalidEdit("binary")
    # Git applies patches to the canonical representation when autocrlf is active.
    if "\r\n" in text and (root / ".git").exists():
        info = GitUtils(root)._run("ls-files", "--eol", "--", path, check=False)
        if info.stdout.startswith("i/lf "):
            text = text.replace("\r\n", "\n")
    return text


def _span(original, item, path):
    search, replacement = item.get("search"), item.get("replace")
    if not isinstance(search, str) or not search or not isinstance(replacement, str):
        raise InvalidEdit("invalid")
    if "\x00" in search or "\x00" in replacement:
        raise InvalidEdit("invalid")
    # Match LF model text to either checkout style, preserving untouched bytes.
    search = search.replace("\r\n", "\n")
    normalized = original.replace("\r\n", "\n")
    start = normalized.find(search)
    if start < 0:
        raise InvalidEdit("missing", path, search)
    if normalized.find(search, start + 1) >= 0:
        raise InvalidEdit("ambiguous", path, search)
    end = start + len(search)
    if "\r\n" in original:
        # Translate offsets back to the original, including mixed line endings.
        breaks = [m.start() - i for i, m in enumerate(re.finditer("\r\n", original))]
        start += bisect_left(breaks, start)
        end += bisect_left(breaks, end)
    newline = "\r\n" if "\r\n" in original else "\n"
    return start, end, replacement.replace("\r\n", "\n").replace("\n", newline)


def build_patch(root: Path, payload, edit_format):
    local = edit_format == "local"
    items = payload.get("edits" if local else "files") if isinstance(payload, dict) else None
    if not isinstance(items, list) or ("files" in payload and "edits" in payload):
        raise InvalidEdit("invalid")
    originals, spans = {}, defaultdict(list)
    errors = []
    for item in items:
        try:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise InvalidEdit("invalid")
            path = item["path"].replace("\\", "/")
            if not editable(root, path):
                raise InvalidEdit("path")
            if path not in originals:
                originals[path] = _read(root, path)
            source = originals[path]
            if local:
                span = _span(source, item, path)
            else:
                content = item.get("content")
                if not isinstance(content, str) or not content or "\x00" in content or spans[path]:
                    raise InvalidEdit("invalid")
                newline = "\r\n" if "\r\n" in source else "\n"
                span = 0, len(source), content.replace("\r\n", "\n").replace("\n", newline)
            spans[path].append(span)
        except InvalidEdit as exc:
            errors.append(exc)
    if errors:
        errors[0].partial = any(spans.values())
        raise errors[0]

    changes = {}
    for path, blocks in sorted(spans.items()):
        cursor, pieces = 0, []
        for start, end, replacement in sorted(blocks):
            if start < cursor:
                raise InvalidEdit("overlap", path)
            pieces.extend([originals[path][cursor:start], replacement])
            cursor = end
        pieces.append(originals[path][cursor:])
        result = "".join(pieces)
        if result != originals[path]:
            changes[path] = result
    if not changes:
        raise InvalidEdit("empty")
    diff = "".join(GitUtils.make_unified_diff(path, originals[path], text)
                   for path, text in changes.items())
    return diff, list(changes), digest(changes)
