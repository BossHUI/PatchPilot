"""Small, trusted source snapshots. Only these files enter the agent checkout."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

from patchpilot.experiments import Task, digest
from patchpilot.runner.workspace import git


CASES = {
    "same-name": (
        "Billing normalize should trim surrounding whitespace and preserve letter case.",
        {"accounts.py": "def normalize(value):\n    return value.strip().lower()\n",
         "billing.py": "def normalize(value):\n    return value.lower()\n"},
        "from billing import normalize\nassert normalize(' ab ') == 'ab'",
    ),
    "cross-file": (
        "The total invoice combines the price with its fee, but the amount is too small.",
        {"invoice.py": "def total(price):\n    from fees import charge\n    return charge(price, 3)\n",
         "fees.py": "def charge(price, fee):\n    return price - fee\n"},
        "from invoice import total\nassert total(10) == 13",
    ),
    "exception": (
        "parse_count should return zero for invalid text and missing values.",
        {"counts.py": "def parse_count(value):\n    try:\n        return int(value)\n    except TypeError:\n        return 0\n"},
        "from counts import parse_count\nassert parse_count('bad') == 0",
    ),
    "boundary": (
        "eligible should include applicants exactly at the minimum age.",
        {"ages.py": "def eligible(age, minimum=18):\n    return age > minimum\n"},
        "from ages import eligible\nassert eligible(18)",
    ),
    "linked": (
        "Both encode and decode must use the new offset of two and stay inverses.",
        {"writer.py": "def encode(n):\n    return n + 1\n",
         "reader.py": "def decode(n):\n    return n - 1\n"},
        "from writer import encode\nassert encode(5) == 7",
    ),
}


def tasks():
    return [Task(name, "micro/" + name, digest(files), issue, "micro")
            for name, (issue, files, _) in CASES.items()]


def prepare(task, root):
    files = CASES[task.instance_id][1]
    if digest(files) != task.base_commit:
        raise ValueError("Micro snapshot changed")
    for path, source in files.items():
        (root / path).write_bytes(source.encode())


def commit_snapshot(root):
    git(root, "init", "-q")
    git(root, "-c", "core.autocrlf=false", "add", ".")
    git(root, "-c", "user.name=PatchPilot", "-c", "user.email=task@localhost",
        "commit", "-qm", "Base snapshot")


def offline_response(*, messages, **kwargs):
    """Tiny deterministic transport for testing the pipeline. No task ID or grader inputs."""
    text = messages[-1]["content"].split("## Relevant code\n", 1)[1].split("## Output")[0]
    edits = []
    for path, source in re.findall(r"# File: ([^\n]+)\n(.*?)(?=\n# File: |\Z)", text, re.S):
        original = source.rstrip() + "\n"
        content = (original.replace(" > ", " >= ").replace(" - fee", " + fee")
                   .replace("except TypeError:", "except ValueError:")
                   .replace(".lower()", "").replace(" + 1\n", " + 2\n"))
        if content != original:
            edits.append(dict(path=path, content=content))
    message = SimpleNamespace(content=json.dumps({"files": edits}))
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])
