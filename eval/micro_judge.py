"""Independent controls and grading for trusted offline cases only."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from patchpilot.utils.git_utils import GitUtils

from .micro import CASES


# Correct edits, deliberately wrong edits, visible-only edits, hidden assertions.
CONTROLS = {
    "same-name": (
        {"billing.py": (".lower()", ".strip()")},
        {"accounts.py": (".lower()", ".upper()")},
        {"billing.py": (".lower()", ".strip().lower()")},
        "from billing import normalize\nfrom accounts import normalize as user\n"
        "assert normalize(' A ') == 'A' and user(' A ') == 'a'",
    ),
    "cross-file": (
        {"fees.py": ("price - fee", "price + fee")},
        {"fees.py": ("price - fee", "price * fee")},
        {"fees.py": ("price - fee", "13")},
        "from invoice import total\nfrom fees import charge\nassert total(0) == 3 and charge(8, 2) == 10",
    ),
    "exception": (
        {"counts.py": ("except TypeError:", "except (TypeError, ValueError):")},
        {"counts.py": ("return 0", "return -1")},
        {"counts.py": ("except TypeError:", "except ValueError:")},
        "from counts import parse_count\nassert parse_count(None) == 0 and parse_count('42') == 42",
    ),
    "boundary": (
        {"ages.py": ("age > minimum", "age >= minimum")},
        {"ages.py": ("age > minimum", "age < minimum")},
        {"ages.py": ("age > minimum", "True")},
        "from ages import eligible\nassert not eligible(17) and eligible(4, 4) and eligible(25)",
    ),
    "linked": (
        {"writer.py": ("+ 1", "+ 2"), "reader.py": ("- 1", "- 2")},
        {"writer.py": ("+ 1", "+ 3")},
        {"writer.py": ("+ 1", "+ 2")},
        "from reader import decode\nfrom writer import encode\nassert decode(encode(-3)) == -3",
    ),
}


def grade(name, patch):
    _, files, visible = CASES[name]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, source in files.items():
            (root / path).write_bytes(source.encode())
        if patch and not GitUtils(root).apply_patch(patch):
            raise ValueError("Inapplicable control or prediction")
        for test in (visible, CONTROLS[name][-1]):
            code = "import sys; sys.path.insert(0, '.');\n" + test
            proc = subprocess.run([sys.executable, "-IB", "-c", code], cwd=root,
                                  capture_output=True, timeout=10)
            if proc.returncode == 1:
                return test != visible, False
            proc.check_returncode()
        return True, True


def validate():
    outcomes = {}
    for name, (correct, wrong, shallow, _) in CONTROLS.items():
        files = CASES[name][1]
        checks = {}
        for label, edits, expected in (
            ("empty", {}, (False, False)), ("gold", correct, (True, True)),
            ("wrong", wrong, (False, False)), ("visible_only", shallow, (True, False)),
        ):
            diff = "".join(GitUtils.make_unified_diff(path, files[path], files[path].replace(*edit))
                           for path, edit in edits.items())
            actual = grade(name, diff)
            if actual != expected:
                raise RuntimeError(f"Grader check failed for {name}/{label}: {actual}")
            checks[label] = actual
        outcomes[name] = checks
    return outcomes
