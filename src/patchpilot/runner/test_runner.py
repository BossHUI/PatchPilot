"""Run pytest with structured results, locally or in a prepared container."""
from __future__ import annotations

import shlex
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class TestResult:
    passed: bool
    total: int = 0
    failures: int = 0
    errors: int = 0
    pass_ratio: float = 0.0
    stdout: str = ""
    failed_tests: List[str] = field(default_factory=list)
    duration: float = 0.0
    exit_code: Optional[int] = None
    stage: str = "full"
    test_ids: List[str] = field(default_factory=list)
    environment_error: str = ""
    complete: bool = False
    skipped: List[str] = field(default_factory=list)


class TestRunner:
    def __init__(
        self,
        repo_root: str | Path,
        framework: str = "pytest",
        use_docker: bool = False,
        docker_image: str = "patchpilot-tests:local",
        timeout: int = 120,
        extra_args: str = "-x -q",
    ):
        self.repo_root = Path(repo_root).resolve()
        self.framework = framework
        self.use_docker = use_docker
        self.docker_image = docker_image
        self.timeout = timeout
        self.extra_args = extra_args

    def run(self, test_targets: Optional[List[str]] = None, *, stage: str = "full") -> TestResult:
        run_id = "patchpilot-" + uuid.uuid4().hex
        xml = self.repo_root / (run_id + ".xml")
        args = shlex.split(self.extra_args)
        if stage != "screen":
            # Last occurrence overrides -x and --maxfail from config or PYTEST_ADDOPTS.
            args.append("--maxfail=0")
        args.extend(["--rootdir=.", "--confcutdir=.", "--tb=short", "--color=no", "--junitxml=" + xml.name])
        args.extend(test_targets or [])
        if self.use_docker:
            cmd = [
                "docker", "run", "--name", run_id, "--rm", "--network=none",
                "--cpus=2", "--memory=2g", "--pids-limit=256",
                "-v", f"{self.repo_root}:/work", "-w", "/work",
                self.docker_image, "python", "-m", "pytest", *args,
            ]
        else:
            cmd = [sys.executable, "-m", "pytest", *args]

        started = time.monotonic()
        result = TestResult(False, stage=stage)
        try:
            proc = subprocess.run(
                cmd, cwd=self.repo_root, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=self.timeout,
            )
            result.stdout = proc.stdout + "\n" + proc.stderr
            result.exit_code = proc.returncode
            if proc.returncode not in (0, 1):
                result.environment_error = f"pytest or runner exited with {proc.returncode}"
            self._read_report(xml, result)
        except subprocess.TimeoutExpired:
            result.environment_error = f"Timeout after {self.timeout}s"
            if self.use_docker:
                try:
                    subprocess.run(["docker", "rm", "-f", run_id], capture_output=True, timeout=10)
                    running = subprocess.run(
                        ["docker", "ps", "-q", "--filter", f"name=^/{run_id}$"],
                        capture_output=True, timeout=10, check=True,
                    )
                    if running.stdout.strip():
                        result.environment_error += ". Container still running."
                except (OSError, subprocess.SubprocessError):
                    result.environment_error += ". Container cleanup unconfirmed."
        except (ET.ParseError, OSError, ValueError) as exc:
            result.environment_error = result.environment_error or str(exc)
        finally:
            result.duration = time.monotonic() - started
            xml.unlink(missing_ok=True)
        return result

    @staticmethod
    def _read_report(xml: Path, result: TestResult) -> None:
        cases = ET.parse(xml).findall(".//testcase")
        for case in cases:
            case_id = f"{case.get('classname')}::{case.get('name')}"
            result.test_ids.append(case_id)
            if case.find("skipped") is not None:
                result.skipped.append(case_id)
            if case.find("failure") is not None:
                result.failures += 1
                result.failed_tests.append(case_id)
            if case.find("error") is not None:
                result.errors += 1
                result.failed_tests.append(case_id)
        result.total = len(cases)
        if not cases:
            result.environment_error = "No tests collected"
        if result.errors:
            result.environment_error = "Test collection or execution error"
        result.complete = not result.environment_error and "stopping after" not in result.stdout
        if result.complete:
            passed = result.total - result.failures - len(result.skipped)
            result.pass_ratio = passed / result.total
            result.passed = result.exit_code == 0 and passed > 0 and not result.failures


class FailureTestExtractor:
    @staticmethod
    def collect(output: str) -> List[str]:
        names: List[str] = []
        for line in output.splitlines():
            line = line.strip()
            if line.startswith("FAILED"):
                names.append(line.split()[1])
        return names


class SummaryExtractor:
    """Parse the trailing pytest summary line, e.g. '5 passed, 2 failed in 1.2s'."""

    @staticmethod
    def parse(output: str) -> tuple[int, int, int]:
        import re

        total = failed = errors = 0
        # Scan from the end; the summary is the last line mentioning counts.
        for line in reversed(output.splitlines()):
            line = line.strip()
            counts = {}
            for kind in ("passed", "failed", "error"):
                m = re.search(rf"(\d+)\s+{kind}", line)
                if m:
                    counts[kind] = int(m.group(1))
            if not counts:
                continue
            total = sum(counts.values())
            failed = counts.get("failed", 0)
            errors = counts.get("error", 0)
            break
        return total, failed, errors
