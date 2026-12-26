"""Structured pytest evidence and container lifecycle checks."""
import subprocess

import pytest

from patchpilot.runner.test_runner import TestRunner


@pytest.mark.parametrize("body,code", [
    ("", 5),
    ("def test_broken(:\n", 2),
    ("def test_skipped():\n    import pytest\n    pytest.skip('unavailable')\n", 0),
])
def test_invalid_suite(tmp_path, body, code):
    (tmp_path / "test_case.py").write_text(body)
    result = TestRunner(tmp_path).run(stage="baseline")
    assert result.exit_code == code and not result.passed
    assert result.duration > 0 and result.stage == "baseline"
    assert result.environment_error or result.skipped


def test_early_stop_only_for_screen(tmp_path):
    (tmp_path / "test_case.py").write_text(
        "def test_one(): assert False\n"
        "def test_two(): assert False\n"
        "def test_three(): pass\n"
    )
    runner = TestRunner(tmp_path, extra_args="--maxfail 1 -q")
    screen = runner.run(stage="screen")
    assert not screen.complete and screen.failures == 1 and not screen.passed
    full = runner.run()
    assert full.complete and full.exit_code == 1 and full.failures == 2
    assert full.total == len(full.test_ids) == 3 and full.pass_ratio == 1 / 3
    assert len(full.failed_tests) == 2 and not full.passed


@pytest.mark.parametrize("error", [None, FileNotFoundError("missing command"),
                                   subprocess.TimeoutExpired("pytest", 1)])
def test_no_structured_evidence(tmp_path, monkeypatch, error):
    def run(cmd, **kwargs):
        if error:
            raise error
        return subprocess.CompletedProcess(cmd, 0, "42 passed", "")

    monkeypatch.setattr(subprocess, "run", run)
    result = TestRunner(tmp_path).run()
    assert result.environment_error and not result.passed and not result.complete


def test_docker_timeout_checks_container(tmp_path, monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, b"still-alive" if cmd[1] == "ps" else b"")

    monkeypatch.setattr(subprocess, "run", run)
    result = TestRunner(tmp_path, use_docker=True).run()
    start, cleanup, verify = calls
    name = start[start.index("--name") + 1]
    assert {"--network=none", "--cpus=2", "--memory=2g", "--pids-limit=256"} <= set(start)
    assert cleanup == ["docker", "rm", "-f", name]
    assert verify[1] == "ps" and name in verify[-1]
    assert not result.passed and "still running" in result.environment_error
