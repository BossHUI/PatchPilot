"""Offline repair through real Git, localization and pytest."""
import shutil
import subprocess
from pathlib import Path

import pytest

from patchpilot.agent import FixAgent
from patchpilot.runner.test_runner import TestRunner
from patchpilot.utils.config import load_config

SAMPLE = Path(__file__).parent / "fixtures/sample_repo"
SOURCE = "src/calculator.py"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(SAMPLE, root, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    return root


def response(repo, divisor):
    source = (repo / SOURCE).read_text()
    content = source.replace(", new_value) *", f", {divisor}) *")
    return {"files": [{"path": SOURCE, "content": content}]}


def offline(repo, monkeypatch, answers, limit=4):
    cfg = load_config()
    cfg["agent"].update(num_candidates=1, max_iterations=limit)
    agent = FixAgent(repo, cfg)
    prompts = []
    replies = iter(answers)

    def chat(messages, **kwargs):
        prompts.append(messages[-1]["content"])
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(agent.llm, "chat_json", chat)
    return agent, prompts


def test_retry_with_assertion(repo, monkeypatch):
    wrong = response(repo, "new_value + 1")
    right = response(repo, "old_value")
    right["files"][0]["content"] += "\n# " + "longer correction " * 60 + "\n"
    agent, prompts = offline(repo, monkeypatch, [wrong, right])
    report = agent.fix("growth_rate")
    assert report.success and report.applied and report.visible_passed
    assert report.resolved is None
    assert report.iterations == len(prompts) == 2
    assert "49.504950" in prompts[1] and "test_growth_rate_doubles" in prompts[1]
    assert report.best_patch is report.history[1]
    assert (repo / SOURCE).read_text() == right["files"][0]["content"]
    result = TestRunner(repo).run()
    assert result.passed and result.total == 5


@pytest.mark.parametrize("limit", [1, 4])
def test_iteration_limit(repo, monkeypatch, limit):
    answers = [response(repo, f"new_value + {i}") for i in range(1, limit + 1)]
    agent, prompts = offline(repo, monkeypatch, answers, limit)
    report = agent.fix("growth_rate")
    assert report.iterations == len(prompts) == report.candidates_tested == limit
    assert [p.patch_id for p in report.history] == [f"{i}.1" for i in range(1, limit + 1)]
    assert not report.success and report.best_patch is None
    assert "max iterations" in report.stop_reason


def snapshot(repo):
    return (git(repo, "rev-parse", "HEAD"), git(repo, "write-tree"),
            git(repo, "status", "--porcelain"), git(repo, "diff"),
            (repo / "sentinel").read_bytes())


def test_task_state_and_dirty_workspace(repo, monkeypatch):
    wrong = response(repo, "new_value + 1")
    right = response(repo, "old_value")
    (repo / SOURCE).write_text("# staged sentinel\n")
    git(repo, "add", SOURCE)
    (repo / SOURCE).write_text("# unstaged sentinel\n")
    (repo / "sentinel").write_bytes(b"untracked")
    before = snapshot(repo)
    agent, prompts = offline(repo, monkeypatch, [
        {}, RuntimeError("offline"), wrong, wrong, right, right,
    ])
    for reason in ("No valid", "Model error", "Repeated patch"):
        report = agent.fix("growth_rate")
        assert reason in report.stop_reason and not report.success
        assert snapshot(repo) == before
    agent.guard.token_budget = 1
    agent.llm.usage.total_tokens = 100
    report = agent.fix("growth_rate", apply=False)
    assert report.success and not report.applied and report.iterations == 1
    assert len(report.history) == 1 and "Previous attempt" not in prompts[-1]
    assert snapshot(repo) == before
    report = agent.fix("growth_rate")
    assert report.visible_passed and not report.applied and not report.success
    assert report.best_patch and "dirty" in report.stop_reason
    assert snapshot(repo) == before
    agent.guard.token_budget = 0
    assert "Token budget" in agent.fix("growth_rate").stop_reason
    assert len(prompts) == 6


def test_cli_delivery(repo, monkeypatch, tmp_path):
    from click.testing import CliRunner
    from patchpilot import cli

    wrong = response(repo, "new_value + 1")
    right = response(repo, "old_value")
    right["files"][0]["content"] += "\n# verified correction\n" * 20
    agent, _ = offline(repo, monkeypatch, [wrong, right, right, right])
    monkeypatch.setattr(cli, "FixAgent", lambda *args: agent)
    dest = tmp_path / "fix.patch"
    args = ["--repo", str(repo), "--issue-text", "growth_rate", "--save-patch", str(dest)]
    runner = CliRunner()
    before = git(repo, "status", "--porcelain")
    preview = runner.invoke(cli.main, args + ["--no-apply"])
    assert preview.exit_code == 0, preview.output
    assert git(repo, "status", "--porcelain") == before
    patch = dest.read_bytes()
    assert b"old_value) *" in patch and b"verified correction" in patch
    assert runner.invoke(cli.main, args).exit_code == 0
    assert patch == dest.read_bytes()
    assert (repo / SOURCE).read_text() == right["files"][0]["content"]
    git(repo, "apply", "--reverse", "--check", str(dest))
    git(repo, "apply", "--reverse", str(dest))
    original = agent.llm.chat_json

    def concurrent_edit(*args, **kwargs):
        (repo / "sentinel").write_bytes(b"user edit")
        return original(*args, **kwargs)

    monkeypatch.setattr(agent.llm, "chat_json", concurrent_edit)
    dest.unlink()
    conflict = runner.invoke(cli.main, args)
    assert conflict.exit_code == 1 and "applied=False" in conflict.output
    assert dest.read_bytes() == patch and (repo / "sentinel").read_bytes() == b"user edit"
    assert git(repo, "diff") == b""


def test_independent_copies_and_new_regression(repo, monkeypatch):
    extra = repo / "tests/test_other.py"
    extra.write_text(
        "from pathlib import Path\n"
        "def test_independent():\n"
        "    assert not Path('leak').exists()\n"
        "    Path('leak').touch()\n"
        "    assert 'regression' not in Path('src/calculator.py').read_text()\n"
    )
    git(repo, "add", ".")
    git(repo, "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "suite")
    regression = response(repo, "old_value")
    regression["files"][0]["content"] += "\n# regression\n"
    agent, _ = offline(repo, monkeypatch, [regression, response(repo, "old_value")])
    report = agent.fix("growth_rate", apply=False)
    assert report.success and report.iterations == 2
    rejected, winner = report.history
    assert rejected.screen.passed and not rejected.full.passed
    assert rejected.full.failures == 1 and rejected.full.total == 6
    assert winner.full.passed and not (repo / "leak").exists()


def test_invalid_edits_are_atomic(repo, monkeypatch):
    valid = response(repo, "old_value")
    invalid = ["../outside", str(repo / SOURCE), "tests/test_calculator.py",
               ".git/config", "src/../src/utils.py", "src/utils.py\n+++ b/foo"]
    answers = [{"files": valid["files"] + [{"path": name, "content": "invalid"}]}
               for name in invalid]
    agent, _ = offline(repo, monkeypatch, [])
    agent._index(repo)
    for answer in answers:
        assert agent.patch_gen._payload_to_patch("1.1", answer, None) is None
    assert not git(repo, "status", "--porcelain")


def test_repository_boundaries(repo, monkeypatch):
    for directory, message in [(repo.parent, "Git repository"), (repo / "src", "root")]:
        agent, _ = offline(directory, monkeypatch, [])
        assert message in agent.fix("growth_rate").stop_reason
    before = git(SAMPLE, "rev-parse", "HEAD")
    agent, _ = offline(SAMPLE, monkeypatch, [response(SAMPLE, "old_value")])
    report = agent.fix("growth_rate", apply=False)
    assert report.visible_passed and not report.applied
    assert git(SAMPLE, "rev-parse", "HEAD") == before
    assert "new_value) *" in (SAMPLE / SOURCE).read_text()


def test_unreproduced_prediction(repo, monkeypatch):
    (repo / SOURCE).write_text(response(repo, "old_value")["files"][0]["content"])
    git(repo, "add", ".")
    git(repo, "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "green")
    answer = response(repo, "old_value")
    agent, prompts = offline(repo, monkeypatch, [answer])
    assert "not reproduced" in agent.fix("growth_rate").stop_reason
    assert not prompts
    agent.config["agent"]["prediction_only"] = True
    answer["files"][0]["content"] += "\n# prediction\n"
    report = agent.fix("growth_rate")
    assert report.prediction and not report.success and not report.visible_passed
    assert report.resolved is None and not report.applied and report.best_patch is None
    assert not git(repo, "status", "--porcelain")


def test_reject_tracked_link_even_without_os_symlinks(repo, monkeypatch):
    blob = git(repo, "rev-parse", "HEAD:" + SOURCE).decode().strip()
    git(repo, "update-index", "--add", "--cacheinfo", f"120000,{blob},linked.py")
    git(repo, "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "link")
    agent, prompts = offline(repo, monkeypatch, [])
    assert "Linked paths" in agent.fix("growth_rate").stop_reason
    assert not prompts


def test_interrupt_discards_only_current_copy(repo, tmp_path):
    from patchpilot.runner.workspace import Workspace

    workspace = Workspace(repo, tmp_path / "base")
    original = (repo / SOURCE).read_bytes()
    with pytest.raises(KeyboardInterrupt):
        with workspace.checkout() as copy:
            (copy / SOURCE).write_bytes(b"interrupted")
            raise KeyboardInterrupt()
    assert not copy.exists()
    assert (repo / SOURCE).read_bytes() == original


def test_select_smallest_verified_candidate(repo, monkeypatch):
    right = response(repo, "old_value")
    larger = response(repo, "old_value")
    larger["files"][0]["content"] += "\n# extra line\n"
    agent, _ = offline(repo, monkeypatch, [])
    agent.config["agent"]["num_candidates"] = 2

    def generate(messages, **kwargs):
        return larger if "candidate #1" in messages[-1]["content"] else right

    monkeypatch.setattr(agent.llm, "chat_json", generate)
    report = agent.fix("growth_rate", apply=False)
    assert report.success and report.iterations == 1 and report.candidates_tested == 2
    assert report.best_patch.patch_id == "1.2"
