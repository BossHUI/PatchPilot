import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Event
from types import SimpleNamespace as NS

import pytest

from patchpilot.agent import FixAgent
from patchpilot.experiments import RunStore, Task, replay, replay_run
from patchpilot.llm.client import BudgetExceeded, LLMClient, estimate_tokens
from patchpilot.utils.config import load_config
from tests.test_agent_loop import git, repo, response  # noqa: F401


def transport(client, create):
    client._client = NS(chat=NS(completions=NS(create=create)))


def reply(payload):
    return NS(choices=[NS(message=NS(content=json.dumps(payload)))],
              usage=NS(prompt_tokens=18, completion_tokens=12))


def test_atomic_reservation_and_settlement():
    client = LLMClient(max_tokens=80)
    client.reset(81)
    entered, release = Event(), Event()

    def create(**kwargs):
        entered.set()
        assert release.wait(5)
        return reply({})

    transport(client, create)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(client.chat, [])
        assert entered.wait(5)
        try:
            with pytest.raises(BudgetExceeded):
                pool.submit(client.chat, []).result(timeout=2)
        finally:
            release.set()
        assert first.result() == "{}"
    assert client.usage.calls == 1 and client.usage.total_tokens == 30
    assert not client.reserved and client.requests[0]["status"] == "budget_blocked"


def test_bounded_retries_and_estimates(monkeypatch):
    client = LLMClient(max_tokens=80)
    client.reset(300)
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    def timeout(**kwargs):
        raise TimeoutError("secret")

    transport(client, timeout)
    with pytest.raises(RuntimeError, match="chat failed"):
        client.chat([])
    assert client.usage.calls == client.usage.estimated_calls == 3
    assert client.usage.total_tokens == 243 and not client.reserved
    assert "secret" not in str(client.requests)
    transport(client, lambda **kw: NS(choices=[NS(message=NS(content="abc"))]))
    client.chat([], max_tokens=10)
    assert client.usage.total_tokens == 243 + estimate_tokens("[]") + estimate_tokens("abc")
    assert client.usage.estimated_calls == 4


def test_checkpoint_retry_feedback_and_replay(repo, tmp_path):
    config = load_config()
    config["agent"].update(num_candidates=1, max_iterations=2)
    config["llm"].update(api_key="PRIVATEKEY", base_url="https://PRIVATEURL")
    task = Task("test", "sample", git(repo, "rev-parse", "HEAD").decode().strip(),
                "Unexpected percentage", "smoke")
    agent = FixAgent(repo, config)
    right = response(repo, "old_value")
    right["files"][0]["content"] += "\n# " + "longer correction " * 60 + "\n"
    outputs = iter([{}, response(repo, "new_value + 1"), right])
    transport(agent.llm, lambda **kwargs: reply(next(outputs)))
    report = agent.fix(task.issue, apply=False)
    assert report.visible_passed
    assert [e["parent_id"] for e in report.events if e["kind"] == "attempt"] == [None, "1.1"]
    assert agent.llm.usage.calls == 3
    root = tmp_path / "run"
    store = RunStore(root, [task], "retry", config)
    store.run(lambda t: (report, True, ""))
    RunStore(root, [task], "retry", config).run(lambda t: pytest.fail("duplicate"))
    result = replay_run(root)["test"]
    assert result["candidate_id"] == "2.1" and result["cost"] == asdict(agent.llm.usage)
    assert result["stop_reason"] == report.stop_reason and result["candidates_tested"] == 2
    assert "PRIVATE" not in (root / "manifest.json").read_text()
    assert store.key(task) != store.key(replace(task, base_commit="other"))
    assert store.key(task) != RunStore(root, [task], "other", config).key(task)
    config["llm"]["temperature"] = 0.99
    assert store.key(task) != RunStore(root, [task], "retry", config).key(task)


def test_budget_stop(repo):
    config = load_config()
    config["agent"].update(token_budget=1, num_candidates=1)
    agent = FixAgent(repo, config)
    transport(agent.llm, lambda **kwargs: pytest.fail("unfunded request"))
    report = agent.fix("growth_rate", apply=False)
    assert replay(report.events)["stop_reason"] == "Token budget exhausted"
    assert any(e.get("status") == "budget_blocked" for e in report.events)
    assert not agent.llm.usage.calls
