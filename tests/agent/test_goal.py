import json
import sys
from pathlib import Path

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import fakes
from firmhand.host import driver
from firmhand.host.terminal import Terminal
from .support import history_events


def drive(monkeypatch, terminal, *inputs):
    # Drive the real editor, chat loop and tape. Supply input only when the terminal would otherwise block.
    monkeypatch.setattr(sys, "argv", ["firmhand", "--tui"])
    monkeypatch.setattr(driver.session, "trust", lambda cwd: False)
    (Path.cwd().parent / "mlld-config.json").write_text("{}")
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(Terminal, "__enter__", lambda self: terminal)
    monkeypatch.setattr(Terminal, "__exit__", lambda *args: None)
    monkeypatch.setattr("firmhand.host.terminal.Terminal", lambda *args, **kwargs: terminal)
    messages = terminal.messages
    original = messages.get
    pending = iter(inputs)

    def read(block=True, timeout=None):
        while block and messages.empty():
            text = next(pending, None)
            if text is None:
                return None
            enter(terminal, text)
        return original(block, timeout)

    monkeypatch.setattr(messages, "get", read)
    assert driver.console() == 0
    assert not list(pending)
    return "\n".join(terminal.log.plain(i) for i in range(len(terminal.log.lines)))


def test_goal_reaches_next_reply_then_stops_with_durable_messages(launch, terminal, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Next I will test it.")], [fakes.say("Tests passed.\nGOAL DONE")],
                     [fakes.say("Ordinary reply.")]]
    output = drive(monkeypatch, terminal, "/goal Verify the fixture.", "Is it ready?")
    assert "reported complete" in output and "Ordinary reply." in output
    assert len(server.requests) == 3
    prompts = [r["input"][-1]["content"][0]["text"] for r in server.requests]
    assert "Goal (1/8): Verify the fixture." in prompts[0]
    assert prompts[1].startswith("Continue goal (2/8): Verify the fixture.")
    assert prompts[2] == "Is it ready?"
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    messages = [row["payload"]["text"] for row in history_events(directory) if row["type"] == "message"]
    assert messages == prompts


@pytest.mark.parametrize("answer,limit,reason", [
    ("Still working", 1, "turn limit reached"), ("I need a key.\nGOAL BLOCKED", 5, "waiting for you"),
])
def test_goal_limits_and_blocked_reply(launch, terminal, monkeypatch, answer, limit, reason):
    server, _ = launch
    server.script = [[fakes.say(answer)]]
    output = drive(monkeypatch, terminal, "/goal", "/goal --turns 51 invalid", f"/goal --turns {limit} Check.")
    assert "No active goal" in output and "Use /goal" in output and reason in output
    assert len(server.requests) == 1 and "invalid" not in json.dumps(server.requests)


def test_goal_policy_only_uses_last_line_and_has_a_stall_limit(provider_call):
    def step(answer, quiet):
        return provider_call("goalStep", module="./goal.mld", objective="task", limit=5,
                             sent=2, answer=answer, quiet=quiet)

    assert "text" in step("GOAL DONE\nStill working", 1)
    assert "text" in step("Not GOAL DONE", 0)
    assert step("No changes", 2)["stop"] == "two replies without scripts"
    assert step("OK\r\nGOAL DONE\r\n", 2)["stop"] == "reported complete"


@pytest.fixture
def terminal(launch):
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        client = Terminal(list)
        client.plan_goal = lambda **facts: {"text": facts["objective"]}
        try:
            yield client
        finally:
            client.closed.set()


def enter(client, text):
    client.editor.buffer.text = text
    client.editor._submit()


def test_busy_goal_waits_for_reply_without_steering(terminal):
    terminal.busy, terminal.waiting = True, False
    enter(terminal, "/goal after this")
    assert not terminal.steering()
    assert terminal.prompt("Previous answer").text == "after this"
    assert terminal.goal.sent == 1
    enter(terminal, "/goal stop")
    assert terminal.busy and terminal.goal is None and not terminal.steering()


def test_goal_is_cancelled_when_input_arrives_during_planning(terminal):
    enter(terminal, "/goal do this")
    assert terminal.prompt().text == "do this"

    def race(**facts):
        enter(terminal, "Actually stop here")
        return {"text": "unwanted follow-up"}

    terminal.plan_goal = race
    assert terminal.prompt("Next").text == "Actually stop here"
    assert not terminal.goal and terminal.messages.empty()


def test_failure_and_interrupt_forget_goal(terminal):
    enter(terminal, "/goal work")
    terminal.prompt()
    terminal.failed("test error")
    assert terminal.goal is None
    enter(terminal, "/goal try again")
    terminal.prompt()
    terminal.interrupted()
    assert terminal.goal is None and terminal.messages.empty()


def test_ordinary_input_does_not_arm_goals(terminal):
    enter(terminal, "Tell me about /goal")
    assert terminal.prompt().text == "Tell me about /goal"
    terminal.messages.put(None)
    assert terminal.prompt("/goal please start") is None
    assert terminal.goal is None


def test_goal_after_local_action(terminal):
    def rename(title):
        enter(terminal, "/goal test after rename")
        return "Renamed"

    terminal.rename = rename
    terminal.messages.put(("/rename", "new title"))
    assert terminal.prompt().text == "test after rename"


def test_stop_during_planning_does_not_send_another_message(terminal):
    enter(terminal, "/goal task")
    terminal.prompt()

    def cancel(**facts):
        enter(terminal, "/goal stop")
        terminal.messages.put(None)
        return {"text": "stale"}

    terminal.plan_goal = cancel
    assert terminal.prompt("Next") is None and terminal.goal is None


def test_goal_is_not_renewed_by_status_or_other_goal(terminal):
    enter(terminal, "/goal --turns 1 review")
    assert terminal.prompt().text == "review"
    enter(terminal, "/goal")
    enter(terminal, "/goal --turns 50 other")
    assert terminal.goal.objective == "review" and terminal.goal.limit == 1
    assert terminal.messages.empty()


def test_goal_never_retries_without_reply(terminal):
    terminal.busy, terminal.waiting = True, False
    enter(terminal, "/goal work")
    assert not terminal.steering()
    terminal.messages.put(None)
    assert terminal.prompt() is None and terminal.goal is None


def test_goal_after_script_does_not_repeat_script(launch, terminal, monkeypatch, tmp_path):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 42", description="Check result")],
                     [fakes.say("Next I will review the result.")], [fakes.say("Verified.\nGOAL DONE")]]
    output = drive(monkeypatch, terminal, "/goal --turns 2 check the answer")
    assert "reported complete" in output
    assert len(server.requests) == 3
    items = server.requests[-1]["input"]
    assert items[-1]["content"][0]["text"].startswith("Continue goal (2/2)")
    assert sum(row.get("type") == "function_call_output" for row in items) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert sum(row["type"] == "tool_call" for row in history_events(directory)) == 1


def test_goal_stalls_after_two_replies_without_scripts(launch, terminal, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Next.")], [fakes.say("Next.")]]
    output = drive(monkeypatch, terminal, "/goal Keep going")
    assert "two replies without scripts" in output
    assert len(server.requests) == 2
