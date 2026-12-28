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
    assert "Goal (1): Verify the fixture." in prompts[0]
    assert prompts[1].startswith("Continue goal (2): Verify the fixture.")
    assert prompts[2] == "Is it ready?"
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    messages = [row["payload"]["text"] for row in history_events(directory) if row["type"] == "message"]
    assert messages == prompts


@pytest.mark.parametrize("answer,reason", [
    ("I need a key.\nGOAL BLOCKED", "blocked"), ("Stopping as requested.\nGOAL STOPPED", "stopped by agent"),
])
def test_goal_agent_stop(launch, terminal, monkeypatch, answer, reason):
    server, _ = launch
    server.script = [[fakes.say(answer)]]
    output = drive(monkeypatch, terminal, "/goal", "/goal --turns 5 invalid", "/goal Check.")
    assert "No active goal" in output and "Use /goal" in output and "Goal stopped: " + reason in output
    assert len(server.requests) == 1 and "invalid" not in json.dumps(server.requests)
    assert terminal.goal is None


def test_goal_policy_only_uses_last_line_and_never_expires_by_count(provider_call):
    def step(answer):
        return provider_call("goalStep", module="./goal.mld", objective="task", sent=100, answer=answer)

    assert "text" in step("GOAL DONE\nStill working")
    assert "text" in step("Not GOAL STOPPED")
    assert step("Next.")["text"].startswith("Continue goal (101): task")
    assert step("OK\r\nGOAL DONE\r\n")["stop"] == "reported complete"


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


def test_steering_wins_during_planning_without_losing_goal(terminal):
    enter(terminal, "/goal do this")
    assert terminal.prompt().text == "do this"

    def race(**facts):
        enter(terminal, "Focus on tests first")
        return {"text": "unwanted follow-up"}

    terminal.plan_goal = race
    assert terminal.prompt("Next").text == "Focus on tests first"
    assert terminal.goal.sent == 1 and terminal.messages.empty()
    terminal.plan_goal = lambda **facts: {"text": facts["objective"]}
    assert terminal.prompt("Tests passed").text == "do this"
    assert terminal.goal.sent == 2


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
    enter(terminal, "/goal review")
    assert terminal.prompt().text == "review"
    enter(terminal, "/goal")
    enter(terminal, "/goal other")
    assert terminal.goal.objective == "review" and terminal.goal.sent == 1
    assert terminal.messages.empty()


def test_goal_never_retries_without_reply(terminal):
    terminal.busy, terminal.waiting = True, False
    enter(terminal, "/goal work")
    assert not terminal.steering()
    terminal.messages.put(None)
    assert terminal.prompt() is None and terminal.goal is None


@pytest.mark.parametrize("retry", [False, True])
def test_goal_after_script_does_not_repeat_script(launch, terminal, monkeypatch, tmp_path, retry):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 42", description="Check result")],
                     [fakes.say("Next I will review the result.")], [fakes.say("Verified.\nGOAL DONE")]]
    if retry:
        original = fakes.send_sse

        def send(handler, events):
            if len(server.requests) == 2:
                return fakes.send_json(handler, 400, {"error": {"message": "private detail"}})
            return original(handler, events)

        monkeypatch.setattr(fakes, "send_sse", send)
        server.script.insert(1, [])
    output = drive(monkeypatch, terminal, "/goal check the answer")
    assert "reported complete" in output
    assert len(server.requests) == (4 if retry else 3)
    if retry:
        assert server.requests[1] == server.requests[2]
    items = server.requests[-1]["input"]
    assert items[-1]["content"][0]["text"].startswith("Continue goal (2)")
    assert sum(row.get("type") == "function_call_output" for row in items) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert sum(row["type"] == "tool_call" for row in history_events(directory)) == 1


def test_goal_continues_without_scripts_beyond_old_budget(launch, terminal, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say(f"Progress {i}.")] for i in range(8)] + [[fakes.say("Finished.\nGOAL DONE")]]
    output = drive(monkeypatch, terminal, "/goal Keep going")
    assert "reported complete" in output and len(server.requests) == 9
    assert server.requests[-1]["input"][-1]["content"][0]["text"].startswith("Continue goal (9): Keep going")


def test_stop_request_via_steering(terminal, provider_call):
    terminal.plan_goal = lambda **facts: provider_call("goalStep", module="./goal.mld", **facts)
    enter(terminal, "/goal review")
    terminal.prompt()
    enter(terminal, "Please stop working on this now.")
    assert terminal.steering()[0].text == "Please stop working on this now."
    enter(terminal, "What did you find?")
    assert terminal.prompt("Stopping.\nGOAL STOPPED").text == "What did you find?"
    assert terminal.goal is None


def test_input_replaces_unsent_goal(terminal):
    enter(terminal, "/goal old request")
    enter(terminal, "Do this instead")
    assert terminal.prompt().text == "Do this instead"
    assert terminal.goal is None and terminal.messages.empty()


def test_collab_and_goal_do_not_share_automatic_input(terminal):
    terminal.collab = object()
    enter(terminal, "/goal keep working")
    assert terminal.goal is None and terminal.messages.empty()
    terminal.collab = None
    enter(terminal, "/goal keep working")
    assert terminal.prompt().text == "keep working"
