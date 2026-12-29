"""The console and module launchers must select the same trusted mlld project."""
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import fakes
from firmhand.host import AGENT_DIR, driver as run


def test_checkout_resources():
    project = Path(__file__).resolve().parents[2] / "agent"
    assert AGENT_DIR == project
    assert (project / "mlld-config.json").is_file()
    assert (project / "agent.mld").is_file()
    assert (project / "providers/openai.mld").is_file()


def test_console_and_module_share_driver(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path))
    commands = [[Path(sys.executable).with_name("firmhand")], [sys.executable, "-I", "-m", "firmhand"]]
    commands.append([sys.executable, "-I", "-m", "firmhand.cli"])
    for command in commands:
        help_text = subprocess.check_output([*command, "--help"], cwd=tmp_path, env=env, text=True)
        assert all(flag in help_text for flag in ("--tui", "--chat", "--history", "--allow-account-change"))


def test_resume_from_other_entrypoint(tmp_path, agent_mlld):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent/agent.mld").write_text('bail "untrusted workspace"')
    home = tmp_path / ".firmhand"
    home.mkdir()
    env = dict(HOME=str(tmp_path), PATH=os.environ["PATH"], FIRMHAND_MLLD_BIN=agent_mlld)
    script = [[fakes.call("mlld", 1, source='show "tool result"')], [fakes.say("Initial.")], [fakes.say("Resumed.")]]
    with contextlib.closing(fakes.FakeResponses(script)) as server:
        cfg = dict(provider="openai-responses", auth="none", api_base=server.url + "/v1", model="local")
        (home / "config.json").write_text(json.dumps(cfg))
        console = Path(sys.executable).with_name("firmhand")
        output = subprocess.check_output([console, "-p", "Start."], cwd=tmp_path, env=env, text=True, timeout=30)
        assert "Initial." in output
        session, = (home / "sessions").iterdir()
        (session / "transcript.json").unlink()
        command = [sys.executable, "-I", "-m", "firmhand.cli", "--resume", session.name, "-p", "Continue."]
        assert "Resumed." in subprocess.check_output(command, cwd=tmp_path, env=env, text=True, timeout=30)
        assert len(server.requests) == 3
        assert "tool result" in json.dumps(server.requests[-1]["input"])


def test_agent_self_edit_waits_for_next_launch(launch, tmp_path, monkeypatch):
    server, _ = launch
    original = fakes.send_sse
    seen = []
    pure = run.History.pure

    def record(self, *args, **kwargs):
        seen.append(run.project())
        return pure(self, *args, **kwargs)

    def edit(self, args, number):
        # The pending tool result must still reach finishTurn(), even after changing its interface.
        (run.AGENT_DIR / "transcript.mld").write_text('bail "new transcript implementation"')
        (run.AGENT_DIR / "agent.mld").write_text('bail "new driver implementation"')
        return "result before refresh"

    def refresh(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 401, {})
        original(handler, events)

    monkeypatch.setattr(run.History, "pure", record)
    monkeypatch.setattr(run.Driver, "tool_mlld", edit)
    monkeypatch.setattr(fakes, "send_sse", refresh)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Completed.")]]
    assert run.main() == 0
    assert len(server.requests) == 3 and server.requests[1] == server.requests[2]
    assert "result before refresh" in json.dumps(server.requests[-1]["input"])
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 2
    snapshot, = set(seen)
    assert snapshot != run.AGENT_DIR and not snapshot.exists()
    assert run.main() == 1
    assert len(server.requests) == 3


def test_positional_prompt_uses_native_terminal_once(launch, tmp_path, monkeypatch):
    from firmhand.host.terminal import Terminal
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import DummyInput
    from prompt_toolkit.output import DummyOutput

    server, _ = launch
    server.script = [[fakes.say("First answer.")]]
    monkeypatch.setattr(sys, "argv", ["firmhand", "!literal prompt"])
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)

    def enter(screen):
        screen.messages.put(None)
        return screen

    monkeypatch.setattr(Terminal, "__enter__", enter)
    monkeypatch.setattr(Terminal, "__exit__", lambda *_: None)
    with create_app_session(input=DummyInput(), output=DummyOutput()):
        assert run.console() == 0
    request, = server.requests
    assert json.dumps(request["input"]).count("!literal prompt") == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert run.has_history(directory)


def test_live_check_exercises_real_native_loop_in_temporary_workspace(launch, tmp_path, monkeypatch, capsys):
    from firmhand import cli
    from unittest.mock import Mock
    server, store = launch
    store.active.return_value = {"subject": "test", "refresh_token": True}
    monkeypatch.setattr(cli.auth, "list_models", lambda *_: [{"slug": "gpt-5"}])
    monkeypatch.setattr(cli, "plan_line", lambda: "test")
    monkeypatch.setattr(cli, "reasoning_round_trip", lambda *_: (True, "OK"))
    monkeypatch.setattr(run.agent, "Agent", Mock(side_effect=AssertionError("legacy agent")))
    server.script = [[fakes.call("mlld", 1, source='show "firmhand-check"\nshow <check_token.txt>')],
                     [fakes.say("Done.")]]
    assert cli.main(["check"]) == 0
    assert "streaming: 2 completed responses" in capsys.readouterr().out
    assert "firmhand-check" in json.dumps(server.requests[-1]["input"])
    assert not (tmp_path / ".firmhand" / "sessions").exists()
