import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from firmhand.host.exchange import DISPLAY, HOSTED, Exchange
from .support import chat, terminal_client


@pytest.mark.parametrize("key,cap", [("max_turns", 1), ("max_cost_usd", 0.001)])
def test_session_budget_stops_followup(launch, tmp_path, key, cap, capsys):
    server, _ = launch
    server.script = [[fakes.say("First.")], [fakes.call("mlld", 1, source='show "retained-result"')],
                     [fakes.say("Later.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    path = directory / "config.json"
    cfg = json.loads(path.read_text())
    # The first reply is already priced. Allow exactly one more before hitting the session cost cap.
    cfg[key] = cap + (fakes.meta(directory)["cost_usd"] if key == "max_cost_usd" else 0)
    cfg["pricing_per_token"] = {"input": 0.01, "cached_input": 0.01, "output": 0.01}
    path.write_text(json.dumps(cfg))
    args = ["--resume", directory.name, "-p", "Continue"]
    assert run.main(args) == 1
    assert key in capsys.readouterr().err
    assert len(server.requests) == 2
    assert fakes.meta(directory)["turn"] == 2
    if key == "max_cost_usd":
        assert run.main(args) == 1
        assert len(server.requests) == 2
        cfg[key] = None
        path.write_text(json.dumps(cfg))
    assert run.main(args) == 0
    assert len(server.requests) == 3
    outputs = [item["output"] for item in server.requests[-1]["input"] if item.get("type") == "function_call_output"]
    assert len(outputs) == 1 and "retained-result" in outputs[0]


def test_post_turn_per_message_not_per_tool_or_driver(launch, tmp_path, monkeypatch):
    server, _ = launch
    home = tmp_path / ".firmhand"
    home.mkdir()
    hooks = {"post_turn": "cat >> events.jsonl; exit 1"}
    (home / "config.json").write_text(json.dumps({"hooks": hooks}))
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("OK")], [fakes.say("Done")]]
    assert chat(monkeypatch, "Hello\nFollow up\n") == 0
    directory, = (home / "sessions").iterdir()
    server.script.extend([[fakes.say("Headless")], [fakes.call("mlld", 2, source="show 2")]])
    assert run.main(["--resume", directory.name, "-p", "Hello"]) == 0
    monkeypatch.setattr(run.Driver, "tool_mlld", Mock(side_effect=KeyboardInterrupt))
    assert run.main(["--resume", directory.name, "-p", "Hello"]) == 130
    events = [json.loads(line) for line in Path("events.jsonl").read_text().splitlines()]
    assert [e["status"] for e in events] == ["replied", "replied", "done", "interrupted"]
    assert all(e["event"] == "post_turn" and e["session"] == directory.name for e in events)
    assert all(e["cwd"] == str(Path.cwd()) and e["elapsed_s"] >= 0 for e in events)


@pytest.mark.parametrize("trusted", [True, False])
def test_project_trust_precedes_first_prompt(launch, tmp_path, trusted, capsys):
    server, _ = launch
    cwd = Path.cwd()
    (cwd / "AGENTS.md").write_text("project-notice")
    skill = cwd / ".agents/skills/sample"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: project-skill\n---\nRead me.")
    server.script = [[fakes.say("Received.")] for _ in range(3)]
    assert run.main() == 0
    assert "not trusted" in capsys.readouterr().err
    with terminal_client(ready=b"Do you trust") as (send, expect):
        send(b"\r" if trusted else b"no\r")
        expect(b"? for shortcuts")
        send(b"Hello\r")
        expect(b"Received.")
    assert run.session.trust(cwd) is trusted
    assert run.main() == 0
    assert len(server.requests) == 3
    for request, include in zip(server.requests, [False, trusted, trusted]):
        body = json.dumps(request["input"])
        assert ("project-notice" in body) == ("project-skill" in body) == include


def test_untrusted_preflight_does_not_read_skill(launch, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.say("Received.")]]
    skill = Path.cwd() / ".agents/skills/new/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\ndescription: not approved\n---\n")
    original = Path.open

    def checked(path, *args, **kwargs):
        assert path != skill, "opened an untrusted skill"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked)
    assert run.main() == 0
    assert "not trusted" in capsys.readouterr().err
    assert "not approved" not in json.dumps(server.requests[0]["input"])


def test_cancel_project_trust_before_session(launch, tmp_path):
    server, _ = launch
    Path("CLAUDE.md").write_text("project instructions")
    with terminal_client(ready=b"Do you trust", exits=True) as (send, expect):
        send(b"\x1b")
    assert not server.requests and not (tmp_path / ".firmhand/sessions").exists()


def test_check_probes_model_authorship_offline(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    assert run.main(["--check"]) == 0
    assert "mlld available" in capsys.readouterr().out
    assert not list(Path.cwd().iterdir())
    assert not (tmp_path / ".firmhand/sessions").exists()
    monkeypatch.setenv("FIRMHAND_MLLD_BIN", shutil.which("false"))
    with pytest.raises(run.Stop, match="mlld serve live"):
        run.main(["--check"])
    assert not server.requests
    store.access_token.assert_not_called()


def test_check_rejects_older_live_protocol(monkeypatch):
    request = Mock()
    request.return_value.wait.return_value = {"error": {"code": "INVALID_REQUEST"}}
    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", request)
    with pytest.raises(run.Stop, match="host_session.author"):
        run.check_mlld("mlld")
    assert request.call_args.kwargs["host_session"]["author"] == "model"
    assert request.call_args.kwargs["hostModules"] == {}


@pytest.mark.parametrize("api", [HOSTED, DISPLAY])
def test_unknown_host_modules_requires_upgrade_without_replaying(api):
    live = Mock(cwd=".")
    error = {"code": "INVALID_REQUEST", "message": "unknown process/execute param 'hostModules'"}
    live.request.return_value.wait.return_value = {"error": error}
    service = Mock()
    with pytest.raises(run.Stop, match="hostModules.*#719"):
        Exchange(live, api, service, Mock(), run.Stop).execute({})
    live.request.assert_called_once()
    assert live.request.call_args.args == ("execute",)
    assert live.request.call_args.kwargs["hostModules"] == {api.module: api.functions}
    service.assert_not_called()


def exchange_events(api, service, frames):
    live = Mock(cwd=".")
    request = Mock(id=7)

    def pump(timeout, receive, check):
        for frame in frames:
            receive(frame)
        return {"result": {}}

    request.wait.side_effect = pump
    response = Mock()
    response.wait.return_value = {"result": {}}
    live.request.side_effect = [request, response, response]
    Exchange(live, api, service, Mock(), run.Stop).execute({})
    return live.request.call_args_list[1:]


@pytest.mark.parametrize("api, name, arg", [(HOSTED, "pause", "seconds"), (HOSTED, "request", "action"),
                                       (DISPLAY, "sending", "wire")])
def test_host_call_is_bound_to_request_and_declared_signature(api, name, arg):
    service = Mock(return_value=True)
    frame = dict(type="host:call", module=api.module, function=name, requestId=7, callId="hc-1", args={arg: 0.2})
    sent, = exchange_events(api, service, [frame])
    assert sent.args == ("host:result",)
    assert sent.kwargs == dict(requestId=7, callId="hc-1", value=True, labels=[".untrusted"])
    service.assert_called_once_with(name, 0.2)
    service.reset_mock()
    for patch in ({"requestId": 8}, {"callId": ""}, {"module": "@other/driver"}, {"function": "shell"},
                  {"args": {arg: 1, "extra": True}}, {"args": {"reason": 1}}):
        with pytest.raises(run.Stop, match="Unexpected host callback"):
            exchange_events(api, service, [{**frame, **patch}])
    service.assert_not_called()
    with pytest.raises(run.Stop, match="Unexpected host callback"):
        exchange_events(api, service, [frame, frame])
    service.assert_called_once_with(name, 0.2)


@pytest.mark.parametrize("api, slot", [(HOSTED, "workspace"), (DISPLAY, "action")])
def test_state_writes_and_questions_cannot_invoke_host_services(api, slot):
    service = Mock()
    write = dict(type="state:write", write=dict(path=slot, value={}))
    wrong = dict(type="guard_ask", guard_ask=dict(askId="other", source="person", menu="developer"))
    for frames in ([write], [wrong]):
        with pytest.raises(run.Stop):
            exchange_events(api, service, frames)
    service.assert_not_called()


def test_host_services_reject_invalid_or_unavailable_calls(tmp_path):
    worker = run.Driver(tmp_path, Mock())
    worker.repair = Mock()
    for seconds in (-1, 3600, True, "1"):
        with pytest.raises(run.Stop, match="Unexpected host request"):
            worker.host_service("pause", seconds, 0)
    with pytest.raises(run.Stop, match="Unexpected host request"):
        worker.host_service("sdk_request", {}, 0)
    worker.auxiliary = "one shot"
    with pytest.raises(run.Stop, match="Unexpected host request"):
        worker.host_service("repair", {"turn": 1}, 0)
    worker.repair.assert_not_called()


def test_tui_local_project_commands_and_quit(launch, tmp_path):
    server, _ = launch
    home = tmp_path / ".firmhand"
    skill = home / "skills/demo"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Sample project skill\n---\nBody")
    servers = {"local-fixture": {"command": "should-not-start"}}
    (home / "config.json").write_text(json.dumps({"mcp_servers": servers}))
    with terminal_client(exits=True) as (send, expect):
        send(b"/skills\r")
        expect(b"Sample project skill")
        send(b"/mcp\r")
        assert b"should-not-start" not in expect(b"local-fixture")
        send(b"/resume\r")
        expect(b"No saved sessions")
        send(b"/context wrong\r")
        expect(b"without arguments")
        send(b"\x15/typo private\r")
        expect(b"Unknown command")
        send(b"\x15/quit\r")
    assert not server.requests and not (home / "sessions").exists()


def test_tui_unsupported_commands_dont_steer(launch, screen):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, description="Wait briefly", source="run cmd { sleep 2 }"),
                      fakes.call("mlld", 2, description="Next script", source="show 1")], [fakes.say("Completed.")]]
    send, expect = screen
    send(b"Run.\r")
    expect(b"Wait briefly")
    send(b"/diff secret-argument\r")
    expect(b"Unknown command")
    send(b"\x15/skills\r")
    expect(b"No skills")
    expect(b"Next script")
    expect(b"Completed.")
    assert "secret-argument" not in json.dumps(server.requests)


def test_sessions_command_respects_home_for_list_export_and_rm(launch, tmp_path, monkeypatch, capsys):
    custom = tmp_path / "custom"
    monkeypatch.setenv("FIRMHAND_HOME", str(custom))
    server, store = launch
    server.script = [[fakes.say("First response.")]]
    assert run.main() == 0
    directory, = (custom / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    original = tmp_path / ".firmhand"
    other = original / "sessions" / directory.name
    other.mkdir(parents=True)
    (other / "marker").write_text("original")
    store.reset_mock()
    capsys.readouterr()

    def sessions(*args):
        monkeypatch.setattr(sys, "argv", ["firmhand", "sessions", *args])
        assert run.console() == 0
        assert os.environ["FIRMHAND_HOME"] == str(custom)
        return capsys.readouterr().out

    assert directory.name in sessions()
    monkeypatch.chdir(tmp_path)
    assert directory.name not in sessions("list")
    assert directory.name in sessions("--all")
    assert "First response." in sessions("export", directory.name[:-1])
    sessions("export", directory.name, "-o", "export.html")
    assert "First response." in Path("export.html").read_text()
    sessions("rm", directory.name, "-y")
    assert not directory.exists() and (other / "marker").read_text() == "original"
    assert len(server.requests) == 1
    store.access_token.assert_not_called()


def test_shared_home_keeps_legacy_sessions_out_of_tape_commands(launch, tmp_path, capsys):
    server, store = launch
    folder = tmp_path / ".firmhand" / "sessions" / "20010101-000000-abcdef"
    (folder / ".state").mkdir(parents=True)
    (folder / "session.json").write_text(json.dumps({"id": folder.name, "cwd": os.getcwd()}))
    (folder / ".state/meta.json").write_text(json.dumps({"turn": 1, "status": "done"}))
    (folder / "transcript.json").write_text('{"items": []}')
    before = sorted(folder.rglob("*"))
    assert run.main(["--sessions"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    for args in (["--resume", folder.name, "-p", "Stop."], ["--history", folder.name], ["--fork", folder.name]):
        with pytest.raises(run.Stop, match="no mlld history"):
            run.main(args)
    with pytest.raises(run.Stop, match="no mlld history"):
        run.sessions_command(["rm", folder.name, "-y"])
    assert sorted(folder.rglob("*")) == before
    assert "FIRMHAND_HOME" not in os.environ
    assert not server.requests
    store.access_token.assert_not_called()
