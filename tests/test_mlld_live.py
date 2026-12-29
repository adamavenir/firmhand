"""Live transport contracts, including output that never has a successful final frame."""
from __future__ import annotations

import json
import os
import sys
import threading
import time

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, say, transcript
from firmhand.runtime import mlldlive


def server(tmp_path, body):
    binary = tmp_path / "server"
    binary.write_text(f"#!{sys.executable}\nimport json, sys\n" + body)
    binary.chmod(0o755)
    return str(binary)


@pytest.mark.parametrize("fail", [False, True])
def test_secret_effect_never_reaches_output_or_transcript(tmp_path, fail):
    binary = server(tmp_path, '''
for line in sys.stdin:
    rid = json.loads(line)["id"]
    for kind, content, labels in [("both", "public", []), ("stderr", "orchid", [".secret"])]:
        effect = {"type": kind, "content": content, "security": {"labels": labels}}
        print(json.dumps({"event": {"type": "effect", "requestId": rid, "effect": effect}}))
    reply = {"error": {"code": "RUNTIME_ERROR", "message": "orchid"}} if FAIL else {"result": {"output": "orchid"}}
    print(json.dumps(dict(reply, id=rid)), flush=True)
'''.replace("FAIL", str(fail)))
    srv = FakeResponses([[call("mlld", 1, source='show "public"')], [say("done")]])
    try:
        h = make_session(tmp_path, srv.url, mlld_bin=binary)
        agent = load_runtime(h).Agent(h)
        try:
            assert agent.run() == 0
        finally:
            agent._live.close()
    finally:
        srv.close()
    result = next(i["output"] for i in transcript(h) if i.get("type") == "function_call_output")
    assert result == "[withheld: secret]"
    assert "orchid" not in json.dumps(srv.requests)
    assert all(b"orchid" not in path.read_bytes() for path in (h / "log").rglob("*") if path.is_file())
    journal = [json.loads(line) for line in (h / "log/journal.jsonl").read_text().splitlines()]
    assert next(e for e in journal if e["kind"] == "tool_result")["security"]["secret"]


def test_effect_taint_and_denial_survive_without_a_result():
    chunks = []
    output = mlldlive._Output(chunks.append)
    output.event({"type": "effect", "effect": {"type": "stdout", "content": "orchid",
                                                "security": {"taint": [".secret"], "trust": "untrusted"}}})
    denial = {"code": "GUARD_DENIED", "rule": "test", "reason": "blocked", "args": {"x": "orchid"}}
    output.event({"type": "guard_denial", "guard_denial": denial})
    result = output.finish("error", error={"code": "DENIED", "denial": denial})
    assert chunks == ["[REDACTED]\n", "mlld: denied (GUARD_DENIED): blocked\n"]
    assert result["security"]["untrusted"] and result["security"]["secret"]
    assert result["denials"] == [{"code": "GUARD_DENIED", "rule": "test"}]
    assert not result["error"]


def test_interleaved_requests_and_cancel_share_server(tmp_path):
    binary = server(tmp_path, """
for line in sys.stdin:
    req = json.loads(line)
    rid = req["id"]
    if req["method"] == "cancel":
        print(json.dumps({"id": rid, "error": {"code": "ABORTED"}}), flush=True)
    elif req["method"] == "process":
        print(json.dumps({"event": {"requestId": rid, "type": "effect", "effect": {"type": "both",
                                                                              "content": str(rid)}}}), flush=True)
    else:
        print(json.dumps({"id": rid, "result": {"ok": True}}), flush=True)
""")
    live = mlldlive.LiveMlld([binary], str(tmp_path), dict(os.environ), str(tmp_path / "stderr"))
    try:
        first = live.request("process", script="first")
        second = live.request("process", script="second")
        assert live.request("validate").wait(2)["result"]["ok"]
        assert not first.done.is_set() and not second.done.is_set()
        for req in (second, first):
            chunks = []
            req.cancel()
            req.cancel()
            assert req.run(2, chunks.append)["status"] == "timeout"
            assert chunks == [str(req.id)]
        assert live.request("validate").proc is first.proc
    finally:
        live.close()
    assert first.proc.poll() is not None


def test_cancel_fallback_releases_all_waiters(tmp_path, monkeypatch):
    binary = server(tmp_path, 'for line in sys.stdin: pass\n')
    monkeypatch.setattr(mlldlive, "CANCEL_GRACE_S", 0.05)
    live = mlldlive.LiveMlld([binary], str(tmp_path), dict(os.environ), str(tmp_path / "stderr"))
    try:
        first = live.request("process")
        second = live.request("process")
        assert first.run(0.1, print)["status"] == "timeout"
        assert second.run(1, print)["status"] == "gone"
        assert first.proc.poll() is not None
        assert live.request("process").proc is not first.proc
    finally:
        live.close()


def test_cancel_agent_reuses_live_process(tmp_path, installed_mlld):
    if not installed_mlld:
        pytest.skip("mlld not installed")
    h = make_session(tmp_path, "", mlld_bin=installed_mlld)
    mod = load_runtime(h)
    agent = mod.Agent(h)
    agent.start()
    from firmhand.host.workspace import WorkspaceTools
    tools = WorkspaceTools()
    tools.host = agent

    def execute(args, number):
        return agent.execute_script(args, number, tools.dispatch)

    stopped = threading.Event()

    def run():
        with pytest.raises(mod.Cancelled):
            execute({"source": 'show "ready"\nrun cmd { sleep 10 }'}, 1)
        stopped.set()

    thread = threading.Thread(target=run)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not agent.out_path(1).exists() or not agent.out_path(1).read_text().endswith("ready\n"):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        proc = agent._request.proc
        agent.cancel()
        thread.join(4)
        assert stopped.is_set()
        agent.reset_cancel()
        assert execute({"source": 'show "after"'}, 2).startswith("after\n[exit 0")
        assert agent._live.proc is proc
    finally:
        agent.close()
        thread.join(5)
    assert proc.poll() is not None


def test_command_warning_does_not_classify_user_output_or_redacted_diagnostics():
    diagnostic = ("mlld: command failed (exit 7): example\n"
                  "  (run continues; the failing output is captured as the value)\n")
    output = mlldlive._Output(lambda text: None)
    for kind, labels in [("stdout", []), ("both", []), ("stderr", [".src:cmd"]), ("stderr", [".secret"])]:
        effect = {"type": kind, "content": diagnostic, "security": {"labels": labels}}
        output.event({"type": "effect", "effect": effect})
    assert output.finish("ok")["command_failures"] == []
    for code in (7, 23):
        output.event({"type": "effect", "effect": {"type": "stderr", "content": diagnostic.replace("7", str(code))}})
    assert output.finish("timeout")["command_failures"] == [7, 23]


def test_failed_command_warns_but_script_can_still_succeed(tmp_path, installed_mlld):
    if not installed_mlld:
        pytest.skip("mlld not installed")
    from firmhand import control, export, session

    srv = FakeResponses([[call("mlld", 1, source='run cmd { false }\nshow "continued"')],
                         [call("mlld", 2, source='const @r = try run cmd { false }\nshow @r.ok')],
                         [say("done")]])
    events = []
    try:
        h = make_session(tmp_path, srv.url, mlld_bin=installed_mlld)
        agent = load_runtime(h).Agent(h)
        agent.observer = lambda kind, data: events.append((kind, data))
        try:
            assert agent.run() == 0
        finally:
            agent.close()
    finally:
        srv.close()
    results = [e for e in export.journal(h) if e["kind"] == "tool_result"]
    assert [(r["exit_code"], r["command_failures"]) for r in results] == [(0, [1]), (0, [])]
    ends = [e for kind, e in events if kind == "tool_end"]
    assert [e["command_failures"] for e in ends] == [[1], []]
    assert "continued\n[exit 0" in ends[0]["result"]
    steps = [e for e in control.history(h) if e["type"] == "tool"]
    warning = "1 command failed (exit 1)"
    assert steps[0]["ok"] and warning in steps[0]["status"] and "failed" not in steps[1]["status"]
    assert warning in export.export_html(h) and warning in session.export_markdown(h)
