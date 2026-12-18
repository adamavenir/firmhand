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
    assert "public[REDACTED]" in result and f"[exit {int(fail)}" in result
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
    stopped = threading.Event()

    def run():
        with pytest.raises(mod.Cancelled):
            agent.tool_mlld({"source": 'show "ready"\nrun cmd { sleep 10 }'}, 1)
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
        assert agent.tool_mlld({"source": 'show "after"'}, 2).startswith("after\n[exit 0")
        assert agent._live.proc is proc
    finally:
        agent.close()
        thread.join(5)
    assert proc.poll() is not None
