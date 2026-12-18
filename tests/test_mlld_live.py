"""Live transport contracts, including output that never has a successful final frame."""
from __future__ import annotations

import json
import sys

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