"""Policy checks at the boundary between two independent mlld scripts."""
from __future__ import annotations

import base64
import json
import os
import shutil

import pytest

from fakes import make_session
from legacy_fixtures import PrivatePolicyFixture
from firmhand import session
from firmhand.runtime import mlldlive
from test_mlld_live import server


def policy_project(tmp_path, installed_mlld):
    if not installed_mlld:
        pytest.skip("mlld not installed")
    h = make_session(tmp_path, "", mlld_bin=installed_mlld)
    work = tmp_path / "work"
    (work / "mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    (work / "rules.mld").write_text('''policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [.op:tool:w] }
}
export { @rules }
''')
    return h, work


def test_project_influence_persists_across_restart_and_branch(tmp_path, installed_mlld):
    h, work = policy_project(tmp_path, installed_mlld)
    agent = PrivatePolicyFixture(h)
    agent.start()
    attempt = {"source": "run cmd { touch unexpected }"}
    try:
        output = agent.tool_mlld({"source": 'const .untrusted @x = "orchid"\nshow @x'}, 1)
        assert output.startswith("orchid\n[exit 0")
        assert "denied" in agent.tool_mlld(attempt, 2)
        parent = agent.meta["mlld_session"]
        agent.save_meta()
    finally:
        agent.close()
    assert not list((work / ".llm/tapes/firmhand").glob("*.jsonl"))
    if (work / ".llm").exists():
        shutil.rmtree(work / ".llm")
    saved = h / ".state/mlld.jsonl"
    tape = mlldlive.TapeStore(saved, True).load()
    assert tape["files"] and all(b"orchid" not in base64.b64decode(v) for v in tape["files"].values())
    for fork in (False, True):
        target = session.fork(h, items=[]) if fork else h
        original = saved.read_bytes()
        agent = PrivatePolicyFixture(target)
        agent.start()
        try:
            assert "denied" in agent.tool_mlld(attempt, 3)
            assert (agent.meta["mlld_session"] != parent) == fork
        finally:
            agent.close()
        if fork:
            assert saved.read_bytes() == original
    saved.unlink()
    agent = PrivatePolicyFixture(h)
    agent.start()
    try:
        with pytest.raises(RuntimeError, match="mlld history"):
            agent.tool_mlld(attempt, 4)
    finally:
        agent.close()
    assert not (work / "unexpected").exists()


@pytest.mark.parametrize("verdict", ["ask", "deny", "unrecognized"])
def test_no_script_runs_without_positive_check(tmp_path, verdict):
    binary = server(tmp_path, '''
for line in sys.stdin:
    req = json.loads(line)
    with open("methods", "a") as log:
        print(req["method"], file=log)
    result = {"tape": "fixture", "verdict": VERDICT}
    result["stored"] = {"files": {"run": "YQ=="}, "payloads": {}}
    print(json.dumps({"id": req["id"], "result": result}), flush=True)
'''.replace("VERDICT", repr(verdict)))
    h = make_session(tmp_path, "", mlld_bin=binary, mlld_host_session=True)
    agent = PrivatePolicyFixture(h)
    agent.start()
    hooks = []
    agent.post_bash_hook = lambda *args: hooks.append(args)
    try:
        with agent._session_lock():
            assert "was not run" in agent.tool_mlld({"source": "show 1"}, 1)
    finally:
        agent.close()
    assert not hooks
    assert (tmp_path / "work/methods").read_text().splitlines() == ["tape:open", "check", "tape:close"]


def test_host_only_records_classification_not_content(tmp_path):
    binary = server(tmp_path, '''
for line in sys.stdin:
    req = json.loads(line)
    method, rid = req["method"], req["id"]
    result = {"tape": "fixture", "verdict": "allow"}
    if method == "process":
        effect = {"type": "both", "content": "orchid", "security": {"labels": [".secret"], "influenced": True}}
        print(json.dumps({"event": {"type": "effect", "requestId": rid, "effect": effect}}))
    if method == "tape:record":
        with open("record", "w") as log:
            json.dump(req["params"], log)
    result["stored"] = {"files": {"run": "YQ=="}, "payloads": {}}
    print(json.dumps({"id": rid, "result": result}), flush=True)
''')
    h = make_session(tmp_path, "", mlld_bin=binary, mlld_host_session=True)
    agent = PrivatePolicyFixture(h)
    agent.start()
    try:
        assert "[REDACTED]" in agent.tool_mlld({"source": "show 1"}, 1)
    finally:
        agent.close()
    record = json.loads((tmp_path / "work/record").read_text())
    assert record["labels"] == [".secret", ".influenced"]
    assert "value" not in record and "orchid" not in str(record)


def test_check_error_does_not_fall_back_to_unchecked_execution(tmp_path):
    binary = server(tmp_path, """
for line in sys.stdin:
    req = json.loads(line)
    if req["method"] == "process":
        open("unexpected", "w").close()
    reply = {"result": {"tape": "fixture", "stored": {"files": {"run": "YQ=="}, "payloads": {}}}}
    if req["method"] == "check":
        reply = {"error": {"code": "CHECK_UNAVAILABLE"}}
    print(json.dumps(dict(reply, id=req["id"])), flush=True)
""")
    h = make_session(tmp_path, "", mlld_bin=binary, mlld_host_session=True)
    agent = PrivatePolicyFixture(h)
    agent.start()
    try:
        with pytest.raises(RuntimeError, match="CHECK_UNAVAILABLE"):
            agent.tool_mlld({"source": "show 1"}, 1)
    finally:
        agent.close()
    assert not (tmp_path / "work/unexpected").exists()


def test_tape_reassembles_run_suffixes_and_whole_payloads(tmp_path):
    store = mlldlive.TapeStore(tmp_path / "tape", False)
    for chunk in (b"first", b"second"):
        delta = {"files": {"run": base64.b64encode(chunk).decode()}, "payloads": {"key": "YQ=="}}
        store.append({"stored": delta, "sealed": False})
    assert store.load() == {"files": {"run": base64.b64encode(b"firstsecond").decode()}, "payloads": {"key": "YQ=="}}
    store.path.write_text("broken")
    with pytest.raises(RuntimeError, match="mlld history"):
        store.load()


def test_import_existing_project_tape_once(tmp_path, installed_mlld):
    h, work = policy_project(tmp_path, installed_mlld)
    agent = PrivatePolicyFixture(h)
    agent.start()
    live = mlldlive.LiveMlld([installed_mlld, "serve", "live", "--stdio"], str(work), dict(os.environ),
                             str(tmp_path / "stderr"))
    try:
        req = live.request("tape:open", name="firmhand", host="firmhand", session="legacy", basePath=str(work))
        tape = req.wait(5)["result"]["tape"]
        req = live.request("tape:record", tape=tape, kind="tool_result", tool="harness:firmhand/mlld",
                           toolUseId="old", labels=[".untrusted"], value="[output withheld by Firmhand]")
        assert "result" in req.wait(5)
        assert "result" in live.request("tape:close", tape=tape).wait(5)
    finally:
        live.close()
    agent.meta["mlld_session"] = "legacy"
    try:
        assert "denied" in agent.tool_mlld({"source": 'show "not allowed"'}, 1)
        assert agent.meta["mlld_store"] and (h / ".state/mlld.jsonl").exists()
    finally:
        agent.close()
