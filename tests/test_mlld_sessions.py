"""Policy checks at the boundary between two independent mlld scripts."""
from __future__ import annotations

import json

import pytest

from fakes import load_runtime, make_session
from firmhand import session
from test_mlld_live import server


def test_project_influence_persists_across_restart_and_branch(tmp_path, installed_mlld):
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
    mod = load_runtime(h)
    agent = mod.Agent(h)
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
    for fork in (False, True):
        agent = mod.Agent(h)
        agent.start()
        if fork:
            session.fork_mlld(agent.meta)
        try:
            assert "denied" in agent.tool_mlld(attempt, 3)
            assert (agent.meta["mlld_session"] != parent) == fork
        finally:
            agent.close()
    assert not (work / "unexpected").exists()
    tapes = list((work / ".llm/tapes/firmhand").glob("*.jsonl"))
    assert tapes and all("orchid" not in path.read_text() for path in tapes)


@pytest.mark.parametrize("verdict", ["ask", "deny", "unrecognized"])
def test_no_script_runs_without_positive_check(tmp_path, verdict):
    binary = server(tmp_path, '''
for line in sys.stdin:
    req = json.loads(line)
    with open("methods", "a") as log:
        print(req["method"], file=log)
    result = {"tape": "fixture", "verdict": VERDICT}
    print(json.dumps({"id": req["id"], "result": result}), flush=True)
'''.replace("VERDICT", repr(verdict)))
    h = make_session(tmp_path, "", mlld_bin=binary, mlld_host_session=True)
    agent = load_runtime(h).Agent(h)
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
    print(json.dumps({"id": rid, "result": result}), flush=True)
''')
    h = make_session(tmp_path, "", mlld_bin=binary, mlld_host_session=True)
    agent = load_runtime(h).Agent(h)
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
    reply = {"result": {"tape": "fixture"}}
    if req["method"] == "check":
        reply = {"error": {"code": "CHECK_UNAVAILABLE"}}
    print(json.dumps(dict(reply, id=req["id"])), flush=True)
""")
    h = make_session(tmp_path, "", mlld_bin=binary, mlld_host_session=True)
    agent = load_runtime(h).Agent(h)
    agent.start()
    try:
        with pytest.raises(RuntimeError, match="CHECK_UNAVAILABLE"):
            agent.tool_mlld({"source": "show 1"}, 1)
    finally:
        agent.close()
    assert not (tmp_path / "work/unexpected").exists()
