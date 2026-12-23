"""Offline external approval: only the current live review may be approved."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from fakes import load_runtime, make_session
from firmhand import hooks, session
from firmhand.runtime import mlldlive
from test_mlld_live import server


POLICY = '''policy @site = {
  .op:tool:w { ask: "review write" }
}
const .secret @x = "orchid"
exe .op:tool:w @send(v) = run cmd { touch approved }
const @r = @send(@x)
'''
GUARD = '''guard @g = match [ * => ask "review write" ]
policy @site = { .op:named:send { before: @g } }
exe @send(v) = run cmd { touch approved }
show @send("green")
'''


def configure(tmp_path, body, timeout=5):
    handler = tmp_path / "reviewer"
    handler.write_text(f'''#!{sys.executable}
import json, sys, time
from pathlib import Path
event = json.load(sys.stdin)
Path("reviewed").write_text(json.dumps(event))
print("external diagnostics", file=sys.stderr)
answer = {{"review": event["review"], "chosen": "1"}}
{body}
''')
    handler.chmod(0o755)
    session.save_setting("hooks", {"mlld_ask": {"command": str(handler), "timeout_s": timeout}})


@pytest.fixture
def reviewer(tmp_path, installed_mlld):
    if not installed_mlld:
        pytest.skip("mlld not installed")
    h = make_session(tmp_path, "", mlld_bin=installed_mlld)
    agent = load_runtime(h).Agent(h)
    agent.start()
    try:
        yield agent
    finally:
        agent.close()


def test_documented_policy_targets_the_executable(tmp_path, reviewer):
    work = tmp_path / "work"
    configure(tmp_path, 'print(json.dumps(dict(answer, chosen="2")))')
    hooks.attach(reviewer, reviewer.h, work)
    docs = (Path(__file__).parents[1] / "docs/config.md").read_text()
    policy = docs.split("### External mlld policy reviews")[1].split("```mlld")[1].split("```")[0]
    source = policy + 'exe @publish(target) = run cmd { touch approved }\nshow @publish("staging")'
    out = reviewer.tool_mlld({"source": source}, 1)
    assert (tmp_path / "reviewed").exists(), (out, (work / "approved").exists())
    event = json.loads((tmp_path / "reviewed").read_text())
    assert event["ask"]["args"] == {"target": "staging"}
    assert not (work / "approved").exists()


@pytest.mark.parametrize("source,kind", [(POLICY, "policy"), (GUARD, "guard")])
def test_only_reviewed_call_runs(tmp_path, reviewer, source, kind):
    work = tmp_path / "work"
    configure(tmp_path, 'print(json.dumps(answer))')
    hooks.attach(reviewer, reviewer.h, work)
    out = reviewer.tool_mlld({"source": source}, 1)
    assert (work / "approved").exists(), out
    event = json.loads((tmp_path / "reviewed").read_text())
    assert event["cwd"] == str(work) and event["session"] == reviewer.h.name
    assert event["ask"]["source"] == kind
    assert event["ask"]["args"]["v"] == ("green" if kind == "guard" else "[REDACTED]")
    assert "orchid" not in str(event)
    assert event["review"] not in out and "external diagnostics" not in out


@pytest.mark.parametrize("body", [
    'print(json.dumps(dict(answer, chosen="2")))',
    'print(json.dumps(dict(answer, review="earlier")))',
    'print(json.dumps(answer)); sys.exit(1)',
    'print("external junk")',
    'print(json.dumps(answer).replace("{", \'{"chosen":"2",\'))',
    'time.sleep(10); print(json.dumps(answer))',
])
def test_fail_closed(tmp_path, reviewer, body):
    work = tmp_path / "work"
    configure(tmp_path, body, timeout=1)
    hooks.attach(reviewer, reviewer.h, work)
    out = reviewer.tool_mlld({"source": POLICY, "timeout_s": 5}, 1)
    assert (tmp_path / "reviewed").exists(), out
    assert not (work / "approved").exists()
    assert "external" not in out and "timeout" not in out
    assert reviewer.tool_mlld({"source": 'show "after"'}, 2).startswith("after\n[exit 0")


def test_preflight_cannot_be_overridden(tmp_path, reviewer):
    work = tmp_path / "work"
    configure(tmp_path, 'print(json.dumps(answer))')
    hooks.attach(reviewer, reviewer.h, work)
    (work / "mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    (work / "rules.mld").write_text('policy @p = { .op:tool:w { ask: "review" } }\nexport { @p }\n')
    out = reviewer.tool_mlld({"source": "run cmd { touch approved }"}, 1)
    assert "requires approval" in out
    assert not (work / "approved").exists() and not (tmp_path / "reviewed").exists()


def test_stop_withdraws_pending_review(tmp_path, reviewer):
    configure(tmp_path, 'time.sleep(10); print(json.dumps(answer))')
    hooks.attach(reviewer, reviewer.h, tmp_path / "work")
    stopped = []

    def run():
        try:
            reviewer.tool_mlld({"source": POLICY}, 1)
        except Exception as exc:
            stopped.append(type(exc).__name__)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        until = time.monotonic() + 5
        while not (tmp_path / "reviewed").exists():
            assert time.monotonic() < until
            time.sleep(0.01)
    finally:
        reviewer.cancel()
        thread.join(2)
    assert stopped == ["Cancelled"]
    assert not (tmp_path / "work/approved").exists()


def test_agent_question_is_not_approval(tmp_path):
    binary = server(tmp_path, '''
for line in sys.stdin:
    req = json.loads(line)
    if req["method"] == "process":
        ev = {"requestId": req["id"], "type": "guard_ask", "guard_ask": {"askId": "x", "source": "person"}}
        print(json.dumps({"event": ev}), flush=True)
    elif req["method"] == "cancel":
        print(json.dumps({"id": req["id"], "error": {"code":"ABORTED"}}), flush=True)
''')
    live = mlldlive.LiveMlld([binary], str(tmp_path), dict(os.environ), str(tmp_path / "stderr"))
    try:
        req = live.request("process", asks="host")
        res = req.run(3, print, review=lambda *args: pytest.fail("unexpected review"))
        assert res["error"]["code"] == "UNSUPPORTED_ASK"
    finally:
        live.close()


def test_each_review_needs_its_own_answer(tmp_path, reviewer):
    configure(tmp_path, '''
first = Path("first")
if not first.exists():
    first.write_text(json.dumps(answer))
print(first.read_text())
''')
    hooks.attach(reviewer, reviewer.h, tmp_path / "work")
    source = POLICY.replace('  .op:tool:w', '  .secret+.op:tool:w { ask: "also review" }\n  .op:tool:w')
    reviewer.tool_mlld({"source": source}, 1)
    first = json.loads((tmp_path / "first").read_text())
    last = json.loads((tmp_path / "reviewed").read_text())
    assert first["review"] != last["review"]
    assert not (tmp_path / "work/approved").exists()


def test_script_deadline_caps_handler(tmp_path, reviewer):
    configure(tmp_path, 'time.sleep(10); print(json.dumps(answer))', timeout=20)
    hooks.attach(reviewer, reviewer.h, tmp_path / "work")
    out = reviewer.tool_mlld({"source": GUARD, "timeout_s": 1}, 1)
    assert (tmp_path / "reviewed").exists()
    # Either the run deadline or mlld's own pending-ask timer can expire first.
    assert "timeout" in out or "host did not answer the ask in time" in out
    assert not (tmp_path / "work/approved").exists()


def test_no_handler_from_project_or_agent_config(tmp_path, reviewer):
    work = tmp_path / "work"
    config = {"hooks": {"mlld_ask": {"command": "/not/a/handler"}}}
    (work / "config.json").write_text(json.dumps(config))
    reviewer.cfg.update(config)
    hooks.attach(reviewer, reviewer.h, work)
    assert reviewer.mlld_ask_hook is None
    reviewer.tool_mlld({"source": POLICY}, 1)
    assert not (work / "approved").exists()
