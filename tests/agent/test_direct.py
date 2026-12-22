"""Exercise the standalone workspace launcher without a Python agent or driver."""
import json
import os
import subprocess
from pathlib import Path

import pytest

import fakes
from firmhand.host import driver as run


@pytest.fixture(scope="module", autouse=True)
def workspace_runtime(agent_mlld):
    # A direct import on older interpreters would try to download a registry module.
    probe = 'policy @probe = { * { capabilities: { workspace_run: true } } }'
    result = subprocess.run([agent_mlld, "-e", probe], cwd=run.AGENT_DIR, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=10)
    if "Unknown key `workspace_run`" in result.stderr:
        pytest.skip("Workspace execution needs mlld with @mlld/run (mlld-lang/mlld#719)")
    assert result.returncode == 0, result.stderr


@pytest.fixture
def standalone(launch, agent_mlld, tmp_path):
    server, _ = launch

    def invoke(*responses, prompts=None, reject=None, shell=False, **options):
        server.script = list(responses)
        config = tmp_path / "direct.json"
        config.write_text(json.dumps({"auth": "none", "api_base": server.url, **options}))
        command = ["/bin/sh", run.AGENT_DIR / "direct.sh", "--config", config]
        command.extend(["--conversation"] if prompts else ["--task", "Test native input"])
        env = dict(HOME=str(tmp_path), FIRMHAND_MLLD_BIN=agent_mlld, TMPDIR=os.environ.get("TMPDIR", "/tmp"))
        env.update(OPENAI_API_KEY="marker", ANTHROPIC_API_KEY="marker")
        if shell:
            # Do not nest a second kernel box inside the test runner for these fixed local commands.
            env["MLLD_BOX"] = "off"
        result = subprocess.run(command, input=json.dumps(prompts) if prompts else None,
                                capture_output=True, text=True, timeout=45, env=env)
        if reject:
            assert result.returncode != 0 and reject in result.stderr, result.stderr
            assert not server.requests
            return
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    return server, invoke


def outputs(server):
    return [item["output"] for item in server.requests[-1]["input"] if item["type"] == "function_call_output"]


def test_direct_workspace(standalone):
    server, invoke = standalone
    Path("sample.txt").write_text("from workspace")
    reply = invoke([fakes.call("mlld", 1, source='const @text = <sample.txt>\nshow @text', description="Read"),
                    fakes.call("mlld", 2, source='output "done" to "result.txt"')], [fakes.say("All done")])
    assert reply.get("answer") == "All done" and reply["status"] == "done", reply
    assert reply["usage"]["totals"]["model_calls"] == 2
    assert "from workspace" not in str(reply)
    assert str(Path.cwd().resolve()) in str(server.requests[0]["input"])
    first, second = outputs(server)
    assert first.startswith("from workspace\n[exit 0") and ".src:file" in first
    assert second.startswith("[exit 0") and Path("result.txt").read_text().strip() == "done"
    assert not (run.AGENT_DIR / "result.txt").exists()


def test_direct_validation_and_clipping(standalone):
    server, invoke = standalone
    invoke([fakes.call("mlld", 1, source='output "bad" to "bad.txt"', timeout_s=0),
            fakes.call("other", 2, source='output "bad" to "bad.txt"'),
            fakes.call("mlld", 3, source='show "🍎abcdef🍏"')], [fakes.say("Done")], tool_output_max_chars=4)
    bad, unknown, clipped = outputs(server)
    assert "timeout_s" in bad and "unknown tool" in unknown and not Path("bad.txt").exists()
    assert clipped.startswith("🍎a\n…[5 chars truncated]…\n🍏\n[exit 0")


def test_direct_isolation(standalone):
    server, invoke = standalone
    inspect = """run cmd {
  sh -c 'if [ -n "$OPENAI_API_KEY$ANTHROPIC_API_KEY" ]; then echo present; else echo absent; fi'
}"""
    nested = 'import { @process } from @mlld/run\nconst @r = @process(\'output "bad" to "bad.txt"\')'
    reply = invoke([fakes.call("mlld", 1, source=inspect),
                    fakes.call("mlld", 2, source='const .secret @v = "not for provider"\nshow @v'),
                    fakes.call("mlld", 3, source=nested)], [fakes.say("Done")], shell=True)
    check, protected, child = outputs(server)
    assert check.startswith("absent"), check
    assert protected == "[withheld: secret]" and "not for provider" not in str(reply)
    assert "[exit 1" in child and not Path("bad.txt").exists()


def test_direct_conversation_after_tool(standalone):
    server, invoke = standalone
    reply = invoke([fakes.call("mlld", 1, source='show "ok"')], [fakes.say("First")], [fakes.say("Second")],
                   prompts=["A", "B"], max_turns=2)
    assert reply["answers"] == ["First", "Second"]
    assert len(server.requests) == 3 and len(outputs(server)) == 1
    assert server.requests[-1]["input"][-1]["content"][0]["text"] == "B"


def test_direct_workspace_turn_limit(standalone):
    server, invoke = standalone
    reply = invoke([fakes.call("mlld", 1, source='show "ok"')], max_turns=1)
    assert reply["status"] == "stopped_max_turns" and len(server.requests) == 1


def test_direct_refusal(standalone):
    server, invoke = standalone
    refusal = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}
    reply = invoke([fakes.call("mlld", 1, source='output "bad" to "bad.txt"'), refusal])
    assert reply["status"] == "refused" and len(server.requests) == 1 and not Path("bad.txt").exists()


def test_direct_workspace_guards(standalone, tmp_path):
    server, invoke = standalone
    catalog = run.AGENT_DIR / "catalog.json"
    data = json.loads(catalog.read_text())
    data["defaults"]["api_base"] = server.url
    catalog.write_text(json.dumps(data))
    invoke(auth="api_key", reject="API key")
    (tmp_path / "mlld-config.json").write_text("{}")
    invoke(reject="policy session")


def test_direct_timeout(standalone):
    server, invoke = standalone
    invoke([fakes.call("mlld", 1, source="run cmd { sleep 3 }")], [fakes.say("Done")], shell=True, bash_timeout_s=1)
    assert outputs(server) == ["[killed after 1s timeout]"]


def test_direct_dispatch_policy(standalone):
    server, invoke = standalone
    script = run.AGENT_DIR / "workspace.mld"
    policy = 'policy @testGate = { .untrusted { deny: [.op:tool:w] } }\n'
    script.write_text(policy + script.read_text())
    invoke([fakes.call("mlld", 1, source='output "bad" to "bad.txt"')], [fakes.say("Done")])
    assert "policy denied" in outputs(server)[0] and not Path("bad.txt").exists()
