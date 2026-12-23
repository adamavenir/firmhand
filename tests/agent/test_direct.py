"""Exercise the standalone workspace launcher without a Python agent or driver."""
import contextlib
import json
import os
import secrets
import subprocess
from pathlib import Path

import pytest

import fake_providers as fake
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

    def invoke(*responses, prompts=None, reject=None, shell=False, api=server, keys=None, **options):
        api.script = list(responses)
        config = tmp_path / "direct.json"
        config.write_text(json.dumps({"auth": "none", "api_base": api.url, **options}))
        command = ["/bin/sh", run.AGENT_DIR / "direct.sh", "--config", config]
        command.extend(["--conversation"] if prompts else ["--task", "Test native input"])
        env = dict(HOME=str(tmp_path), FIRMHAND_MLLD_BIN=agent_mlld, TMPDIR=os.environ.get("TMPDIR", "/tmp"))
        env.update(keys if keys is not None else dict(OPENAI_API_KEY="marker", ANTHROPIC_API_KEY="marker"))
        if shell:
            # Do not nest a second kernel box inside the test runner for these fixed local commands.
            env["MLLD_BOX"] = "off"
        result = subprocess.run(command, input=json.dumps(prompts) if prompts else None,
                                capture_output=True, text=True, timeout=45, env=env)
        if reject:
            assert result.returncode != 0 and reject in result.stderr, result.stderr
            assert not api.requests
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
    _, invoke = standalone
    invoke(auth="api_key", reject="official endpoint")
    invoke(auth="api_key", keys={}, reject="Set OPENAI_API_KEY")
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


def pin_test_provider(api):
    # Change the official destinations only in the agent copy. Keyed tests never contact a public host.
    root = run.AGENT_DIR
    catalog = root / "catalog.json"
    data = json.loads(catalog.read_text())
    data["defaults"]["api_base"] = api.url
    catalog.write_text(json.dumps(data))
    bootstrap = root / "bootstrap.mld"
    bootstrap.write_text(bootstrap.read_text().replace("https://api.anthropic.com", api.url))
    transport = root / "providers/transport.mld"
    source = transport.read_text().replace("api.anthropic.com", "127.0.0.1").replace("api.openai.com", "127.0.0.1")
    policy = 'policy @localProvider = { * { http: { private_hosts: ["' + api.url[7:] + '"] } } }\n'
    transport.write_text(policy + source)


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_direct_keyed_workspace(standalone, provider):
    _, invoke = standalone
    servers = {"openai-responses": fakes.FakeResponses, "openai-chat": fake.FakeChat, "anthropic": fake.FakeAnthropic}
    keys = {name: secrets.token_urlsafe() for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
    with contextlib.closing(servers[provider]([])) as api:
        pin_test_provider(api)
        args = {"source": 'const @text = <sample.txt>\nshow @text', "description": "Read"}
        Path("sample.txt").write_text("workspace result")
        script = {
            "openai-responses": [[fakes.call("mlld", 1, **args)], [fakes.say("Done")]],
            "openai-chat": [{"tool_calls": [("mlld", args)]}, {"content": "Done"}],
            "anthropic": [[fake.tool_use("mlld", 1, **args)], [fake.text("Done")]],
        }
        reply = invoke(*script[provider], provider=provider, api=api, keys=keys, auth="api_key", model="custom")
        assert reply["status"] == "done" and reply["answer"] == "Done"
        assert reply["usage"]["totals"]["model_calls"] == len(api.requests) == 2
        assert "workspace result" in str(api.requests[1])
        assert not any(key in str((api.requests, reply)) for key in keys.values())
        for raw in api.headers:
            headers = {name.lower(): value for name, value in raw.items()}
            if provider == "anthropic":
                assert headers.get("x-api-key") == keys["ANTHROPIC_API_KEY"] and "authorization" not in headers
            else:
                assert headers.get("authorization") == "Bearer " + keys["OPENAI_API_KEY"] and "x-api-key" not in headers


def test_direct_keyed_isolation(standalone):
    server, invoke = standalone
    pin_test_provider(server)
    keys = {name: secrets.token_urlsafe() for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")}
    # Reserve both the selected and absent provider sources. Neither check ever prints a value.
    selected = '''secret @alias = { from: "env:OPENAI_API_KEY", as: "CHECK" }
run cmd { true } using secret:alias'''
    absent = '''policy @child = { * { secrets: { alias: { from: "env:ANTHROPIC_API_KEY", as: "CHECK" } } } }
run cmd { true } using secret:alias'''
    inspect = """run cmd {
  sh -c 'if [ -n "$OPENAI_API_KEY$ANTHROPIC_API_KEY" ]; then echo present; else echo absent; fi'
}"""
    ambient = 'const @status = @input.env.OPENAI_API_KEY ? "present" : "absent"\nshow @status'
    calls = [fakes.call("mlld", i, source=source) for i, source in enumerate([selected, absent, inspect, ambient], 1)]
    reply = invoke(calls, [fakes.say("Done")], auth="api_key", keys=keys, shell=True)
    direct, policy, command, env = outputs(server)
    assert "POLICY_DENIED" in direct and "POLICY_DENIED" in policy
    assert command.startswith("absent") and env.startswith("absent") and reply["answer"] == "Done"


def test_direct_requires_reserved_source_denial(standalone):
    server, invoke = standalone
    pin_test_provider(server)
    # A missing environment variable alone is not proof that this interpreter has the #723 fix.
    script = run.AGENT_DIR / "workspace.mld"
    script.write_text(script.read_text().replace("env:FIRMHAND_NEXT_ACCESS", "env:UNRESERVED_TEST_SOURCE"))
    invoke(auth="api_key", reject="workspace credential isolation")
