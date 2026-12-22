"""Run the shipped loop as a file, with neither a live SDK process nor a Python driver."""
import json
import subprocess

import fakes
from firmhand.host import driver as run


def test_direct_bootstrap(launch, agent_mlld, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Native answer")], [fakes.call("mlld", 1, source='show "hello"', description="Print")]]
    config = tmp_path / "direct.json"
    command = [agent_mlld, str(run.AGENT_DIR / "agent.mld"), "--task", "Test native input", "--config", str(config)]

    def direct(auth):
        config.write_text(json.dumps(dict(auth=auth, api_base=server.url, model="gw-gpt-6-astra")))
        return subprocess.run(command, capture_output=True, text=True, timeout=15, env={"HOME": str(tmp_path)})

    for mode in ("auto", "api_key"):
        assert direct(mode).returncode != 0
    assert not server.requests
    result = direct("none")
    assert result.returncode == 0, result.stderr.splitlines()[-1]
    reply = json.loads(result.stdout)
    assert reply["answer"] == "Native answer" and reply["status"] == "done"
    assert reply["usage"]["totals"]["input_tokens"] == 1000
    assert reply["balance"]["cost_known"] and reply["balance"]["cost_usd"] > 0
    body, = server.requests
    assert body["model"] == "gw-gpt-6-astra" and body["stream"]
    assert "<context>" in str(body["input"]) and "Test native input" in str(body["input"])
    assert "{transcript_path}" not in body["instructions"] and "transcript.json" in body["instructions"]
    assert json.loads(direct("none").stdout)["status"] == "requires_workspace"
    assert len(server.requests) == 2