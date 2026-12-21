"""The console and module launchers must select the same trusted mlld project."""
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import fakes
from firmhand.host import AGENT_DIR


def test_checkout_resources():
    project = Path(__file__).resolve().parents[2] / "agent"
    assert AGENT_DIR == project
    assert (project / "mlld-config.json").is_file()
    assert (project / "agent.mld").is_file()
    assert (project / "providers/openai.mld").is_file()


def test_console_and_module_share_driver(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path))
    commands = [[Path(sys.executable).with_name("firmhand")], [sys.executable, "-I", "-m", "firmhand"]]
    for command in commands:
        help_text = subprocess.check_output([*command, "--help"], cwd=tmp_path, env=env, text=True)
        assert all(flag in help_text for flag in ("--tui", "--chat", "--history", "--allow-account-change"))


def test_resume_from_other_entrypoint(tmp_path, agent_mlld):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent/agent.mld").write_text('bail "untrusted workspace"')
    home = tmp_path / ".firmhand-next"
    home.mkdir()
    env = dict(HOME=str(tmp_path), PATH=os.environ["PATH"], FIRMHAND_MLLD_BIN=agent_mlld)
    script = [[fakes.call("mlld", 1, source='show "tool result"')], [fakes.say("Initial.")], [fakes.say("Resumed.")]]
    with contextlib.closing(fakes.FakeResponses(script)) as server:
        cfg = dict(provider="openai-responses", auth="none", api_base=server.url + "/v1", model="local")
        (home / "config.json").write_text(json.dumps(cfg))
        console = Path(sys.executable).with_name("firmhand")
        output = subprocess.check_output([console, "-p", "Start."], cwd=tmp_path, env=env, text=True, timeout=30)
        assert "Initial." in output
        session, = (home / "sessions").iterdir()
        (session / "transcript.json").unlink()
        command = [sys.executable, "-I", "-m", "firmhand", "--resume", session.name, "-p", "Continue."]
        assert "Resumed." in subprocess.check_output(command, cwd=tmp_path, env=env, text=True, timeout=30)
        assert len(server.requests) == 3
        assert "tool result" in json.dumps(server.requests[-1]["input"])
