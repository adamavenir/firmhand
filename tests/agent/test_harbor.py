"""Run the uploaded Harbor payload in a local task directory with a fake provider."""
import asyncio
import contextlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import fakes


@pytest.fixture
def adapter(monkeypatch):
    class Base:
        def __init__(self, logs_dir, model_name, *args, **kwargs):
            self.logs_dir, self.model_name = logs_dir, model_name

    for module, name in (("agents.base", "BaseAgent"), ("environments.base", "BaseEnvironment"),
                         ("models.agent.context", "AgentContext")):
        monkeypatch.setitem(sys.modules, "harbor." + module, SimpleNamespace(**{name: Base}))
    spec = importlib.util.spec_from_file_location("adapter", fakes.PKG / "integrations/harbor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FirmhandAgent


class Task:
    def __init__(self, home):
        self.env = dict(PATH=os.environ["PATH"], HOME=str(home), TMPDIR=os.environ.get("TMPDIR", "/tmp"))

    async def exec(self, command, cwd=None, env=None):
        result = subprocess.run(["sh", "-c", command], env={**self.env, **(env or {})}, cwd=cwd,
                                text=True, capture_output=True, timeout=60)
        return SimpleNamespace(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    async def upload_file(self, src, dst):
        shutil.copyfile(src, dst)

    async def upload_dir(self, src, dst):
        shutil.copytree(src, dst)

    download_dir = upload_dir


def test_uploaded_native_agent(adapter, agent_mlld, tmp_path):
    task = Task(tmp_path)
    work = tmp_path / "task"
    work.mkdir()
    (work / "sample.txt").write_text("hello from Harbor")
    script = [[fakes.call("mlld", 1, source="show <sample.txt>")], [fakes.say("Finished")]]
    logs = tmp_path / "logs"
    with contextlib.closing(fakes.FakeResponses(script)) as server:
        agent = adapter(logs, "openai/gpt-6-astra", workdir=str(work), mlld_binary=agent_mlld,
                        api_base=server.url + "/t/job/v1", session_root=tmp_path / "trial's home")
        ctx = SimpleNamespace()
        asyncio.run(agent.setup(task))
        asyncio.run(agent.run("Read the sample.\nDon't run $(false).", task, ctx))
        assert server.paths == ["/t/job/v1/responses"] * 2
        assert "hello from Harbor" in str(server.requests[-1]["input"])
        assert all(not r.get("stream") and "prompt_cache_key" not in r for r in server.requests)
        assert all("Authorization" not in headers for headers in server.headers)
    assert ctx.metadata["status"] == "done" and ctx.metadata["tool_calls"] == 1
    assert (ctx.n_input_tokens, ctx.n_cache_tokens, ctx.n_output_tokens) == (2001, 1800, 100)
    assert ctx.cost_usd == pytest.approx(.00881)
    harness = logs / "harness"
    assert not list(harness.rglob("*.py"))
    sid = json.loads((harness / "result.json").read_text())["session"]
    assert (harness / "sessions" / sid / "transcript.json").is_file()


def test_proxy_never_receives_a_key(adapter, tmp_path):
    agent = adapter(tmp_path, api_base="http://proxy:8080/v1")
    assert agent._config()["auth"] == "none"
    agent.overrides["auth"] = "api_key"
    with pytest.raises(ValueError, match="unkeyed"):
        agent._config()
    assert adapter(tmp_path)._config()["auth"] == "api_key"
