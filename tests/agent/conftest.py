import os
import secrets
import shutil
import sys
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import terminal_client


@pytest.fixture(autouse=True)
def offline_mlld():
    """The legacy tool stub cannot interpret the agent; only the model servers are fake here."""


@pytest.fixture(scope="session")
def agent_mlld(request, installed_mlld):
    if not installed_mlld:
        if request.config.getoption("--real-mlld"):
            pytest.fail("--real-mlld requires mlld on PATH")
        pytest.skip("agent integration requires mlld on PATH")
    return installed_mlld


@pytest.fixture
def launch(tmp_path, monkeypatch, agent_mlld):
    server = fakes.FakeResponses([])
    # Redirect the *test copy*, not the production provider: the user cannot configure a bearer destination.
    root = tmp_path / "driver"
    shutil.copytree(run.AGENT_DIR, root)
    module = root / "providers/openai.mld"
    source = module.read_text()
    source = source.replace("https://api.openai.com", server.url).replace("api.openai.com", "127.0.0.1")
    assert "https://" not in source and server.url + "/v1/responses" in source
    policy = 'policy @fixture = { * { http: { private_hosts: ["' + server.url[7:] + '"] } } }\n'
    module.write_text(policy + source)
    monkeypatch.setattr(run, "AGENT_DIR", root)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("FIRMHAND_HOME", raising=False)
    monkeypatch.setenv("FIRMHAND_MLLD_BIN", agent_mlld)
    work = tmp_path / "workspace"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "argv", ["firmhand", "-p", "Compute a number."])
    store = Mock()
    store.has_login.return_value = True
    store.load.return_value = {"active": "original"}

    def issue(**kwargs):
        data = store.load.return_value
        value = secrets.token_urlsafe()
        data["accounts"] = {data["active"]: {"access_token": value}}
        return value

    store.access_token.side_effect = issue
    monkeypatch.setattr(run.auth, "Store", Mock(return_value=store))
    try:
        yield server, store
    finally:
        server.close()


@pytest.fixture
def updates(monkeypatch):
    sent = []
    request = run.mlldlive.LiveMlld.request

    def record(self, method, **params):
        if method == "state:update" and params["path"] == "ack":
            sent.append(params["value"])
        if method == "host:result" or (method == "state:update" and params["path"] == "saved"):
            value = params["value"]
            if isinstance(value, dict) and "turn" in value and ("append" in value or "replace" in value):
                sent.append(value)
        return request(self, method, **params)

    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", record)
    return sent


@pytest.fixture
def provider_call(launch):
    binary = os.environ["FIRMHAND_MLLD_BIN"]
    live = run.mlldlive.LiveMlld([binary, "serve", "live", "--stdio"], str(run.AGENT_DIR), dict(os.environ), os.devnull)

    def call(function, *, module="./providers/openai.mld", **args):
        frame = live.request("call", module=module, function=function, args=args, noEffects=True).wait(5)
        assert "error" not in frame, frame.get("error")
        return frame["result"]["value"]

    try:
        yield call
    finally:
        live.close()


@pytest.fixture
def screen(launch):
    with terminal_client() as client:
        yield client
