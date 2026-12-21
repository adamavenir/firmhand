import contextlib
import io
import json
import secrets
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import fakes
import fake_providers as fake
from firmhand.host import driver as run
from .support import configure_api, history_events, terminal_client


def test_next_credential_cli_uses_next_defaults(tmp_path, monkeypatch, capsys):
    from firmhand.host import accounts
    monkeypatch.setenv("HOME", str(tmp_path))
    original = tmp_path / "original"
    original.mkdir()
    monkeypatch.setenv("FIRMHAND_HOME", str(original))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (original / "config.json").write_text('{"provider":"anthropic"}')
    new = tmp_path / ".firmhand-next"
    value = secrets.token_urlsafe()
    monkeypatch.setattr(sys, "stdin", io.StringIO(value + "\n"))
    monkeypatch.setattr(sys, "argv", ["firmhand", "login", "openai", "--default"])
    assert run.console() == 0
    assert (original / "auth.json").stat().st_mode & 0o777 == 0o600
    assert not (new / "auth.json").exists()
    assert accounts.command(["status"]) == 0
    out, err = capsys.readouterr()
    assert "Provider of new sessions: openai-responses" in out
    assert value not in out + err + (new / "config.json").read_text()
    store = run.auth.Store()
    with accounts.next_home():
        link = run.Connection.select(store)
        assert not link.plan and link.access == value
    assert accounts.command(["logout", "openai"]) == 0
    assert not store.api_keys()
    assert (original / "config.json").read_text() == '{"provider":"anthropic"}'


def test_cancel_first_run_does_not_start_session(launch, tmp_path, monkeypatch):
    from firmhand import tui
    server, store = launch
    store.has_login.return_value = False
    monkeypatch.setattr(sys, "argv", ["firmhand", "--tui"])
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(tui, "select", Mock(return_value=None))
    assert run.main() == 0
    tui.select.assert_called_once()
    store.access_token.assert_not_called()
    assert not server.requests
    home = tmp_path / ".firmhand-next"
    assert not (home / "config.json").exists() and not (home / "sessions").exists()
    broken = home / "config.json"
    broken.write_text("{")
    with pytest.raises(run.Stop, match="Invalid provider configuration"):
        run.main()
    tui.select.assert_called_once()
    assert broken.read_text() == "{"


def test_tui_setup_masked_key_and_logout(launch, tmp_path, monkeypatch):
    server, _ = launch
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    setup = """
from pathlib import Path
store.api_keys.return_value = {}
store.has_login.return_value = False
store.root = Path.home() / 'original'
def save(name, value):
    assert name == 'ANTHROPIC_API_KEY'
    store.api_keys.return_value = {name: value} if value else {}
store.set_api_key.side_effect = save
"""
    value = secrets.token_urlsafe().encode()
    with terminal_client(setup=setup, ready=b"Set up Firmhand") as (send, expect):
        send(b"anthropic\r")
        expect(b"enter save")
        send(value + b"\r")
        assert value not in expect(b"? for shortcuts")
        send(b"/logout\r")
        expect(b"Remove which credential")
        send(b"\r")
        expect(b"Remove this credential")
        send(b"\x1b[B\r")
        expect(b"Signed out")
        send(b"Blocked.\r")
        expect(b"before sending another message")
        send(b"\x03")
        expect(b"Cleared")
    settings = tmp_path / ".firmhand-next" / "config.json"
    assert json.loads(settings.read_text())["provider"] == "anthropic"
    assert value not in settings.read_bytes() and not server.requests
    assert not (settings.parent / "sessions").exists()


def test_tui_login_cancel_and_in_turn(launch, screen, tmp_path):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.call("mlld", 1, description="Waiting for UI", source="run cmd { sleep 2 }"),
                      fakes.call("mlld", 2, source="run cmd { touch second }")], [fakes.say("Both finished.")]]
    send(b"/login\r")
    expect(b"Set up Firmhand")
    send(b"\x1b")
    expect(b"? for shortcuts")
    send(b"Go.\r")
    expect(b"Waiting for UI")
    send(b"/login\r/logout\r/accounts\r")
    expect(b"Manage credentials between prompts")
    expect(b"Both finished.")
    assert Path("second").exists() and len(server.requests) == 2
    assert not (tmp_path / ".firmhand-next" / "config.json").exists()
    assert "/login" not in json.dumps(server.requests[-1]["input"])


def test_tui_account_selection_requires_transfer(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Old identity.")], [fakes.say("New identity.")]]
    setup = """
import contextlib
store._locked.side_effect = contextlib.nullcontext
for name in ('original', 'second'):
    store.load.return_value['accounts'][name] = dict(email=name, plan_usage=True,
        refresh_token=secrets.token_urlsafe(), access_token=secrets.token_urlsafe())
def access():
    data = store.load.return_value
    return data['accounts'][data['active']]['access_token']
store.access_token.side_effect = access
"""
    with terminal_client(setup=setup) as (send, expect):
        send(b"First.\r")
        expect(b"Old identity.")
        send(b"/accounts\r")
        expect(b"Accounts and connections")
        send(b"second\r")
        expect(b"Share working context")
        send(b"\r")
        expect(b"Transfer cancelled")
        assert len(server.requests) == 1
        send(b"/accounts\r")
        expect(b"Accounts and connections")
        send(b"second\r")
        expect(b"Share working context")
        send(b"\x1b[B\r")
        expect(b"Selected ChatGPT")
        send(b"Continue.\r")
        expect(b"New identity.")
    assert len(server.requests) == 2 and "Old identity." in json.dumps(server.requests[1]["input"])
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert "/accounts" not in json.dumps(history_events(directory))


def test_tui_chatgpt_setup_and_revoke(launch, tmp_path):
    server, _ = launch
    setup = """
import contextlib
store.has_login.return_value = False
store._locked.side_effect = contextlib.nullcontext

def register(target, *, new_account, notify, open_browser):
    assert target is store and new_account
    current = store.load.return_value['accounts']['original']
    current.update(plan_usage=True, refresh_token=secrets.token_urlsafe())
    store.has_login.return_value = True
    return current, True

def revoke(target):
    assert target is store
    store.has_login.return_value = False
    return True

store.api_keys.return_value = {}
run.auth.login = register
run.auth.logout = revoke
"""
    server.script = [[fakes.say("Connected.")]]
    with terminal_client(setup=setup, ready=b"Set up Firmhand") as (send, expect):
        send(b"add a chatgpt\r")
        expect(b"? for shortcuts")
        send(b"Try.\r")
        expect(b"Connected.")
        send(b"/logout\r")
        expect(b"Remove which credential")
        send(b"\r")
        expect(b"Remove this credential")
        send(b"\x1b[B\r")
        expect(b"Signed out")
        send(b"/status\r")
        expect(b"Sign-in required")
    assert len(server.requests) == 1
    assert not (tmp_path / ".firmhand-next" / "auth.json").exists()


def test_tui_copilot_setup_requires_consent(launch, monkeypatch, tmp_path):
    from firmhand.host import accounts
    server, store = launch
    store.root = tmp_path / "original"
    monkeypatch.setenv("FIRMHAND_HOME", str(tmp_path / ".firmhand-next"))
    bridge = Mock()
    bridge.return_value.request.return_value = {"authenticated": True}
    monkeypatch.setattr(accounts.copilot, "Bridge", bridge)
    login = accounts.Dialog(store)
    login.pick = Mock(side_effect=["copilot", False, "copilot", True])
    login.wait = lambda label, work: work(lambda _: None)
    assert not login.manage("/login")
    bridge.assert_not_called()
    assert not run.session.settings_path().exists()
    assert login.manage("/login")
    bridge.assert_called_once_with(home=store.root)
    bridge.return_value.close.assert_called_once()
    assert run.session.read_settings()["provider"] == run.providers.COPILOT
    assert not server.requests


def test_tui_local_setup_and_saved_profile(launch, tmp_path):
    server, _ = launch
    setup = "store.has_login.return_value = False"
    with contextlib.closing(fake.FakeChat([{"content": "Loopback answer."}])) as local:
        with terminal_client(setup=setup, ready=b"Set up Firmhand") as (send, expect):
            send(b"local server\r")
            expect(b"Local API base")
            send(b"\x15" + local.url.encode() + b"\r")
            expect(b"Local model ID")
            send(b"local-only\r")
            expect(b"? for shortcuts")
            send(b"/accounts\r")
            expect(b"Accounts and connections")
            send(b"\r")
            expect(b"Selected openai-chat")
            send(b"Test.\r")
            expect(b"Loopback answer.")
        assert len(local.requests) == 1 and local.requests[0]["model"] == "local-only"
    assert not server.requests
    settings = json.loads((tmp_path / ".firmhand-next" / "config.json").read_text())
    assert settings["auth"] == "none" and settings["api_base"] == local.url


def test_tui_service_preset_and_cancel(launch, monkeypatch, tmp_path):
    from firmhand.host import accounts
    server, store = launch
    monkeypatch.setenv("FIRMHAND_HOME", str(tmp_path / ".firmhand-next"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    store.api_keys.return_value = {}
    login = accounts.Dialog(store)
    login.pick = Mock(side_effect=["other", "openrouter", "other", "openrouter"])
    value = secrets.token_urlsafe()
    monkeypatch.setattr(login.tui, "secret", Mock(side_effect=[None, value]))
    assert not login.manage("/login")
    store.set_api_key.assert_not_called()
    assert not run.session.settings_path().exists()
    assert login.manage("/login")
    store.set_api_key.assert_called_once_with("OPENROUTER_API_KEY", value)
    settings = run.session.read_settings()
    assert settings["model"] and settings["api_base"] == "https://openrouter.ai/api/v1"
    assert value not in json.dumps(settings) and not server.requests


def test_tui_model_and_effort_switch(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say(text)] for text in ("Alpha reply", "Beta reply", "Gamma reply")]
    with terminal_client("--model", "gpt-6.1-sol") as (send, expect):
        send(b"First\r")
        expect(b"Alpha reply")
        send(b"Second\x1bp")
        expect(b"unlisted model")
        send(b"\x1b[B\r")
        expect(b"Selected")
        send(b"\r")
        expect(b"Beta reply")
        send(b"/model test-model\r")
        expect(b"Selected ChatGPT \xc2\xb7 test-model")
        send(b"/effort\r")
        expect(b"Reasoning effort")
        send(b"\x1b[A\x1b[A\r")
        expect(b"test-model \xc2\xb7 low")
        send(b"Third\r")
        expect(b"Gamma reply")
    first, second, third = server.requests
    assert second["model"] != first["model"] and "Second" in json.dumps(second["input"])
    assert third["model"] == "test-model" and third["reasoning"]["effort"] == "low"
    assert len({r["prompt_cache_key"] for r in server.requests}) == 1
    assert "Alpha reply" in json.dumps(third["input"]) and "Beta reply" in json.dumps(third["input"])
    assert "/effort" not in json.dumps(third["input"]) and "/model" not in json.dumps(third["input"])
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 3


def test_tui_unlisted_model_before_first_prompt(launch):
    server, _ = launch
    server.script = [[fakes.say("Typed choice")]]
    with terminal_client() as (send, expect):
        send(b"/model\r")
        expect(b"unlisted model")
        send(b"fixture-mx\x7fodel\r")
        expect(b"Selected ChatGPT")
        send(b"Hello\r")
        expect(b"Typed choice")
    request, = server.requests
    assert request["model"] == "fixture-model"


def test_tui_transfer_requires_confirmation(launch, tmp_path, monkeypatch):
    server, _ = launch
    data = b"GIF89atransfer"
    Path("chart.gif").write_bytes(data)
    server.script = [[fakes.say("New answer")]]
    with contextlib.closing(fake.FakeChat([{"content": "Old answer"}])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.CHAT, api.url, model="local-example")
        with terminal_client() as (send, expect):
            send(b"First chart.gif\r")
            expect(b"Old answer")
            Path("chart.gif").unlink()
            part = api.requests[0]["messages"][-1]["content"][-1]
            assert part == {"type": "image_url", "image_url": {"url": run.agent.image_part(data)["image_url"]}}
            send(b"/provider openai-responses\r")
            expect(b"Share working context")
            send(b"\r")
            expect(b"Kept current")
            assert not server.requests
            send(b"/provider openai-responses\r")
            expect(b"Share working context")
            send(b"\x1b[B\r")
            expect(b"Selected")
            assert not server.requests
            send(b"Next\r")
            expect(b"New answer")
        assert len(api.requests) == 1
    request, = server.requests
    assert request["input"][0]["content"][-1] == run.agent.image_part(data)
    assert "Old answer" in json.dumps(request["input"]) and "/provider" not in json.dumps(request["input"])


def test_tui_chat_provider_label(launch, tmp_path, monkeypatch):
    with contextlib.closing(fake.FakeChat([{"content": "Chat works."}])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.CHAT, api.url, model="local-example")
        with terminal_client() as (send, expect):
            send(b"Start.\r")
            expect(b"Chat works.")
            assert api.requests[0]["model"] == "local-example"
