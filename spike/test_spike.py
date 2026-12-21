"""Run the actual agent and workspace interpreters. The only HTTP server is local."""
import contextlib
import io
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

import run

sys.path.insert(0, str(run.HERE.parent / "tests"))
import fakes
import fake_providers as fake


@pytest.fixture
def launch(tmp_path, monkeypatch):
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        pytest.skip("mlld is not installed")
    server = fakes.FakeResponses([])
    # Redirect the *test copy*, not the production provider: the user cannot configure a bearer destination.
    root = tmp_path / "driver"
    root.mkdir()
    shutil.copy(run.HERE / "agent.mld", root)
    for name in ("transport", "chat", "chat_options", "anthropic", "copilot"):
        shutil.copy(run.HERE / f"{name}.mld", root)
    shutil.copy(run.HERE / "history.mld", root)
    shutil.copy(run.HERE / "sessions.mld", root)
    shutil.copy(run.HERE / "tools.mld", root)
    shutil.copy(run.HERE / "usage.mld", root)
    shutil.copy(run.HERE / "settings.mld", root)
    shutil.copy(run.HERE / "retry.mld", root)
    shutil.copy(run.HERE / "transcript.mld", root)
    shutil.copy(run.HERE / "mlld-config.json", root)
    source = (run.HERE / "openai.mld").read_text()
    source = source.replace("https://api.openai.com", server.url).replace("api.openai.com", "127.0.0.1")
    assert "https://" not in source and server.url + "/v1/responses" in source
    policy = 'policy @fixture = { * { http: { private_hosts: ["' + server.url[7:] + '"] } } }\n'
    (root / "openai.mld").write_text(policy + source)
    monkeypatch.setattr(run, "HERE", root)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FIRMHAND_HOME", str(tmp_path / "original"))
    monkeypatch.setenv("FIRMHAND_MLLD_BIN", binary)
    work = tmp_path / "workspace"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, "argv", ["run.py", "-p", "Compute a number."])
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


def configure_api(tmp_path, monkeypatch, provider, url, **options):
    home = tmp_path / ".firmhand-next"
    home.mkdir(exist_ok=True)
    config = dict(provider=provider, api_base=url, auth="api_key", api_key_env="FIXTURE_KEY", **options)
    (home / "config.json").write_text(json.dumps(config))
    monkeypatch.setenv("FIXTURE_KEY", secrets.token_urlsafe())


@pytest.mark.parametrize("stream", [True, False])
def test_api_key_responses(launch, tmp_path, monkeypatch, stream):
    server, store = launch
    store.has_login.return_value = False
    configure_api(tmp_path, monkeypatch, run.providers.RESPONSES, server.url + "/v1", stream=stream,
                  max_output_tokens=1024)
    server.script = [[fakes.say("Key response.")]]
    assert run.main() == 0
    assert server.paths == ["/v1/responses"]
    body, = server.requests
    assert body["max_output_tokens"] == 1024 and body["stream"] == stream
    key = os.environ["FIXTURE_KEY"]
    assert any(k.lower() == "authorization" and v == "Bearer " + key for k, v in server.headers[0].items())
    assert all(key.encode() not in p.read_bytes() for p in (tmp_path / ".firmhand-next").rglob("*") if p.is_file())
    store.access_token.assert_not_called()


def test_cli_switch_preserves_context_and_accounting(launch, tmp_path, monkeypatch):
    server, _ = launch
    blocks = [fake.thinking("Private thought", "private-signature"), fake.text("Checking"),
              fake.tool_use("mlld", 1, source='show "portable-result"')]
    with contextlib.closing(fake.FakeAnthropic([blocks, [fake.text("Finished.")]])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-opus-4-8")
        assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    before = fakes.meta(directory)
    args = ["--resume", directory.name, "--provider", "openai-responses", "-p", "Continue"]
    server.script = [[fakes.say("Switched")], [fakes.say("Still switched")]]
    with pytest.raises(run.Stop, match="allow-account-change"):
        run.main(args)
    assert not server.requests and before == fakes.meta(directory)
    assert run.main(args + ["--allow-account-change", "--model", "test-model", "--effort", "high"]) == 0
    (directory / "transcript.json").unlink()
    assert run.main(args) == 0
    for request in server.requests:
        assert request["model"] == "test-model" and request["reasoning"]["effort"] == "high"
        items = request["input"]
        call, = [i for i in items if i["type"] == "function_call"]
        output, = [i for i in items if i["type"] == "function_call_output"]
        assert output["call_id"] == call["call_id"] and "portable-result" in output["output"]
        assert "Finished." in json.dumps(items) and "private-signature" not in json.dumps(items)
        assert all(i.get("content") for i in items if i.get("role") == "assistant")
    with run.conversation(os.environ["FIRMHAND_MLLD_BIN"], directory) as history:
        original = history.replay((run.HERE / "history.mld").read_text(), 2)
    assert "private-signature" in json.dumps(original["items"])
    after = fakes.meta(directory)
    assert after["session_id"] == before["session_id"] and after["tool_calls"] == 1
    assert after["model_calls"] == 4 and after["input_tokens"] > before["input_tokens"]


def test_resume_effort_uses_checkpoint_model(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Initial")], [fakes.say("Changed")]]
    home = tmp_path / ".firmhand-next"
    home.mkdir()
    efforts = {run.session.DEFAULT_MODEL: "low medium", "other": "none high"}
    (home / "models.json").write_text(json.dumps({"efforts": {"api.openai.com": efforts}}))
    assert run.main(["--model", "other", "-p", "First"]) == 0
    directory, = (home / "sessions").iterdir()
    args = ["--resume", directory.name, "-p", "Next", "--effort"]
    with pytest.raises(run.Stop, match="effort"):
        run.main(args + ["medium"])
    assert run.main(args + ["off"]) == 0
    assert len(server.requests) == 2 and server.requests[-1]["reasoning"]["effort"] == "none"


def test_model_transition_and_invalid_effort(launch, tmp_path, provider_call):
    server, _ = launch
    with pytest.raises(run.Stop, match="effort"):
        run.main(["--model", "test-model", "--effort", "impossible", "-p", "No"])
    assert not server.requests and not (tmp_path / ".firmhand-next" / "sessions").exists()
    previous = {"model": "one", "effort": "high", "api_base": "not-a-route"}
    for request, expected in [({"effort": "low"}, ("one", "low", False)), ({"model": "two"}, ("two", None, True))]:
        plan = provider_call("transition", module="./settings.mld", previous=previous, requested=request,
                             transfer=False)
        assert plan == dict(zip(("model", "effort", "convert"), expected))
    items = [{"type": "reasoning", "encrypted_content": "hidden"},
             {"type": "message", "role": "assistant", "content": [], "vendor": {"anthropic": {"signature": "hidden"}}},
             {"type": "function_call", "id": "hidden", "vendor": {"signature": "hidden"}, "name": "mlld",
              "arguments": "{}", "call_id": "call-1"},
             {"type": "function_call_output", "call_id": "call-1", "output": "ok"}]
    portable = provider_call("portable", module="./transcript.mld", items=items)
    assert len(portable) == 2 and portable[-1] == items[-1] and "hidden" not in json.dumps(portable)
    raw = "abc|123" * 12
    cfg = {"model": "claude-opus-4-8", "prompt": "example", "user": "example"}
    body = provider_call("anthropicBody", module="./anthropic.mld", cfg=cfg,
                         items=[dict(it, call_id=raw) for it in portable])
    call, result = body["messages"]
    assert call["content"][0]["id"] == result["content"][0]["tool_use_id"] == run.providers._anthropic_id(raw, {})


def test_provider_resume_pins_key_and_destination(launch, tmp_path, monkeypatch):
    server, _ = launch
    configure_api(tmp_path, monkeypatch, run.providers.RESPONSES, server.url + "/v1")
    server.script = [[fakes.say("First")], [fakes.say("Again")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    path = directory / "config.json"
    saved = json.loads(path.read_text())
    saved.update(api_base=server.url + "/unexpected", api_key_env="UNSET", auth="chatgpt")
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Continue"])
    assert run.main() == 0
    monkeypatch.setenv("FIXTURE_KEY", secrets.token_urlsafe())
    with pytest.raises(run.Stop, match="allow-account-change"):
        run.main()
    assert server.paths == ["/v1/responses"] * 2


def test_chat_provider(launch, tmp_path, monkeypatch):
    extra = {"extra_content": {"google": {"thought_signature": "sample"}}}
    first = {"reasoning": "Working", "reasoning_details": [{"index": 0, "type": "text", "text": "Thinking"}],
             "tool_calls": [("mlld", {"source": 'show "7"'}, extra), ("mlld", {"source": 'show "8"'})]}
    with contextlib.closing(fake.FakeChat([first, ("json", {"content": "Done!"}), {"content": "Resumed!"}])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.CHAT, api.url, model="gemini-3-pro")
        assert run.main() == 0
        assert api.paths == ["/chat/completions"] * 2
        assert api.requests[0]["stream_options"] == {"include_usage": True}
        assert api.requests[0]["tools"][0]["function"]["name"] == "mlld"
        messages = api.requests[1]["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "tool", "user"]
        assert messages[1]["content"].endswith("Compute a number.\n") and messages[-1]["content"]
        assert messages[2]["reasoning_content"] == "Working"
        assert messages[2]["reasoning_details"] == first["reasoning_details"]
        assert messages[2]["tool_calls"][0]["extra_content"] == extra["extra_content"]
        assert [m["tool_call_id"] for m in messages[3:5]] == ["call_0_0", "call_0_1"]
        assert "7" in messages[3]["content"] and "8" in messages[4]["content"]
        directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
        meta = fakes.meta(directory)
        assert meta["cached_tokens"] == 1600 and meta["reasoning_tokens"] == 10
        (directory / "transcript.json").unlink()
        monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Continue"])
        assert run.main() == 0
        assert api.requests[-1]["messages"][2:5] == messages[2:5]


def test_chat_gateway_fallback_without_key(launch, tmp_path, monkeypatch):
    with contextlib.closing(fake.FakeChat([("error", 400, {"error": "stream_options"}), {"content": "OK"}])) as api:
        home = tmp_path / ".firmhand-next"
        home.mkdir()
        cfg = dict(provider=run.providers.CHAT, api_base=api.url, auth="none", model="local", max_output_tokens=100)
        (home / "config.json").write_text(json.dumps(cfg))
        assert run.main() == 0
        first, second = api.requests
        assert first.pop("stream_options") and first == second and first["max_tokens"] == 100
        assert all("authorization" not in h for h in api.headers)


def test_chat_rejects_partial_calls_and_refusals(provider_call):
    msg = {"tool_calls": [{"function": {"name": "mlld", "arguments": "{}"}}]}
    for reason in ["length", "content_filter", None]:
        body = {"choices": [{"message": msg, "finish_reason": reason}]}
        result = provider_call("assembleChat", module="./chat.mld", body=body)
        assert result.get("refusal") or result["status"] == "interrupted"
        assert not result.get("output")
    chunks = [{"choices": [{"delta": msg}]}]
    stream = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    assert provider_call("assembleChat", module="./chat.mld", body=stream)["status"] == "interrupted"


@pytest.mark.parametrize("host, model", [("api.mistral.ai", "mistral-large-4"), ("api.deepseek.com", "deepseek-v4"),
                                         ("openrouter.ai", "anthropic/claude-opus-4-8")])
def test_chat_wire_parity(provider_call, tmp_path, host, model):
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(provider=run.providers.CHAT, api_base=f"https://{host}/v1", model=model,
                         reasoning_effort="high", max_output_tokens=123, request_extra={"temperature": 0.25})
    reference.user, reference.prompt = "example", "Instructions"
    reference.provider = run.providers.Chat()
    call = {"id": "short", "type": "function", "function": {"name": "mlld", "arguments": "{}"}}
    reference.items = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                       {"role": "tool", "tool_call_id": "short", "content": "OK"}, {"role": "user", "content": "Next"}]
    expected = reference.provider.body(reference)
    cfg = {"model": model, "user": reference.user, "prompt": reference.prompt, "effort": "high", "hostname": host,
           "max_output_tokens": 123, "request_extra": {"temperature": 0.25}}
    items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
             {"type": "function_call", "name": "mlld", "call_id": "short", "arguments": "{}"},
             {"type": "function_call_output", "call_id": "short", "output": "OK"},
             {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Next"}]}]
    actual = provider_call("chatBody", module="./chat.mld", cfg=cfg, items=items)
    assert actual == expected


def test_chat_effort_parity(provider_call):
    for host, slug in [("openrouter.ai", "claude-opus"), ("api.deepseek.com", "deepseek-v4"),
                       ("api.z.ai", "glm-5.3"), ("api.moonshot.ai", "kimi-k2.7"), ("api.groq.com", "gpt-oss"),
                       ("generativelanguage.googleapis.com", "gemini-3"), ("api.mistral.ai", "mistral-medium-3"),
                       ("api.qwencloud.com", "qwen4"), ("api.minimax.io", "minimax-m4"), ("local", "gpt-5")]:
        for effort in ["off", "high"]:
            actual = provider_call("effort", module="./chat_options.mld", host=host, slug=slug, effort=effort)
            assert actual == run.providers._chat_effort(effort, host, slug), (host, slug, effort)


def test_anthropic_provider(launch, tmp_path, monkeypatch):
    thought = fake.thinking("Consider the file", "sample-signature")
    blocks = [thought, fake.text("Checking"), fake.tool_use("mlld", 1, source='show "hello"'),
              fake.tool_use("mlld", 2, source='show "world"')]
    with contextlib.closing(fake.FakeAnthropic([blocks, [fake.text("Finished.")], [fake.text("Resumed.")]])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-opus-4-8")
        assert run.main() == 0
        assert api.paths == ["/v1/messages"] * 2
        assert all(h.get("x-api-key") == os.environ["FIXTURE_KEY"] and "authorization" not in h for h in api.headers)
        first, second = api.requests
        assert first["max_tokens"] == 128000 and first["thinking"]["type"] == "adaptive"
        assert first["tools"][0]["input_schema"]["required"] == ["source", "description"]
        messages = second["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user", "system"]
        assert messages[0]["content"][0]["text"].endswith("Compute a number.\n") and messages[-1]["content"]
        assert messages[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert messages[1]["content"] == blocks
        assert [b["tool_use_id"] for b in messages[2]["content"]] == [b["id"] for b in blocks[2:]]
        assert "hello" in messages[2]["content"][0]["content"]
        directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
        meta = fakes.meta(directory)
        assert meta["input_tokens"] == 2000 and meta["output_tokens"] == 80
        assert meta["cached_tokens"] == 1700 and meta["cache_write_tokens"] == 100
        (directory / "transcript.json").unlink()
        monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Continue"])
        assert run.main() == 0
        assert api.requests[-1]["messages"][1]["content"] == blocks


@pytest.mark.parametrize("stop", ["cut", "max_tokens", "refusal"])
def test_anthropic_no_unfinished_tool(launch, tmp_path, monkeypatch, stop):
    blocks = [fake.tool_use("mlld", 1, source='show "forbidden"')]
    entry = ("cut", blocks) if stop == "cut" else (blocks, stop)
    execute = Mock(side_effect=AssertionError("ran a tool from an unfinished Claude response"))
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    with contextlib.closing(fake.FakeAnthropic([entry])) as api:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-haiku-4-5")
        assert run.main() == 1 and len(api.requests) == 1
        assert "thinking" not in api.requests[0] and api.requests[0]["max_tokens"] == 64000
        execute.assert_not_called()


def test_anthropic_json_and_images(provider_call):
    module = "./anthropic.mld"
    redacted = {"type": "redacted_thinking", "data": "opaque"}
    msg = {"content": [redacted, fake.text("Hello")], "stop_reason": "end_turn"}
    reply = provider_call("assembleAnthropic", module=module, body=msg)
    image = {"type": "input_image", "image_url": "data:image/png;base64,abcd"}
    user = {"type": "message", "role": "user", "content": [image]}
    cfg = dict(model="claude-sonnet-4-6", prompt="Hello", user="example", stream=False,
               reasoning_effort="off", parallel_tool_calls=False)
    body = provider_call("anthropicBody", module=module, cfg=cfg, items=[user, *reply["output"]])
    assert body["messages"][1]["content"] == msg["content"]
    assert body["messages"][0]["content"][0]["source"] == {"type": "base64", "media_type": "image/png", "data": "abcd"}
    assert body["tool_choice"]["disable_parallel_tool_use"] and not body["stream"]
    assert body["thinking"] == {"type": "disabled"} and "output_config" not in body


def test_chat_split_reasoning_details(provider_call):
    parts = [{"type": "reasoning.text", "index": 0, "text": text} for text in ["first", " second"]]
    chunks = [{"choices": [{"delta": {"reasoning_details": [part]}}]} for part in parts]
    chunks.append({"choices": [{"finish_reason": "stop", "delta": {"content": "OK"}}]})
    stream = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    result = provider_call("assembleChat", module="./chat.mld", body=stream)
    assert result["output"][0]["vendor"]["reasoning_details"] == [{**parts[0], "text": "first second"}]


def setup_sdk(tmp_path, monkeypatch, **options):
    from firmhand.runtime import copilot

    home = tmp_path / ".firmhand-next"
    home.mkdir()
    cfg = dict(provider="copilot", model="gpt-5", **options)
    (home / "config.json").write_text(json.dumps(cfg))
    bridge = Mock()
    monkeypatch.setattr(copilot, "Bridge", Mock(return_value=bridge))
    return bridge


def test_copilot_provider(launch, tmp_path, monkeypatch):
    server, store = launch
    bridge = setup_sdk(tmp_path, monkeypatch)
    store.has_login.return_value = False
    calls = []

    def sdk(operation, body=None):
        if operation == "status":
            return {"authenticated": True, "login": "fixture-user"}
        assert operation == "call"
        calls.append(body)
        msg = {"role": "assistant", "content": "Done."}
        if len(calls) == 1:
            fn = {"name": "mlld", "arguments": json.dumps({"source": 'show "echo"'})}
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "one", "function": fn}]}
        return {"model": "gpt-5", "status": "completed", "output": msg, "_provider_context_window": 12345,
                "usage": {"input_tokens": 50, "output_tokens": 10}}

    bridge.request.side_effect = sdk
    assert run.main() == 0
    assert not server.requests and len(calls) == 2
    assert calls[0]["items"][0]["content"].endswith("Compute a number.\n")
    assert calls[0]["expected_login"] == "fixture-user"
    assert [t["name"] for t in calls[0]["tools"]] == ["mlld"]
    assert calls[1]["items"][2]["tool_call_id"] == "one" and "echo" in calls[1]["items"][2]["content"]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["copilot_window"] == {"model": "gpt-5", "limit": 12345} and meta["input_tokens"] == 100
    assert "fixture-user" not in json.dumps(history_events(directory, conversation=True))
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    store.access_token.assert_not_called()
    bridge.close.assert_called_once()


@pytest.mark.parametrize("case", ["switch", "retry", "refusal"])
def test_copilot_account_and_recovery(launch, tmp_path, monkeypatch, case):
    from firmhand.runtime import copilot

    bridge = setup_sdk(tmp_path, monkeypatch)
    calls = []
    login = "first"

    def sdk(operation, body=None):
        nonlocal login
        if operation == "status":
            return {"authenticated": True, "login": login}
        calls.append(body)
        if case == "retry" and len(calls) == 1:
            raise copilot.CopilotError("untrusted detail", 503)
        if case == "retry":
            return {"status": "completed", "output": {"content": "OK"}, "model": "gpt-5", "usage": {}}
        login = "second"
        fn = {"name": "mlld", "arguments": json.dumps({"source": 'show "test"'})}
        reply = {"status": "completed", "usage": {}, "output": {"tool_calls": [{"id": "id", "function": fn}]}}
        if case == "refusal":
            reply["refusal"] = {"type": "content_filter"}
        return reply

    bridge.request.side_effect = sdk
    runner = Mock(return_value="result")
    monkeypatch.setattr(run.Spike, "tool_mlld", runner)
    assert run.main() == (0 if case == "retry" else 1)
    assert len(calls) == (2 if case == "retry" else 1) and calls[0] == calls[-1]
    assert runner.call_count == (1 if case == "switch" else 0)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert all(b"untrusted detail" not in p.read_bytes() for p in directory.rglob("*") if p.is_file())
    if case == "switch":
        assert "account changed" in fakes.meta(directory)["finish_summary"]


def test_copilot_rejects_custom_destination(launch, tmp_path, monkeypatch):
    bridge = setup_sdk(tmp_path, monkeypatch, api_base=launch[0].url)
    with pytest.raises(run.Stop, match="official SDK"):
        run.main()
    bridge.request.assert_not_called()


def test_subscription_turn(launch, tmp_path, capsys, monkeypatch):
    server, store = launch
    assert not issubclass(run.Spike, run.agent.Agent)
    monkeypatch.setattr(run.agent.Agent, "__init__", Mock(side_effect=AssertionError("Python agent created")))
    monkeypatch.setattr(run.providers.Responses, "body", Mock(side_effect=AssertionError("Python built a request")))
    monkeypatch.setattr(run.providers.Responses, "digest", Mock(side_effect=AssertionError("Python parsed a reply")))
    monkeypatch.setattr(run.providers.Responses, "tool_result", Mock(side_effect=AssertionError("Python tool result")))
    monkeypatch.setattr(run.providers, "deployment", Mock(side_effect=AssertionError("Python chose deployment")))
    batches = []
    accept = run.Spike.accept

    def record(self, batch):
        batches.append(batch)
        return accept(self, batch)

    monkeypatch.setattr(run.Spike, "accept", record)
    server.script = [
        [fakes.call("mlld", 1, source="const @four = 2 + 2\nshow @four", description="Compute two plus two"),
         fakes.call("mlld", 2, source='show @exists(@input.env.FIRMHAND_NEXT_ACCESS)', description="Check isolation")],
        [fakes.say("Four.")],
    ]
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "Four."
    assert [(b["turn"], len(b["calls"]), b["more"]) for b in batches] == [(1, 2, True), (2, 0, False)]
    assert server.paths == ["/v1/responses"] * 2
    store.access_token.assert_called_once()
    first, second = server.requests
    assert first["stream"] is True and first["store"] is False
    assert "max_output_tokens" not in first
    assert first["include"] == ["reasoning.encrypted_content"]
    assert first["tools"] == run.agent.tool_specs(run.agent.getpass.getuser())
    for headers in server.headers:
        names = {k.lower() for k in headers}
        assert {"session_id", "authorization"} <= names
        session_id = next(v for k, v in headers.items() if k.lower() == "session_id")
        assert session_id == str(uuid.UUID(first["prompt_cache_key"]))
    assert second["prompt_cache_key"] == first["prompt_cache_key"]
    assert second["input"][1] == {"type": "reasoning", "summary": [], "encrypted_content": "enc0"}
    outputs = [item for item in second["input"] if item["type"] == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_mlld_1", "call_mlld_2"]
    assert outputs[0]["output"].startswith("4\n[exit 0")
    assert outputs[1]["output"].startswith("false\n[exit 0")
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 2
    assert not (tmp_path / "original" / "sessions").exists()


@pytest.fixture
def updates(monkeypatch):
    sent = []
    request = run.mlldlive.LiveMlld.request

    def record(self, method, **params):
        if method == "state:update" and params["path"] == "ack":
            sent.append(params["value"])
        return request(self, method, **params)

    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", record)
    return sent


def test_mlld_carries_history_across_turns(launch, updates, tmp_path, monkeypatch):
    server, _ = launch
    monkeypatch.setattr(run.Spike, "tool_mlld", Mock(side_effect=["first result", "second result"]))
    server.script = [
        [fakes.say("Checking."), fakes.call("mlld", 1, source="show 1")],
        [fakes.call("mlld", 2, source="show 2")],
        [fakes.say("Done.")],
    ]
    assert run.main() == 0
    assert len(updates) == 2
    for turn, update in enumerate(updates, 1):
        previous = server.requests[turn - 1]["input"]
        current = server.requests[turn]["input"]
        assert current[:len(previous)] == previous
        result, status = current[-2:]
        assert result["call_id"] == f"call_mlld_{turn}"
        assert fakes.developer_texts([status])[0].startswith(f"[harness] turn {turn} ")
        assert update == {"turn": turn, "append": [status]}
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    saved = fakes.transcript(directory)
    assert [item.get("id") for item in saved if item["type"] == "reasoning"] == ["rs0", "rs1", "rs2"]
    before_final = [{k: v for k, v in item.items() if k != "id"} for item in saved[:-3]]
    assert server.requests[-1]["input"] == before_final


def test_mid_turn_edit_replaces_history_once(launch, updates, tmp_path, monkeypatch):
    server, _ = launch
    image = tmp_path / "workspace" / "example.gif"
    image.write_bytes(b"GIF89a")

    def tool(self, args, number):
        if self.host.meta["turn"] == 2:
            edited = {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": str(image)}]}
            (self.host.h / "transcript.json").write_text(json.dumps({"items": [edited]}))
        return "finished"

    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    server.script = [
        [fakes.call("mlld", 1, source="show 1")],
        [fakes.call("mlld", 2, source="show 2")],
        [fakes.call("mlld", 3, source="show 3")],
        [fakes.say("Done.")],
    ]
    assert run.main() == 0
    assert [set(update) for update in updates] == [{"turn", "append"}, {"turn", "replace"}, {"turn", "append"}]
    history = server.requests[-1]["input"]
    assert history[0]["content"][0]["image_url"].startswith("data:image/gif;base64,")
    assert server.requests[0]["input"][0] not in history
    assert not any(item.get("call_id") == "call_mlld_1" for item in history)
    assert [item["call_id"] for item in history if item["type"] == "function_call_output"] == [
        "call_mlld_2", "call_mlld_3",
    ]
    assert sum("loaded your edited transcript" in text for text in fakes.developer_texts(history)) == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.transcript(directory)[0]["content"][0]["image_url"].startswith(run.imagefiles.PREFIX)
    assert fakes.meta(directory)["input_tokens"] == 4006


@pytest.mark.parametrize("fault", ["duplicate", "question"])
def test_bad_workspace_exchange_stops_without_repeating_tools(launch, monkeypatch, tmp_path, fault):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)]]
    execute = Mock(return_value="Done.")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    script = run.HERE / "agent.mld"
    source = script.read_text()
    if fault == "duplicate":
        dispatch = next(line for line in source.splitlines() if "@bridge.set({ dispatch:" in line)
        source = source.replace("    let @next = @receipt()", "    let @next = @receipt()\n" + dispatch)
    else:
        source = source.replace('match ask "Workspace receipt"', 'match ask "Unrelated question"')
    script.write_text(source)
    previous = signal.getsignal(signal.SIGINT)
    assert run.main() == 1
    assert signal.getsignal(signal.SIGINT) == previous
    assert execute.call_count == (1 if fault == "duplicate" else 0)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert "Unexpected" in fakes.meta(directory)["finish_summary"]
    assert len(server.requests) == 1


def test_rejected_tools_return_errors_in_call_order(launch, tmp_path, monkeypatch):
    server, _ = launch
    execute = Mock(return_value="ran")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    monkeypatch.setattr(run.agent, "invalid_arguments", Mock(side_effect=AssertionError("Python validated arguments")))
    good = {"source": "show 42", "description": "Show the answer", "timeout_s": " 10 "}
    calls = [
        {**fakes.call("mlld", 1), "arguments": '{"source":"show 1",}'},
        fakes.call("other", 2, source="show 2"),
        fakes.call("mlld", 3, **good),
        {**fakes.call("mlld", 4), "arguments": '{"source":'},
        fakes.call("mlld", 5, source="show 5", timeout_s=86401),
        fakes.call("mlld", 6, source="show 6", timeout_s=0),
    ]
    server.script = [calls, [fakes.say("Done")]]
    assert run.main() == 0
    execute.assert_called_once_with(good, 3)
    outputs = [item for item in server.requests[1]["input"] if item["type"] == "function_call_output"]
    assert [item["call_id"] for item in outputs] == [call["call_id"] for call in calls]
    assert [item["output"] for item in outputs] == [
        "mlld: arguments are not valid JSON", "unknown tool other", "ran", "mlld: arguments are not valid JSON",
        "mlld: timeout_s must be between 1 and 86400 seconds, got 86401; the script was not run",
        "mlld: timeout_s must be between 1 and 86400 seconds, got 0; the script was not run",
    ]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["tool_calls"] == len(calls)


def test_native_tool_arguments_match_python(launch, monkeypatch):
    server, _ = launch
    arguments = [
        None, [], "text", False, {}, {"source": 1}, {"description": "x" * 600}, {"source": ""},
        *({"source": "show 1", "timeout_s": t} for t in [None, "", "10s", "2.5", {}, [], 1.5, True, "007", 86400]),
    ]
    calls = [{**fakes.call("mlld", i), "arguments": json.dumps(args)} for i, args in enumerate(arguments)]
    server.script = [calls, [fakes.say("Done")]]
    execute = Mock(return_value="ran")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    assert run.main() == 0
    expected = [run.agent.invalid_arguments("mlld", args) for args in arguments]
    outputs = [item["output"] for item in server.requests[1]["input"] if item["type"] == "function_call_output"]
    assert outputs == [error or "ran" for error in expected]
    assert [call.args[0] for call in execute.call_args_list] == [
        args for args, error in zip(arguments, expected) if not error
    ]


def test_no_login_no_fallback(launch, monkeypatch):
    server, store = launch
    monkeypatch.setenv("OPENAI_API_KEY", secrets.token_urlsafe())
    store.has_login.return_value = False
    with pytest.raises(run.Stop, match="firmhand login"):
        run.main()
    store.access_token.assert_not_called()
    store.api_keys.assert_not_called()
    assert not server.requests


def test_refused_reply_never_runs_its_tools(launch, tmp_path):
    server, _ = launch
    refusal = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}
    server.script = [[fakes.call("mlld", 1, source='file "forbidden" = "ran"', description="Write marker"), refusal]]
    assert run.main() == 1
    assert len(server.requests) == 1
    assert not (tmp_path / "workspace" / "forbidden").exists()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert [item.get("role") for item in fakes.transcript(directory)] == ["user"]
    assert fakes.meta(directory)["input_tokens"] == 1000


def test_subscription_sse_without_content_type(launch, monkeypatch, updates):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        frames = list(events)
        if len(server.requests) == 1:
            frames[-1]["type"] = "response.incomplete"
            frames[-1]["response"]["status"] = "incomplete"
        original(handler, frames, content_type=None)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("cut off")], [fakes.say("continued")]]
    assert run.main() == 0
    assert len(server.requests) == 2
    history = server.requests[1]["input"]
    assert history[2]["content"][0]["text"] == "cut off"
    assert "the model response was cut off" in fakes.developer_texts(history)[0]
    assert updates == [{"turn": 1, "append": history[3:]}]


@pytest.mark.parametrize("ending", ["truncated", "failed", "after_terminal"])
def test_only_dispatch_completed_items(launch, tmp_path, monkeypatch, ending):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        frames = list(events)
        if ending == "truncated":
            frames.pop()
        if ending == "failed":
            frames[-1]["type"] = "response.failed"
        if ending == "after_terminal":
            frames.append(frames.pop(-2))
        original(handler, frames)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source='file "forbidden" = "ran"', description="Write marker")]]
    assert run.main() == 1
    assert len(server.requests) == 1
    assert not (tmp_path / "workspace" / "forbidden").exists()


def test_documentation_discovery(launch):
    server, _ = launch
    source = 'run cmd { "$FIRMHAND_MLLD_BIN" howto intro }'
    call = fakes.call("mlld", 1, source=source, description="Read the mlld introduction")
    server.script = [[call], [fakes.say("Done")]]
    assert run.main() == 0
    result, = (item for item in server.requests[1]["input"] if item["type"] == "function_call_output")
    assert "mlld howto" in result["output"]
    assert "[exit 0," in result["output"]


@pytest.fixture
def provider_call(launch):
    binary = os.environ["FIRMHAND_MLLD_BIN"]
    live = run.mlldlive.LiveMlld([binary, "serve", "live", "--stdio"], str(run.HERE), dict(os.environ), os.devnull)

    def call(function, *, module="./openai.mld", **args):
        frame = live.request("call", module=module, function=function, args=args, noEffects=True).wait(5)
        assert "error" not in frame, frame.get("error")
        return frame["result"]["value"]

    try:
        yield call
    finally:
        live.close()


@pytest.mark.parametrize("options", [
    {},
    {"model": "gw-gpt-test", "accounts": {"": "ignored", "gw-": "team-a", "gw-gpt-": "team-b"}},
    {"model": "gw--test", "accounts": {"gw-": "", "gw--": "team"}},
    {"model": "gw-", "accounts": {"gw-": "team"}},
    {"reasoning_effort": "", "reasoning_summary": "auto", "service_tier": "priority",
     "parallel_tool_calls": False, "prompt_cache_key": False, "max_output_tokens": 1024, "stream": False},
])
def test_native_request_matches_responses_body(launch, tmp_path, provider_call, options):
    _, store = launch
    worker = run.Spike(tmp_path / "session", store)
    worker.host.cfg.update(options)
    worker.host.user = "someone"
    worker.host.prompt = "Use the tool.\nKeep `source` intact."
    worker.host.items = [
        worker.host.provider.user([{"type": "input_text", "text": "Hello!"}]),
        {"type": "reasoning", "id": "missing", "summary": []},
        {"type": "reasoning", "id": "rs", "encrypted_content": "enc", "summary": []},
        {"type": "message", "id": "m", "role": "assistant", "content": [{"id": "nested", "text": "ok"}]},
        fakes.call("mlld", 1, source='show "hi"', description="Say hello"),
        worker.host.provider.tool_result("call_mlld_1", "hi"),
        {"type": "other", "id": "keep", "extra": None},
    ]
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(worker.host.cfg)
    reference.user, reference.prompt = worker.host.user, worker.host.prompt
    reference.items, reference.meta = worker.host.items, worker.host.meta.copy()
    expected = reference.provider.body(reference, plan=True)
    cfg = provider_call("settings", module="./settings.mld", **worker.settings_inputs())
    assert provider_call("body", cfg=cfg, items=worker.transcript()) == expected


def test_native_settings_separate_options_from_host_controls(launch, tmp_path, provider_call):
    _, store = launch
    worker = run.Spike(tmp_path / "session", store)
    worker.host.prompt = "Use the tool."
    worker.host.user = "someone"
    worker.next_prompt = Mock()
    worker.host.cfg.update(max_turns=999, limit=999, api_base="not-a-destination", mlld_box="off",
                      request_extra={"store": True}, shell_environment_policy={"inherit": "all"})
    del worker.host.cfg["parallel_tool_calls"], worker.host.cfg["prompt_cache_key"]
    inputs = worker.settings_inputs()
    assert set(inputs["options"]) == {"model", "accounts", "reasoning_effort", "reasoning_summary",
                                      "service_tier", "pricing_per_token", "request_max_retries",
                                      "stream_max_retries", "retry_budget_s", "max_turns", "max_cost_usd"}
    inputs["options"].update(limit=999, max_turns=999, chat=False, session="replaced", prompt="replaced")
    cfg = provider_call("settings", module="./settings.mld", **inputs)
    assert cfg["limit"] == 20 and cfg["chat"] is True
    assert cfg["session"] == worker.host.meta["session_id"] and cfg["prompt"] == worker.host.prompt
    assert cfg["parallel_tool_calls"] is True and cfg["prompt_cache_key"] is True
    inputs["options"].update(parallel_tool_calls=None, prompt_cache_key=None)
    cfg = provider_call("settings", module="./settings.mld", **inputs)
    assert cfg["parallel_tool_calls"] is False and cfg["prompt_cache_key"] is False


@pytest.mark.parametrize("model, override", [
    ("gw-gpt-6-astra", {}),
    ("gw-gpt-6-astra", {"input": 0.003, "long_above": "1200"}),
    ("custom", None),
    ("custom", {"input": 0.001, "long_above": 0}),
])
def test_native_settings_match_reference_pricing(launch, tmp_path, provider_call, monkeypatch, model, override):
    _, store = launch
    worker = run.Spike(tmp_path / "session", store)
    worker.host.cfg.update(model=model, pricing_per_token=override)
    monkeypatch.setattr(run.agent, "cached_pricing", lambda name: {"input": 0.002, "long_above": 4000})
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(worker.host.cfg)
    expected = reference._rates(0)
    cfg = provider_call("settings", module="./settings.mld", **worker.settings_inputs())
    assert cfg["rates"] == expected
    assert cfg["long_above"] == int(expected.get("long_above") or run.agent.LONG_CONTEXT_ABOVE)


@pytest.mark.parametrize("output", [
    None,
    [
        {"type": "reasoning", "summary": [{"text": "not replayable"}]},
        {"type": "reasoning", "encrypted_content": ""},
        {"type": "reasoning", "encrypted_content": "0"},
        {"type": "reasoning", "summary": [], "id": "rs", "encrypted_content": "enc", "content": [], "extra": 1},
        {"type": "message", "role": "user", "content": "steered", "extra": True},
        {"type": "message", "content": [{"type": "text", "text": "first"}, {"type": "image", "text": "ignore"},
                                        None, {"type": "output_text", "text": " second"}]},
        {**fakes.call("mlld", 1, source='show "hello"', description="Say hello"), "status": "completed"},
        {"type": "other", "extra": None},
        {"type": "function_call", "name": "other", "call_id": "call_2", "arguments": ""},
        {"type": "function_call", "name": "mlld", "call_id": "call_3"},
        {"type": "message", "content": " third"},
        fakes.say(" fourth"),
    ],
    [{"type": "message"}, {"type": "message", "content": None}, {"type": "function_call", "arguments": "false"}],
])
def test_native_digest_matches_responses(provider_call, output):
    reply = {"status": "incomplete", "usage": {"input_tokens": 10}, "output": output}
    items, calls, answer = run.providers.Responses().digest(reply)
    assert provider_call("digest", reply=reply) == {
        "reply": {**reply, "output": items}, "calls": calls, "answer": answer,
    }


@pytest.mark.parametrize("top_level", [True, False])
def test_native_refusal_discards_pending_calls(provider_call, top_level):
    reply = {"output": [fakes.say("do not keep"), fakes.call("mlld", 1, source="show 1")]}
    if top_level:
        reply["refusal"] = {"category": "example"}
    else:
        reply["output"].append({"type": "message", "content": [{"type": "refusal"}]})
    result = provider_call("digest", reply=reply)
    assert result["reply"]["refusal"] == reply.get("refusal", {"type": "refusal"})
    assert result["calls"] == []
    assert result["answer"] == ""


@pytest.mark.parametrize("rates", [
    {"input": 0.001, "cached_input": 0.0001, "output": 0.003, "long_above": 1000,
     "long": {"input": 0.002, "cached_input": 0.0003, "cache_write": 0.005, "output": 0.006}},
    {},
])
def test_native_usage_matches_python(launch, tmp_path, monkeypatch, rates):
    server, _ = launch
    reference = run.agent.Agent(tmp_path / "reference")
    original = fakes.send_sse
    load = run.Spike.load_config

    def configure(self):
        load(self)
        self.host.cfg.update(pricing_per_token=rates, model="test-custom")
        reference.cfg.update(self.host.cfg)

    def send(handler, events):
        frames = list(events)
        reply = frames[-1]["response"]
        reference.meta["turn"] += 1
        if reference.meta["turn"] == 3:
            del reply["usage"]
        else:
            reply["usage"]["input_tokens_details"]["cache_write_tokens"] = 5
            reply["usage"]["cost_usd"] = 0.1234567
        reference.account(reply)
        original(handler, frames)

    monkeypatch.setattr(run.Spike, "load_config", configure)
    assert not hasattr(run.agent.SessionHost, "account")
    assert not hasattr(run.agent.SessionHost, "_rates")
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("other", 1)], [fakes.call("other", 2)], [fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    meta = fakes.meta(directory)
    for key in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens", "cache_write_tokens",
                "model_calls", "last_context_tokens", "cost_known", "cost_usd"):
        assert meta[key] == reference.meta[key], key

    def calls(folder):
        journal = (folder / "log" / "journal.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in journal]
        return [{k: v for k, v in r.items() if k not in ("ts", "latency_s")} for r in rows
                if r["kind"] == "model_call"]

    assert calls(directory) == calls(reference.h)
    notes = fakes.developer_texts(fakes.transcript(directory))
    assert "total in 2,001 (cached 1,800) out 100" in notes[1]
    assert (" | $" in notes[-1]) == bool(rates)


def test_native_balance_and_journal_match_python(tmp_path, provider_call):
    reference = run.agent.Agent(tmp_path / "reference")
    reference.cfg.update(model="unpriced")
    cfg = {"model": reference.cfg["model"], "rates": {}, "long_above": run.agent.LONG_CONTEXT_ABOVE}
    balance = {key: reference.meta[key] for key in ("cost_usd", "cost_known", "model_latency_s")}
    previous = {}
    # Both exact ties (round to even) and values that only look like ties after decimal scaling.
    cases = [(0.0078125, 0.15), (0.0234375, 0.25), (0.0000005, 0.75), (None, 0.05),
             (0.1234565, 1.05), (0, 0), (-0.0000015, 0.35)]
    for number, (cost, latency) in enumerate(cases, 1):
        reference._req = number
        reply = {"status": "completed", "model": "served", "_latency_s": latency,
                 "usage": {"input_tokens": number, "cost_usd": cost}, "output": ["not journal data"]}
        if number == 1:
            reply.update(status="incomplete", incomplete_details={"reason": "length"})
        reference.account(reply)
        tokens = provider_call("tokenUsage", usage=reply["usage"])
        result = provider_call("account", module="./usage.mld", previous=previous, tokens=tokens,
                               cfg=cfg, reply=reply, balance=balance, request=number)
        expected = json.loads((reference.log_dir / "journal.jsonl").read_text().splitlines()[-1])
        assert result["journal"] == {k: v for k, v in expected.items() if k not in ("ts", "turn")}
        assert result["balance"] == {key: reference.meta[key] for key in balance}
        assert result["usage"]["cost"] == cost
        assert set(result["usage"]) == {"tokens", "totals", "cost"}
        previous, balance = result["usage"]["totals"], result["balance"]
    assert balance["cost_known"] is False


def test_native_stream_matches_python(provider_call):
    def frame(kind, **fields):
        return f"event: {kind}\r\ndata: {json.dumps(fields)}\r\n\r\n"

    item = "response.output_item.done"
    reply = {"status": "completed", "usage": {"input_tokens": 1}, "output": [fakes.say("fallback")]}
    terminal = frame("response.completed", response=reply)
    stream = (
        ": heartbeat\r\n\r\ndata: not json\r\n\r\n"
        + frame(item, item=None)
        + frame(item, item=fakes.say("last"), output_index="10")
        + frame(item, item=fakes.say("middle"))
        + frame(item, item=fakes.say("first"), output_index=0)
        + frame("response.output_item.added", item=fakes.call("mlld", 1, source="show 1"))
        + terminal + frame(item, item=fakes.call("mlld", 2, source="show 2"))
    )
    for body in [stream, terminal, terminal.replace(', "output":', ',\r\ndata: "output":').strip()]:
        expected = run.providers.read_stream(body.encode().splitlines(keepends=True))
        assert provider_call("assemble", body=body) == expected


def test_early_done_marker_never_dispatches_later_calls(launch, monkeypatch):
    server, _ = launch
    execute = Mock(side_effect=AssertionError("tool after end of stream"))
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)

    def send(handler, events):
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(b"data: [DONE]\n\n")
        for event in events:
            handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    assert run.main() == 1
    execute.assert_not_called()
    assert len(server.requests) == 1


def test_empty_retries_preserve_history_and_reset_after_tool(launch, tmp_path, monkeypatch):
    server, _ = launch
    tool = Mock(return_value="finished")
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    server.script = [[], [fakes.say("  ")], [fakes.call("mlld", 1, source="show 1")], [], [], [fakes.say("Done.")]]
    assert run.main() == 0
    tool.assert_called_once()
    assert len(server.requests) == 6
    for offset in (0, 3):
        first, second, third = server.requests[offset:offset + 3]
        assert first == second == third
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["model_calls"] == 6 and meta["output_tokens"] == 300
    items = fakes.transcript(directory)
    assert [i["id"] for i in items if i["type"] == "reasoning"] == ["rs2", "rs5"]
    assert len(fakes.developer_texts(items)) == 2
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    assert [row["text"] for row in rows if row["kind"] == "assistant"] == ["Done."]


def test_three_empty_replies_stop_and_keep_new_user_message(launch, tmp_path):
    server, _ = launch
    extra = {"role": "user", "type": "message", "content": [{"type": "input_text", "text": "Another note."}]}
    server.script = [[extra], [], [], [fakes.say("Not reached.")]]
    assert run.main() == 1
    assert len(server.requests) == 3
    assert server.requests[1]["input"] == server.requests[0]["input"] + [extra]
    assert server.requests[2] == server.requests[1]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.transcript(directory) == server.requests[1]["input"]
    assert "3 consecutive responses" in fakes.meta(directory)["finish_summary"]


def test_http_latency_measured_locally(launch, tmp_path, monkeypatch):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        frames = list(events)
        frames[-1]["response"]["_latency_s"] = 9999
        time.sleep(0.15)
        original(handler, frames)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("Ready.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    latency = fakes.meta(directory)["model_latency_s"]
    assert 0.1 <= latency < 9999
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    assert [row["latency_s"] for row in rows if row["kind"] == "model_call"] == [latency]


@pytest.mark.parametrize("kind, expected", [
    ("http", "subscription usage limit"),
    ("failed", "context window"),
    ("error", "rate limit"),
    ("unknown", "HTTP 503"),
    ("spoofed", "No final reply"),
])
def test_provider_errors_are_sanitized(launch, tmp_path, monkeypatch, capsys, kind, expected):
    server, _ = launch
    original = fakes.send_sse
    marker = "untrusted provider detail"

    def send(handler, events):
        if kind == "http":
            error = {"type": run.agent.USAGE_LIMIT_CODE, "message": marker}
            return fakes.send_json(handler, 429, {"error": error})
        if kind == "unknown":
            return fakes.send_json(handler, 503, {"error": {"code": marker}}, {"Retry-After": "0"})
        if kind == "spoofed":
            return fakes.send_json(handler, 200, {"status": "http_error", "http": marker, "code": marker})
        frames = list(events)
        if kind == "failed":
            error = {"code": "context_length_exceeded", "message": marker}
            frames[-1] = {"type": "response.failed", "response": {"error": error}}
        else:
            frames[-1] = {"type": "error", "code": "rate_limit_exceeded", "message": marker, "retry_after_ms": 0}
        original(handler, frames)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    execute = Mock(side_effect=AssertionError("ran a tool from a failed response"))
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    assert run.main() == 1
    execute.assert_not_called()
    assert len(server.requests) == {"unknown": 5, "error": 6}.get(kind, 1)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert expected in fakes.meta(directory)["finish_summary"]
    out, err = capsys.readouterr()
    assert marker not in out + err
    assert all(marker.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())


def reject_request(server, monkeypatch, at, status, error):
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) != at:
            return original(handler, events)
        if status == "response.failed":
            return original(handler, [{"type": status, "response": {"error": error}}])
        if status == "error":
            return original(handler, [{"type": status, **error}])
        return fakes.send_json(handler, status, {"error": error})

    monkeypatch.setattr(fakes, "send_sse", send)


@pytest.mark.parametrize("status", [400, 422, "response.failed", "error"])
def test_rejected_edit_restores_completed_tool_batch(launch, tmp_path, monkeypatch, status):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]
    marker = "never echo diagnostics"
    detail = ("messages[3].content: unknown variant" if status == 422 else
              "No tool call found for function call output with call_id orphan.")
    reject_request(server, monkeypatch, 2, status, {"code": "validation_error", "message": detail + " " + marker})
    calls = []

    def edit(self, args, number):
        calls.append(number)
        orphan = {"type": "function_call_output", "call_id": "orphan", "output": "bad edit"}
        (self.host.h / "transcript.json").write_text(json.dumps([orphan]))
        return "tool ran once"

    monkeypatch.setattr(run.Spike, "tool_mlld", edit)
    assert run.main() == 0
    first, bad, fixed = [request["input"] for request in server.requests]
    assert bad[0]["call_id"] == "orphan"
    assert fixed[0] == first[0] and "orphan" not in json.dumps(fixed)
    assert calls == [1] and json.dumps(fixed).count("tool ran once") == 1
    assert "last accepted transcript was restored" in json.dumps(fixed)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["model_calls"] == 2 and fakes.meta(directory)["input_tokens"] == 2002
    assert not fakes.meta(directory)["transcript_edit_pending"]
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert "orphan" not in json.dumps(fakes.transcript(directory))
    assert all(marker.encode() not in p.read_bytes() for p in directory.rglob("*") if p.is_file())


@pytest.mark.parametrize("status", [400, 422, "response.failed", "error"])
def test_rejected_image_retry_preserves_text_and_tape(launch, tmp_path, monkeypatch, status):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]
    reject_request(server, monkeypatch, 2, status, {"code": "unknown_error",
                                                   "message": "input_image image_url normalization error"})

    def edit(self, args, number):
        items = fakes.transcript(self.host.h)
        items[0]["content"].append(run.agent.image_part(b"GIF89areject"))
        (self.host.h / "transcript.json").write_text(json.dumps(items))
        return "done"

    monkeypatch.setattr(run.Spike, "tool_mlld", edit)
    assert run.main() == 0
    first, bad, fixed = [request["input"] for request in server.requests]
    assert "input_image" in json.dumps(bad) and "image_url" not in json.dumps(fixed)
    assert fixed[0]["content"][0] == first[0]["content"][0]
    if status == 400:
        assert "last accepted transcript was restored" in json.dumps(fixed)
    else:
        assert fixed[0]["content"][1]["text"] == run.providers.IMAGE_REMOVED
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert "input_image" not in json.dumps(fakes.transcript(directory))


@pytest.mark.parametrize("transfer", [False, True])
def test_pending_rollback_survives_restart_but_not_transfer(launch, tmp_path, monkeypatch, transfer):
    server, store = launch
    shorten_budget(1)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]

    def edit(self, args, number):
        self.tool_security = {"secret": True}
        (self.host.h / "transcript.json").write_text('[{"role":"user","content":"replacement"}]')
        return "secret marker"

    monkeypatch.setattr(run.Spike, "tool_mlld", edit)
    assert run.main() == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert len(server.requests) == 1
    assert "secret marker" not in json.dumps(history_events(directory))
    (directory / "transcript.json").unlink()
    (directory / ".state" / "transcript.last_good.json").unlink(missing_ok=True)
    shutil.copy(Path(run.__file__).parent / "settings.mld", run.HERE)
    reject_request(server, monkeypatch, 2, 400, {"message": "bad history"})
    if transfer:
        store.load.return_value = {"active": "other"}
    args = ["--resume", directory.name, "-p", "Keep this follow-up."]
    if transfer:
        assert run.main([*args, "--allow-account-change"]) == 1
        assert len(server.requests) == 2
        assert "Compute a number" not in json.dumps(server.requests[-1])
    else:
        assert run.main(args) == 0
        assert len(server.requests) == 3
        recovered = json.dumps(server.requests[-1]["input"])
        assert "Compute a number" in recovered and "replacement" not in recovered
        assert recovered.count("Keep this follow-up.") == 1
        assert "secret marker" not in recovered and "[withheld: secret]" in recovered
        assert replay_screen(directory)["items"] == fakes.transcript(directory)


def test_clipboard_rejection_does_not_poison_live_followups(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[], [fakes.say("No image.")], [fakes.say("Next reply.")]]
    reject_request(server, monkeypatch, 1, 400, {"code": "invalid_image_url"})
    with terminal_client(setup="from firmhand import inputs; inputs.clipboard_image = lambda: b'GIF89aclip'") as client:
        send, expect = client
        send(b"Review \x16\r")
        expect(b"Retrying without images")
        expect(b"No image.")
        send(b"Continue\r")
        expect(b"Next reply.")
    first, retry, next_turn = server.requests
    assert "image_url" in json.dumps(first["input"])
    for request in (retry, next_turn):
        assert "image_url" not in json.dumps(request["input"])
        assert run.providers.IMAGE_REMOVED in json.dumps(request["input"])
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert fakes.meta(directory)["model_calls"] == 2


@pytest.mark.parametrize("status, message, attempts", [
    (422, "tools[0]: missing field name", 1), (422, "messages[1].content: too long", 1),
    (400, "Unsupported reasoning_effort", 1), (422, "input.2: invalid type", 2),
    (400, "invalid transcript", 2), ("error", "Unsupported service tier", 1),
])
def test_edit_repair_is_bounded_and_specific(launch, tmp_path, monkeypatch, status, message, attempts):
    server, _ = launch
    server.script = [[fakes.say("Original.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    (directory / "transcript.json").write_text("[]")
    original = fakes.send_sse

    def reject(handler, events):
        error = {"code": "validation_error", "message": message}
        if status == "error":
            return original(handler, [{"type": "error", **error}])
        return fakes.send_json(handler, status, {"error": error})

    monkeypatch.setattr(fakes, "send_sse", reject)
    assert run.main(["--resume", directory.name, "-p", "Follow up."]) == 1
    assert len(server.requests) == 1 + attempts
    assert ("Original." in json.dumps(server.requests[-1])) == (attempts == 2)
    assert fakes.meta(directory)["model_calls"] == 1


def test_edit_repair_between_prompts_survives_refresh(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Keep this reply.")], [], [], [fakes.say("Fixed.")], [fakes.say("Finished.")]]
    read = run.read_prompt
    original = fakes.send_sse

    def edit(answer=None):
        if answer == "Keep this reply.":
            directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
            (directory / "transcript.json").write_text('[{"role":"user","content":"invalid edit"}]')
        return read(answer)

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 400, {"error": "history rejected"})
        if len(server.requests) == 3:
            return fakes.send_json(handler, 401, {"error": "expired"})
        return original(handler, events)

    monkeypatch.setattr(run, "read_prompt", edit)
    monkeypatch.setattr(fakes, "send_sse", send)
    assert chat(monkeypatch, "Start.\nKeep this question.\nMore.\n") == 0
    assert len(server.requests) == 5 and store.access_token.call_count == 2
    assert server.requests[2] == server.requests[3]
    for request in server.requests[2:]:
        context = json.dumps(request["input"])
        assert "invalid edit" not in context
        assert context.count("Keep this reply.") == context.count("Keep this question.") == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert fakes.meta(directory)["model_calls"] == 3


def test_image_rejection_stops_without_images(launch, monkeypatch):
    server, _ = launch
    reject_request(server, monkeypatch, 1, "error", {"code": "invalid_image"})
    assert run.main() == 1
    assert len(server.requests) == 1


def test_native_retry_policy(provider_call):
    def retry(function, **args):
        return provider_call(function, module="./retry.mld", **args)

    clock = {"seconds": 784111767, "nanos": 500000}
    assert retry("retryAfter", raw="Sun, 06 Nov 1994 08:49:37 GMT", clock=clock) == pytest.approx(9.9995)
    assert retry("retryAfter", raw="Sun, 06 Nov 1994 08:49:07 GMT", clock=clock) == 0
    assert retry("retryAfter", raw=" 0.125 ", clock=clock) == 0.125
    assert retry("retryAfter", raw="not a date", clock=clock) is None
    cfg = {"request_max_retries": 4, "stream_max_retries": 5}
    failure = {"layer": "request", "status": "failed", "http": 503}
    state = {}
    for n in range(4):
        plan = retry("retryPlan", cfg=cfg, failure=failure, previous=state, clock=clock)
        assert plan["event"]["wait_s"] == pytest.approx(0.2 * 2 ** n)
        state = plan["state"]
    assert retry("retryPlan", cfg=cfg, failure=failure, previous=state, clock=clock) is None
    cfg["retry_budget_s"] = 0.1
    assert retry("retryPlan", cfg=cfg, failure=failure, previous={}, clock=clock) is None
    for message in ["HTTP request to x failed: Connection Failed: invalid certificate", "policy denied"]:
        assert retry("transportFailure", error={"message": message}) == {"status": "failed"}


@pytest.mark.parametrize("failure", ["network", "503", "429", "stream"])
def test_transient_retry_after_tool(launch, tmp_path, monkeypatch, failure):
    server, _ = launch
    original = fakes.send_sse
    execute = Mock(return_value="one result")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    received = []

    def send(handler, events):
        received.append(time.monotonic())
        if len(server.requests) == 2:
            if failure == "network":
                handler.close_connection = True
                return
            if failure == "stream":
                return original(handler, [{"type": "error", "code": "rate_limit_error", "retry_after_ms": 350}])
            return fakes.send_json(handler, int(failure), {}, {"Retry-After": "0.35"})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Recovered.")]]
    assert run.main() == 0
    execute.assert_called_once()
    assert len(server.requests) == 3 and server.requests[1] == server.requests[2]
    assert received[2] - received[1] >= (0.17 if failure == "network" else 0.34)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["model_calls"] == meta["turn"] == 2 and meta["input_tokens"] == 2002
    assert meta["tool_calls"] == 1
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
    assert "Recovered." in json.dumps(fakes.transcript(directory))


@pytest.mark.parametrize("case, expected", [("refresh", 3), ("budget", 1), ("cap", 2), ("quota", 1)])
def test_transient_retry_limits(launch, tmp_path, monkeypatch, case, expected):
    server, store = launch
    if case == "cap":
        shorten_budget(2)
    config = tmp_path / ".firmhand-next" / "config.json"
    config.parent.mkdir()
    settings = {"request_max_retries": 1} if case == "refresh" else {"retry_budget_s": 0.25}
    config.write_text(json.dumps(settings))

    def send(handler, events):
        if case == "refresh" and len(server.requests) == 2:
            return fakes.send_json(handler, 401, {})
        error = {"code": "insufficient_quota"} if case == "quota" else {}
        delay = "2" if case == "budget" else "0"
        return fakes.send_json(handler, 503, {"error": error}, {"Retry-After": delay})

    monkeypatch.setattr(fakes, "send_sse", send)
    assert run.main() == 1
    assert len(server.requests) == expected and all(r == server.requests[0] for r in server.requests)
    assert store.access_token.call_count == (2 if case == "refresh" else 1)
    directory, = (config.parent / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert "HTTP 503" in meta["finish_summary"] and meta["model_calls"] == meta["turn"] == 0


def test_refresh_retries_only_rejected_request(launch, tmp_path, monkeypatch):
    server, store = launch
    original = fakes.send_sse
    execute = Mock(return_value="tool result")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 401, {"error": {"code": "expired"}})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Finished.")]]
    assert run.main() == 0
    execute.assert_called_once()
    assert len(server.requests) == 3 and server.requests[1] == server.requests[2]
    assert store.access_token.call_count == 2
    store.access_token.assert_called_with(force_refresh=True)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    meta = fakes.meta(directory)
    assert meta["turn"] == meta["model_calls"] == 2
    assert meta["input_tokens"] == 2002 and meta["tool_calls"] == 1
    assert len(fakes.developer_texts(fakes.transcript(directory))) == 2


def shorten_budget(limit):
    # Only the fixture driver can lower the cap; there is no session configuration knob.
    module = run.HERE / "settings.mld"
    source = module.read_text()
    assert "const @requestLimit = 20" in source
    module.write_text(source.replace("const @requestLimit = 20", f"const @requestLimit = {limit}"))


@pytest.mark.parametrize("change", ["repeat", "switch", "blanks", "limit"])
def test_refresh_is_bounded(launch, tmp_path, monkeypatch, change):
    server, store = launch
    original = fakes.send_sse
    if change == "limit":
        shorten_budget(1)

    def send(handler, events):
        if change == "switch":
            store.load.return_value = {"active": "another"}
        if change == "blanks" and len(server.requests) != 3:
            return original(handler, events)
        fakes.send_json(handler, 401, {"error": "expired"})

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[], [], [], [], [fakes.say("Not reached")]]
    assert run.main() == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    message = fakes.meta(directory)["finish_summary"]
    if change == "blanks":
        assert len(server.requests) == 4 and "3 consecutive responses" in message
    elif change == "repeat":
        assert len(server.requests) == 2 and "firmhand login" in message
    else:
        assert len(server.requests) == 1
        store.access_token.assert_called_once_with()
        if change == "switch":
            assert "login changed" in message


def test_refresh_error_does_not_persist_auth_details(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    marker = "untrusted refresh error"
    store.access_token.side_effect = [store.access_token.side_effect(), run.auth.AuthError(marker)]
    monkeypatch.setattr(fakes, "send_sse", lambda handler, events: fakes.send_json(handler, 401, {}))
    assert run.main() == 1
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert "firmhand login" in fakes.meta(directory)["finish_summary"]
    out, err = capsys.readouterr()
    assert marker not in out + err
    assert all(marker.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())


def history_events(directory, conversation=False):
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], directory)) as history:
        query = {"conversation": "main"} if conversation else {}
        result = history.request("tape:read", name="history", host="firmhand", session=directory.name,
                                 base_path=str(directory), **query)
    return [row["event"] for row in result["events"]]


def replay_screen(directory):
    with run.conversation(os.environ["FIRMHAND_MLLD_BIN"], directory) as history:
        return history.replay((run.HERE / "history.mld").read_text(), None, recover=True, timeline=True)


def test_native_history_survives_context_edit_and_refresh(launch, tmp_path, monkeypatch):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 401, {"error": "expired"})
        original(handler, events)

    def tool(self, args, number):
        if self.host.meta["turn"] == 2:
            (self.host.h / "transcript.json").write_text('{"items": []}')
            return "remaining result"
        return "earlier result"

    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("First"), fakes.call("mlld", 1, source="show 1")], [],
                     [fakes.call("mlld", 2, source="show 2")], [fakes.say("Last")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert not (tmp_path / "workspace" / ".llm" / "tapes" / "history").exists()
    assert "earlier result" not in json.dumps(server.requests[-1]["input"])
    assert "earlier result" not in json.dumps(fakes.transcript(directory))
    events = history_events(directory, conversation=True)
    assert [e["type"] for e in events] == ["message", "assistant_turn", "tool_call", "tool_result",
                                          "assistant_turn", "tool_call", "tool_result", "assistant_turn"]
    assert events[0]["payload"]["text"].endswith("Compute a number.\n")
    assert events[1]["payload"]["tool_use_ids"] == ["call_mlld_1"]
    assert json.loads(events[1]["payload"]["message"])[0]["encrypted_content"] == "enc0"
    assert events[2]["payload"]["args"] == {"source": "show 1"}
    assert events[3]["payload"]["raw_value"]["data"] == "earlier result"
    checkpoints = [e["payload"]["data"] for e in history_events(directory) if e["type"] == "firmhand.context"]
    assert [c["turn"] for c in checkpoints] == [1, 2, 3]
    assert ["replace" in c for c in checkpoints] == [False, True, False]
    assert checkpoints[-1]["usage"]["totals"]["model_calls"] == 3
    data = replay_screen(directory)
    assert data["items"] == fakes.transcript(directory)
    rows = data["timeline"]
    assert rows[0]["kind"] == "user" and rows[0]["text"].endswith("Compute a number.\n")
    assert rows[1:] == [
        {"kind": "assistant", "text": "First"},
        {"kind": "script", "id": "call_mlld_1", "title": "Run mlld script", "source": "show 1"},
        {"kind": "outcome", "id": "call_mlld_1", "failed": False, "output": "earlier result"},
        {"kind": "script", "id": "call_mlld_2", "title": "Run mlld script", "source": "show 2"},
        {"kind": "outcome", "id": "call_mlld_2", "failed": False, "output": "remaining result"},
        {"kind": "transcript_edit", "turn": 2},
        {"kind": "assistant", "text": "Last"},
    ]


def test_native_tape_record_shapes(launch, tmp_path, monkeypatch):
    # Only the installed module can construct records, even with a same-named file in the session.
    (tmp_path / "recording.mld").write_text('bail "not trusted"')
    writes = []
    tool = run.mlldlive.HostSession.TOOL
    output = [{"type": "reasoning", "summary": []}, {"text": 'café\n"hello"', "extra": None}]
    batch = {"turn": 3, "usage": {"cost": None}, "calls": ["id"],
             "reply": {"status": "incomplete", "output": output}}
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        monkeypatch.setattr(history, "record", writes.append)
        history.user("hello")
        history.checkpoint(batch, [], None, "account", pending=True, model="fallback")
        history.call({"result": {"call_id": "id"}})
        history.result({"call_id": "id", "output": "rejected"}, True, {"untrusted": True})
        history.checkpoint(batch, [], [], "account")
        history.result({"call_id": "other", "output": ""}, False, {})
    user, (assistant, intent), call, failure, end, success = writes
    assert user == [{"kind": "user", "conversation": "main", "text": "hello"}]
    assert json.loads(assistant.pop("message")) == output
    assert assistant == {"kind": "assistant", "conversation": "main", "model": "fallback",
                         "toolUseIds": ["id"], "stopReason": "incomplete"}
    data = {"turn": 3, "usage": batch["usage"], "account_tag": "account", "notes": []}
    assert intent == {"kind": "event", "type": "firmhand.batch", "data": {**data, "ids": ["id"], "output_count": 2}}
    assert call == [{"kind": "tool_call", "tool": tool, "toolUseId": "id", "args": {}}]
    assert failure == [{"kind": "tool_result", "tool": tool, "toolUseId": "id", "labels": [".untrusted"],
                        "outcome": "failed", "error": "rejected"}]
    assert end == [{"kind": "event", "type": "firmhand.context", "data": {**data, "replace": []}}]
    assert success == [{"kind": "tool_result", "tool": tool, "toolUseId": "other", "labels": [], "value": ""}]


@pytest.mark.parametrize("with_tool", [True, False])
def test_invalid_checkpoint_rolls_back_assistant(launch, tmp_path, monkeypatch, with_tool):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1") if with_tool else fakes.say("Done.")]]
    execute = Mock(side_effect=AssertionError("ran before checkpoint"))
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    request = run.History.request

    def reject(self, method, **params):
        if method == "tape:record" and params["records"][0]["kind"] == "assistant":
            reply, checkpoint = params["records"]
            assert reply["kind"] == "assistant"
            assert checkpoint["type"] == ("firmhand.batch" if with_tool else "firmhand.context")
            checkpoint["kind"] = "invalid"
        return request(self, method, **params)

    monkeypatch.setattr(run.History, "request", reject)
    assert run.main() == 1
    execute.assert_not_called()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert not any(e["type"] == "assistant_turn" for e in history_events(directory))
    assert "tape:record" in fakes.meta(directory)["finish_summary"]


def test_history_failure_before_tool_stops_run(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    record = run.History.record
    execute = Mock(side_effect=AssertionError("ran a tool after a failed tape write"))
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)

    def fail(self, records):
        if records[0]["kind"] == "tool_call":
            raise run.HistoryError("Cannot write history")
        record(self, records)

    monkeypatch.setattr(run.History, "record", fail)
    assert run.main() == 1
    assert len(server.requests) == 1
    execute.assert_not_called()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["finish_summary"] == "Cannot write history"
    assert history_events(directory)[-1]["type"] == "session_end"


@pytest.mark.parametrize("edit", [False, True])
def test_history_withholds_protected_output_even_after_edit(launch, tmp_path, monkeypatch, edit):
    server, _ = launch
    request = run.History.request
    functions = []

    def check(self, method, **params):
        if method == "call":
            assert params["noEffects"] is True
            assert "private example output" not in json.dumps(params["args"])
            if Path(params["module"]).name == "recording.mld":
                functions.append(params["function"])
        return request(self, method, **params)

    monkeypatch.setattr(run.History, "request", check)

    def tool(self, args, number):
        self.tool_security = {"secret": True} if edit else {"labels": [".secret"]}
        if edit:
            (self.host.h / "transcript.json").write_text('{"items": []}')
        return "private example output"

    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert functions == ["userRecord", "checkpoint", "callRecord", "resultRecord", "checkpoint", "checkpoint"]
    events = history_events(directory)
    for items in (server.requests[1]["input"], fakes.transcript(directory)):
        assert "private example output" not in json.dumps(items)
        assert [i["output"] for i in items if i.get("type") == "function_call_output"] == ["[withheld: secret]"]
    assert "private example output" not in json.dumps(events)
    assert "private example output" not in json.dumps(replay_screen(directory))
    assert ".secret" in next(e["payload"]["asserted_labels"] for e in events if e["type"] == "tool_result")
    assert all(b"private example output" not in p.read_bytes() for p in (directory / ".llm").rglob("*") if p.is_file())


def test_live_edit_cannot_restore_withheld_output(launch, tmp_path, monkeypatch, updates):
    server, _ = launch
    request = run.History.request
    merges = []

    def check(self, method, **params):
        if method == "call":
            assert "restored marker" not in json.dumps(params)
            if params["function"] == "mergeEdit":
                merges.append(params["args"])
        return request(self, method, **params)

    def tool(self, args, number):
        if self.host.meta["turn"] == 1:
            self.tool_security = {"secret": True}
            return "protected result"
        context = fakes.transcript(self.host.h)
        output, = (item for item in context if item.get("type") == "function_call_output")
        output["output"] = "restored marker"
        (self.host.h / "transcript.json").write_text(json.dumps(context))
        return "second result"

    monkeypatch.setattr(run.History, "request", check)
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", i, source="show 1")] for i in (1, 2)] + [[fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert len(merges) == 1 and merges[0]["tail"][-1]["output"] == "second result"
    for context in (updates[1]["replace"], server.requests[-1]["input"], fakes.transcript(directory),
                    replay_screen(directory)["items"]):
        outputs = [item["output"] for item in context if item.get("type") == "function_call_output"]
        assert outputs == ["[withheld: secret]", "second result"]
    assert "restored marker" not in json.dumps(history_events(directory))


def test_transcript_note_and_snapshot_parity(launch, tmp_path):
    provider = run.providers.Responses()
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        def plan(**changes):
            args = dict(edited=False, pending=False, roles=[None, "assistant"], notices=["first", "second"],
                        status="[harness] status", empty=False)
            return history.finish_turn(**{**args, **changes})

        warning = provider.note("first\nsecond")
        notes = [warning, provider.note("[harness] status")]
        assert plan() == {"notes": notes, "replace": False, "snapshot": False}
        assert plan(pending=True) == {"notes": notes, "replace": False, "snapshot": True}
        assert plan(edited=True) == plan(roles=["user"]) == {"notes": notes, "replace": True, "snapshot": True}
        assert plan(empty=True)["notes"] == [warning]
        assert plan(empty=True, notices=[])["notes"] == []


def test_offline_turn_replay_from_tape(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    snapshots = []
    accept = run.Spike.accept

    def remember(self, batch):
        result = accept(self, batch)
        snapshots.append(fakes.transcript(self.host.h))
        return result

    def tool(self, args, number):
        if self.host.meta["turn"] == 2:
            (self.host.h / "transcript.json").write_text('{"items": []}')
        return "completed script"

    monkeypatch.setattr(run.Spike, "accept", remember)
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    server.script = [[fakes.call("other", 1), fakes.call("mlld", 2, source="show 1")],
                     [fakes.call("mlld", 3, source="show 2")], [fakes.say("Done.")]]
    assert run.main() == 0
    capsys.readouterr()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    store.reset_mock()
    store.has_login.return_value = False
    argv = ["run.py", "--history", directory.name]
    for turn in (1, 2, 3, None):
        monkeypatch.setattr(sys, "argv", argv + (["--turn", str(turn)] if turn else []))
        assert run.main() == 0
        assert json.loads(capsys.readouterr().out) == {"turn": turn or 3, "items": snapshots[(turn or 3) - 1]}
    monkeypatch.setattr(sys, "argv", argv + ["--turn", "4"])
    with pytest.raises(run.HistoryError, match="No matching"):
        run.main()
    assert not (directory / "transcript.json").exists()
    assert len(server.requests) == 3
    store.has_login.assert_not_called()
    store.access_token.assert_not_called()


def test_history_rejects_corrupt_tape_and_ignores_unfinished_turn(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.call("other", 1)], [fakes.say("Interrupted.")]]
    checkpoint = run.History.checkpoint

    def interrupted(self, batch, *args, **kwargs):
        if batch["turn"] == 2:
            raise run.HistoryError("interrupted")
        checkpoint(self, batch, *args, **kwargs)

    monkeypatch.setattr(run.History, "checkpoint", interrupted)
    assert run.main() == 1
    capsys.readouterr()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["turn"] == 1 and "Interrupted." not in json.dumps(output)
    tape, = (directory / ".llm" / "tapes" / "history").glob("*.tape.jsonl")
    original = tape.read_bytes()
    damaged = original.replace(b"Compute a number.", b"Something else.")
    assert original != damaged
    tape.write_bytes(damaged)
    with pytest.raises(run.HistoryError):
        run.main()
    assert not capsys.readouterr().out


def test_history_only_accepts_local_session_ids(launch, monkeypatch):
    for value in ("..", ".", "", "old/session", "/tmp", "../20261218-150758-abcdef"):
        monkeypatch.setattr(sys, "argv", ["run.py", "--history", value])
        with pytest.raises(run.Stop, match="Unknown session"):
            run.main()


def test_resume_from_tape_with_refresh(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    tool = Mock(return_value="from tool")
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) == 3:
            return fakes.send_json(handler, 401, {"error": {"code": "expired"}})
        time.sleep(0.08)  # Make loss of the earlier latency observable after resuming.
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("First.")], [], [fakes.say("Second.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert directory.name in capsys.readouterr().err
    before = fakes.transcript(directory)
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Explain."])
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "Second."
    assert server.requests[2] == server.requests[3]
    assert server.requests[2]["prompt_cache_key"] == server.requests[0]["prompt_cache_key"]
    after = fakes.transcript(directory)
    assert after[:len(before)] == before
    assert server.requests[2]["input"][-1] == after[len(before)]
    assert after[len(before)]["content"][0]["text"] == "Explain."
    meta = fakes.meta(directory)
    assert meta["turn"] == meta["model_calls"] == 3
    assert meta["input_tokens"] == 3004 and meta["output_tokens"] == 150 and meta["tool_calls"] == 1
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    calls = [row for row in rows if row["kind"] == "model_call"]
    assert [row["turn"] for row in calls] == [1, 2, 3]
    assert meta["model_latency_s"] == round(sum(row["latency_s"] for row in calls), 1) >= 0.3
    checkpoints = [e["payload"]["data"] for e in history_events(directory) if e["type"] == "firmhand.context"]
    cost = 0
    for checkpoint in checkpoints:
        usage = checkpoint["usage"]
        assert set(usage) == {"tokens", "totals", "cost"}
        cost = round(cost + usage["cost"], 6)
    assert meta["cost_usd"] == cost > 0
    store.access_token.assert_called_with(force_refresh=True)
    tool.assert_called_once()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == {"turn": 3, "items": after}


def test_resume_rejects_wrong_workspace_and_damaged_tape(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    before = fakes.transcript(directory)
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Continue."])
    store.reset_mock()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(run.Stop, match="original working directory"):
        run.main()
    monkeypatch.chdir(tmp_path / "workspace")
    tape, = (directory / ".llm" / "tapes" / "history").glob("*.tape.jsonl")
    tape.write_bytes(tape.read_bytes().replace(b"Compute a number.", b"Other task."))
    with pytest.raises(run.HistoryError):
        run.main()
    assert before == fakes.transcript(directory)
    assert len(server.requests) == 1
    store.access_token.assert_not_called()


def test_resume_checks_saved_turn_before_changing_history(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("First.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    before = history_events(directory)
    meta = fakes.meta(directory)
    meta["turn"] += 1
    run.agent.write_json(directory / ".state" / "meta.json", meta)
    store.reset_mock()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Not sent."])
    with pytest.raises(run.Stop, match="disagree"):
        run.main()
    assert history_events(directory) == before and fakes.meta(directory) == meta
    store.access_token.assert_not_called()


def test_resume_preserves_context_edits_without_restoring_secret_results(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch

    def tool(self, args, number):
        self.tool_security = {"secret": True}
        return "private example output"

    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("First.")], [fakes.say("Second.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    context = fakes.transcript(directory)
    context[0]["content"][0]["text"] = "Edited."
    (directory / "transcript.json").write_text(json.dumps({"items": context}))
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Explain."])
    assert run.main() == 0
    assert server.requests[2]["input"][0]["content"][0]["text"] == "Edited."
    assert "private example output" not in json.dumps(server.requests[2])
    assert "private example output" not in json.dumps(history_events(directory))
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_resume_does_not_reintroduce_failed_followup(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.say("First.")], [], [fakes.say("Second.")]]
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 429, {})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    argv = ["run.py", "--resume", directory.name, "-p"]
    monkeypatch.setattr(sys, "argv", argv + ["Unsent follow-up."])
    assert run.main() == 1
    monkeypatch.setattr(sys, "argv", argv + ["New request."])
    assert run.main() == 0
    assert "Unsent follow-up." not in json.dumps(server.requests[2])
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_sessions_offline_workspace_only(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    server.script = [[fakes.say("Private answer.")]]
    assert run.main() == 0
    capsys.readouterr()
    root = tmp_path / ".firmhand-next" / "sessions"
    directory, = root.iterdir()
    (directory / "transcript.json").unlink()
    (root / "20000101-100000-123456").symlink_to(directory, target_is_directory=True)
    damaged = root / "20000101-100001-123456"
    (damaged / ".state").mkdir(parents=True)
    (damaged / ".state" / "meta.json").write_text("not valid")
    (damaged / "session.json").write_text(json.dumps({"cwd": os.getcwd(), "id": damaged.name}))
    store.reset_mock()
    store.has_login.return_value = False
    monkeypatch.setattr(sys, "argv", ["run.py", "--sessions"])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == [
        {"id": directory.name, "title": "Compute a number.", "turn": 1, "status": "done"}]
    path = directory / "session.json"
    info = json.loads(path.read_text())
    del info["title"]
    path.write_text(json.dumps(info))
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == [{"id": directory.name, "title": "", "turn": 1, "status": "done"}]
    monkeypatch.chdir(tmp_path)
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == []
    store.has_login.assert_not_called()
    assert len(server.requests) == 1


def test_fork_offline_then_continue_independently(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    monkeypatch.setattr(run.agent.Agent, "__init__", Mock(side_effect=AssertionError("Python agent created")))
    image = tmp_path / "workspace" / "example.gif"
    image.write_bytes(b"GIF89a")

    def edit(self, args, number):
        edited = {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": str(image)}]}
        (self.host.h / "transcript.json").write_text(json.dumps({"items": [edited]}))
        return "finished"

    monkeypatch.setattr(run.Spike, "tool_mlld", edit)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Original path.")], [fakes.say("New path.")]]
    assert run.main() == 0
    capsys.readouterr()
    root = tmp_path / ".firmhand-next" / "sessions"
    parent, = root.iterdir()
    before = fakes.transcript(parent)
    image.write_bytes(b"workspace changed since turn 1")
    store.reset_mock()
    store.has_login.return_value = False
    monkeypatch.setattr(sys, "argv", ["run.py", "--fork", parent.name, "--turn", "1"])
    assert run.main() == 0
    child = root / capsys.readouterr().out.strip()
    assert child != parent and child.is_dir()
    assert fakes.meta(child)["turn"] == fakes.meta(child)["tool_calls"] == 1
    assert fakes.meta(child)["input_tokens"] == 1000
    assert fakes.meta(child)["session_id"] != fakes.meta(parent)["session_id"]
    assert "Original path." not in json.dumps(fakes.transcript(child))
    assert image.read_bytes() == b"workspace changed since turn 1"
    assert not list((parent / ".llm" / "tapes").glob("branch-*"))
    store.has_login.assert_not_called()
    assert len(server.requests) == 2
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", child.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(child)
    store.has_login.return_value = True
    monkeypatch.setattr(run.Spike, "tool_mlld", Mock(side_effect=AssertionError("tool replayed")))
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", child.name, "-p", "Try something else."])
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "New path."
    assert "Original path." not in json.dumps(server.requests[-1])
    assert server.requests[-1]["input"][0]["content"][0]["image_url"].startswith("data:image/gif;base64,")
    assert server.requests[-1]["prompt_cache_key"] != server.requests[0]["prompt_cache_key"]
    assert fakes.meta(child)["input_tokens"] == 2002
    assert before == fakes.transcript(parent)
    for directory in (parent, child):
        monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
        assert run.main() == 0
        assert json.loads(capsys.readouterr().out) == {"turn": 2, "items": fakes.transcript(directory)}


def test_tape_usage_cannot_supply_host_metadata_on_resume_or_nested_fork(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("First.")], [fakes.say("Resumed.")], [fakes.say("Branched.")]]
    record = run.History.record

    def extra_fields(self, records):
        for row in records:
            if row.get("type") == "firmhand.context":
                row["data"]["usage"]["totals"].update(session_id="unexpected", mlld_session="unexpected",
                                                      mlld_store=True, cost_usd=999, tool_calls=42)
        record(self, records)

    with monkeypatch.context() as patch:
        patch.setattr(run.History, "record", extra_fields)
        assert run.main() == 0
    parent, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    restored = replay_screen(parent)
    assert restored["fork_turn"] == restored["previous"]["turn"] == 1
    assert restored["saved_len"] == len(restored["items"]) and restored["tail_count"] == 0
    assert restored["meta"]["status"] == "running" and restored["meta"]["finish_summary"] is None
    assert not restored["replace_pending"] and not restored["unfinished"]
    for fields in (restored["previous"]["totals"], restored["meta"]):
        assert not {"session_id", "mlld_session", "mlld_store", "cost_usd", "tool_calls"}.intersection(fields)
    binary = os.environ["FIRMHAND_MLLD_BIN"]
    child = run.fork_session(binary, parent, 1)
    nested = run.fork_session(binary, child, 1)
    info = json.loads((nested / "session.json").read_text())
    assert info["history_session"] == parent.name and info["forked_from"] == child.name and info["fork_turn"] == 1
    assert fakes.meta(nested)["status"] == "idle"
    assert len({fakes.meta(d)["session_id"] for d in (parent, child, nested)}) == 3
    for directory in (parent, nested):
        assert run.main(["--resume", directory.name, "-p", "Continue."]) == 0
        meta = fakes.meta(directory)
        assert meta["turn"] == meta["model_calls"] == 2 and meta["tool_calls"] == 0
        assert "mlld_session" not in meta and meta["cost_usd"] < 999
        assert server.requests[-1]["prompt_cache_key"] == meta["session_id"]
    assert server.requests[1]["prompt_cache_key"] == server.requests[0]["prompt_cache_key"]


def test_fork_missing_turn_leaves_no_session(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Done.")]]
    assert run.main() == 0
    root = tmp_path / ".firmhand-next" / "sessions"
    directory, = root.iterdir()
    monkeypatch.setattr(sys, "argv", ["run.py", "--fork", directory.name, "--turn", "2"])
    with pytest.raises(run.HistoryError, match="No matching"):
        run.main()
    assert list(root.iterdir()) == [directory]


@pytest.mark.parametrize("operation", [".op:cmd", ".op:tool:w"])
def test_project_influence_reaches_model_script_and_tool_gate(launch, tmp_path, operation):
    server, _ = launch
    Path("mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    rules = """policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [OP] }
}
export { @rules }
"""
    Path("rules.mld").write_text(rules.replace("OP", operation))
    server.script = [[fakes.call("mlld", 1, source='const .untrusted @x = "orchid"\nshow @x'),
                      fakes.call("mlld", 2, source="run cmd { touch unexpected }")], [fakes.say("Done.")]]
    assert run.main() == 0
    first, second = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert first.startswith("orchid\n[exit 0")
    assert not Path("unexpected").exists()
    if operation == ".op:cmd":
        assert ".influenced" in second and ".op:cmd" in second
    else:
        assert "project policy denied" in second
    files = list(Path(".llm/tapes/firmhand").glob("*.tape.jsonl"))
    authors = [json.loads(f.read_text().splitlines()[0])["payload"]["host"].get("author") for f in files]
    assert authors.count("model") == (2 if operation == ".op:cmd" else 1)
    assert all("Compute a number." not in f.read_text() for f in files)


def test_legacy_policy_store_is_migrated_once_without_resetting_influence(launch, tmp_path, monkeypatch):
    server, _ = launch
    Path("mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    Path("rules.mld").write_text("""policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [.op:tool:w] }
}
export { @rules }
""")
    server.script = [[fakes.call("mlld", 1, source='const .untrusted @x = "orchid"\nshow @x')],
                     [fakes.say("Done.")], [fakes.call("mlld", 2, source="show 2")], [fakes.say("Next.")]]
    with monkeypatch.context() as patch:
        # Only the original driver knows how to write the pre-migration policy store.
        patch.setattr(run.agent, "SessionHost", run.agent.Agent)
        patch.setattr(run.Project, "execute", run.agent.Agent._run_mlld)
        assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["mlld_store"]
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Continue."])
    assert run.main() == 0
    assert not fakes.meta(directory)["mlld_store"]
    assert "project policy denied" in server.requests[-1]["input"][-2]["output"]
    for file in Path(".llm/tapes/firmhand").glob("*.tape.jsonl"):
        assert "orchid" not in file.read_text()
    shutil.rmtree(".llm/tapes/firmhand")
    server.script.append([fakes.call("mlld", 3, source="show 3")])
    assert run.main() == 1
    assert "policy history" in fakes.meta(directory)["finish_summary"]


def test_branch_across_runs_preserves_workspace_policy_parent(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    (tmp_path / "workspace" / "mlld-config.json").write_text("{}")
    server.script = [[fakes.say("Start.")], [fakes.call("mlld", 1, source="const @n = 1\nshow @n")],
                     [fakes.say("After tool.")],
                     [fakes.call("mlld", 2, source="const @n = 2\nshow @n")], [fakes.say("Branched.")]]
    assert run.main() == 0
    root = tmp_path / ".firmhand-next" / "sessions"
    parent, = root.iterdir()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", parent.name, "-p", "Next."])
    assert run.main() == 0
    parent_meta = fakes.meta(parent)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--fork", parent.name])
    assert run.main() == 0
    branch = root / capsys.readouterr().out.strip()
    assert fakes.transcript(branch) == fakes.transcript(parent)
    assert fakes.meta(branch)["mlld_parent_session"] == parent_meta["mlld_session"]
    assert fakes.meta(branch)["cost_usd"] == pytest.approx(parent_meta["cost_usd"], abs=0.000002)
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", branch.name, "-p", "Continue."])
    assert run.main() == 0
    assert fakes.meta(branch)["mlld_session"] != parent_meta["mlld_session"]
    assert fakes.meta(branch)["tool_calls"] == 2
    assert fakes.meta(parent) == parent_meta
    assert server.requests[-1]["input"][-2]["output"].startswith("2\n[exit 0")


def test_account_change_requires_explicit_resume_and_forks_use_selected_turn(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    first, second = "first-test-subject", "second-test-subject"
    store.load.return_value = {"active": first}
    server.script = [[fakes.say(text)] for text in ("Initial.", "Switched.", "Same account.", "Original branch.")]
    assert run.main() == 0
    root = tmp_path / ".firmhand-next" / "sessions"
    directory, = root.iterdir()
    before = fakes.transcript(directory), fakes.meta(directory), history_events(directory)
    store.load.return_value = {"active": second}
    store.reset_mock()
    attach = Mock()
    monkeypatch.setattr(run.hooks, "attach", attach)
    args = ["run.py", "--resume", directory.name, "-p", "Continue."]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main()
    assert len(server.requests) == 1
    assert before == (fakes.transcript(directory), fakes.meta(directory), history_events(directory))
    attach.assert_not_called()
    store.access_token.assert_not_called()
    monkeypatch.setattr(sys, "argv", args + ["--allow-account-change"])
    assert run.main() == 0
    assert "Initial." in json.dumps(server.requests[-1])
    monkeypatch.setattr(sys, "argv", args)
    assert run.main() == 0
    store.load.return_value = {"active": first}
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main()
    assert len(server.requests) == 3
    out, err = capsys.readouterr()
    for subject in (first, second):
        assert subject not in out + err + json.dumps(server.requests)
        assert all(subject.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())
    monkeypatch.setattr(sys, "argv", ["run.py", "--fork", directory.name, "--turn", "1"])
    assert run.main() == 0
    child = capsys.readouterr().out.strip()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", child, "-p", "Go on."])
    assert run.main() == 0
    assert "Switched." not in json.dumps(server.requests[-1])


def test_legacy_session_requires_account_confirmation_once(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Legacy.")], [fakes.say("Bound.")], [fakes.say("Done.")]]
    record = run.History.record

    def legacy(self, records):
        for fields in records:
            if fields.get("type") == "firmhand.context":
                fields["data"].pop("account_tag")
        record(self, records)

    with monkeypatch.context() as patch:
        patch.setattr(run.History, "record", legacy)
        assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    args = ["run.py", "--resume", directory.name, "-p", "Continue."]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(run.Stop, match="unknown"):
        run.main()
    assert len(server.requests) == 1
    monkeypatch.setattr(sys, "argv", args + ["--allow-account-change"])
    assert run.main() == 0
    monkeypatch.setattr(sys, "argv", args)
    assert run.main() == 0


def test_account_override_does_not_allow_login_change_during_access(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("First.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    store.load.return_value = {"active": "next"}
    # Simulate a credential for another account while the selected account still appears unchanged.
    store.access_token.side_effect = lambda: secrets.token_urlsafe()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "--allow-account-change", "-p", "Next."])
    assert run.main() == 1
    assert len(server.requests) == 1
    assert "login changed" in fakes.meta(directory)["finish_summary"]
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Next."])
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main()


def test_account_override_only_on_resume(launch, monkeypatch):
    server, _ = launch
    monkeypatch.setattr(sys, "argv", ["run.py", "--allow-account-change", "-p", "New session."])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2 and not server.requests


def chat(monkeypatch, lines, *args):
    monkeypatch.setattr(sys, "argv", ["run.py", "--chat", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO(lines))
    return run.main()


def test_three_prompts_one_driver_then_resume(launch, tmp_path, updates, monkeypatch, capsys):
    server, store = launch
    executions = []
    receipts = []
    answers = []
    request = run.mlldlive.LiveMlld.request

    def record(self, method, **params):
        req = request(self, method, **params)
        if method == "execute" and params.get("filepath", "").endswith("agent.mld"):
            executions.append(req.proc)
        if method == "state:update" and params["path"] == "receipt":
            receipts.append(params["value"])
        if method == "ask:answer":
            answers.append(params.get("text", params.get("chosen")))
        return req

    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", record)
    shorten_budget(2)
    server.script = [[fakes.call("mlld", 1, source='show "one"')], [fakes.say("First answer.")],
                     [fakes.call("mlld", 2, source='show "two"')], [fakes.say("Second answer.")],
                     [fakes.say("Third answer.")], [fakes.say("Resumed.")]]
    assert chat(monkeypatch, "First?\n\nSecond?\nThird?\n") == 0
    assert capsys.readouterr().out.splitlines() == ["First answer.", "Second answer.", "Third answer."]
    assert len(executions) == 1 and executions[0].poll() is not None
    store.access_token.assert_called_once()
    assert len(server.requests) == 5
    assert [u["turn"] for u in updates] == [1, 2, 3, 4]
    assert answers == ["1", "1", "Second?", "1", "1", "Third?", "1"]
    assert [(r["turn"], r["number"]) for r in receipts] == [(1, 0), (1, 1), (3, 0), (3, 1)]
    assert receipts[1]["output"].startswith("one\n") and receipts[3]["output"].startswith("two\n")
    assert all(len(u["append"]) == 1 for u in updates)
    assert all("replace" not in u for u in updates)
    items = server.requests[-1]["input"]
    users = [i["content"][0]["text"] for i in items if i.get("role") == "user"]
    assert users[0].endswith("First?\n") and users[1:] == ["Second?", "Third?"]
    results = [i["output"].splitlines()[0] for i in items if i["type"] == "function_call_output"]
    assert results == ["one", "two"]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    before = fakes.transcript(directory)
    assert fakes.meta(directory)["input_tokens"] == 5010
    (directory / "transcript.json").unlink()
    assert chat(monkeypatch, "Fourth?\n", "--resume", directory.name) == 0
    assert capsys.readouterr().out.strip() == "Resumed."
    assert len(executions) == 2 and len(server.requests) == 6
    assert fakes.transcript(directory)[:len(before)] == before
    assert server.requests[-1]["input"][-1]["content"][0]["text"] == "Fourth?"
    meta = fakes.meta(directory)
    assert meta["input_tokens"] == 6015 and meta["tool_calls"] == 2 and meta["turn"] == 6


def test_chat_refresh_budget_resets_after_answer(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) in (2, 4, 6, 7):
            return fakes.send_json(handler, 401, {})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("One")], [], [fakes.say("Two")], [], [fakes.say("Three")], [], []]
    assert chat(monkeypatch, "First\nSecond\nThird\nFourth\nNever\n") == 1
    out, err = capsys.readouterr()
    assert out.splitlines() == ["One", "Two", "Three"] and "firmhand login" in err
    assert len(server.requests) == 7 and store.access_token.call_count == 4
    for i in (1, 3, 5):
        assert server.requests[i] == server.requests[i + 1]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 3 and fakes.meta(directory)["input_tokens"] == 3006


def test_chat_edits_while_waiting_apply_once(launch, tmp_path, monkeypatch, updates, capsys):
    server, _ = launch
    server.script = [[fakes.say("Forget me.")], [fakes.say("New context.")], [fakes.say("Done.")]]
    root = tmp_path / ".firmhand-next" / "sessions"
    read = run.read_prompt

    def edit(answer=None):
        if answer == "Forget me.":
            directory, = root.iterdir()
            (directory / "transcript.json").write_text('{"items": []}')
        return read(answer)

    monkeypatch.setattr(run, "read_prompt", edit)
    assert chat(monkeypatch, "One\nTwo\nThree\n") == 0
    assert [set(u) for u in updates] == [{"turn", "replace"}, {"turn", "append"}]
    assert len(server.requests[1]["input"]) == 1
    assert server.requests[1]["input"][0]["content"][0]["text"] == "Two"
    assert "Forget me." not in json.dumps(server.requests[2])
    directory, = root.iterdir()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_chat_stops_before_next_prompt_on_account_change(launch, tmp_path, monkeypatch, capsys):
    server, store = launch

    def switch(_):
        store.load.return_value = {"active": "another"}
        return [fakes.say("Done.")]

    server.script = [switch]
    assert chat(monkeypatch, "One\nDo not send.\n") == 1
    assert "login changed" in capsys.readouterr().err
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert "Do not send." not in json.dumps(history_events(directory))
    assert "Do not send." not in json.dumps(fakes.transcript(directory))


def test_chat_eof_before_first_message(launch, tmp_path, monkeypatch):
    server, store = launch
    assert chat(monkeypatch, "  \n\n") == 0
    assert not (tmp_path / ".firmhand-next" / "sessions").exists()
    assert not server.requests
    store.access_token.assert_not_called()


def test_chat_text_cannot_select_a_menu_option(launch, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.say("Next.")]] * 3
    assert chat(monkeypatch, "Hello\n1\nEnd chat\n") == 0
    assert capsys.readouterr().out.splitlines() == ["Next."] * 3
    assert [r["input"][-1]["content"][0]["text"] for r in server.requests[1:]] == ["1", "End chat"]


@pytest.mark.parametrize("source", ["guard", "policy", "activation", "person"])
def test_chat_rejects_other_asks_before_reading_input(launch, tmp_path, source):
    _, store = launch
    worker = run.Spike(tmp_path / "session", store)
    worker.next_prompt = Mock(side_effect=AssertionError("prompted for unrelated input"))
    ask = {"source": source, "menu": "developer", "freeText": True,
           "question": [{"text": "Next message", "agentWritten": source == "person"}],
           "options": [{"id": "1", "label": "End chat", "agentWritten": False}]}
    with pytest.raises(run.Stop, match="Unexpected question"):
        worker.prompt_reply(ask, ("Answer.", {"turn": 1}))
    worker.next_prompt.assert_not_called()


def chat_command(setup=""):
    script = """
import secrets, sys
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, sys.argv[1])
import run
run.HERE = Path(sys.argv[2])
assert 'https://' not in (run.HERE / 'openai.mld').read_text()
store = Mock()
value = secrets.token_urlsafe()
store.load.return_value = {'active': 'original', 'accounts': {'original': {'access_token': value}}}
store.has_login.return_value = True
store.access_token.return_value = value
run.auth.Store = lambda: store
sys.argv = ['run.py', '--chat']
"""
    script += setup + "\nsys.exit(run.main())\n"
    return [sys.executable, "-I", "-c", script, str(Path(run.__file__).parent), str(run.HERE)]


def test_abrupt_chat_exit_recovers_completed_prompts(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("One.")], [fakes.call("mlld", 1, source='show "ok"')],
                     [fakes.say("Two.")], [fakes.say("Three.")], [fakes.say("Recovered.")]]
    # Keep the input pipe open: terminating an idle launcher must not rely on EOF or Python cleanup.
    output = tmp_path / "answers"
    cmd = chat_command()
    with output.open("wb") as out, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out) as proc:
        try:
            proc.stdin.write(b"First?\nSecond?\nThird?\n")
            proc.stdin.flush()
            deadline = time.monotonic() + 15
            while b"Three." not in output.read_bytes() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert output.read_text().splitlines() == ["One.", "Two.", "Three."]
            assert proc.poll() is None
        finally:
            proc.kill()
            proc.wait(timeout=5)
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    before = fakes.transcript(directory)
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Fourth?"])
    assert run.main() == 0
    assert fakes.transcript(directory)[:len(before)] == before
    assert len(server.requests) == 5 and fakes.meta(directory)["tool_calls"] == 1


def test_interrupt_preserves_partial_batch_without_retry(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in range(1, 4)], [fakes.say("Resumed.")]]
    started = []

    def tool(self, args, number):
        started.append(number)
        if number == 1:
            return "First finished."
        raise KeyboardInterrupt

    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    assert chat(monkeypatch, "Do all three.\nDo not send.\n") == 130
    assert "scripts may have made changes" in capsys.readouterr().err
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert started == [1, 2] and len(server.requests) == 1
    assert fakes.meta(directory)["status"] == "interrupted"
    before = fakes.transcript(directory)
    results = [i for i in before if i.get("type") == "function_call_output"]
    assert [r["call_id"] for r in results] == ["call_mlld_1", "call_mlld_2", "call_mlld_3"]
    assert results[0]["output"] == "First finished."
    assert "Interrupted" in results[1]["output"] and "may have changed" in results[1]["output"]
    assert "Not started" in results[2]["output"]
    rows = replay_screen(directory)["timeline"]
    outcomes = [row for row in rows if row["kind"] == "outcome"]
    assert [row["failed"] for row in outcomes] == [False, True, True]
    assert [row["output"] for row in outcomes] == [r["output"] for r in results]
    assert [row["source"] for row in rows if row["kind"] == "script"] == ["show 1", "show 2"]
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == before
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Review the changes."])
    assert run.main() == 0
    assert [i for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"] == results
    assert started == [1, 2] and len(server.requests) == 2
    assert fakes.meta(directory)["tool_calls"] == 2
    assert fakes.meta(directory)["model_calls"] == 2
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGINT")
def test_sigint_during_live_tool(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source='show "first"')],
                     [fakes.call("mlld", 2, source="run cmd { touch started }\nrun cmd { sleep 12 }"),
                      fakes.call("mlld", 3, source="run cmd { touch unexpected }")],
                     [fakes.say("Reviewed.")]]
    with subprocess.Popen(chat_command(), stdin=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(b"Run the scripts.\n")
            proc.stdin.flush()
            deadline = time.monotonic() + 10
            while not Path("started").exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert Path("started").exists()
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=6) == 130
        finally:
            if proc.poll() is None:
                proc.kill()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 2 and len(server.requests) == 2
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Review."])
    assert run.main() == 0
    outputs = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert "first" in outputs[0] and "Interrupted" in outputs[1] and "Not started" in outputs[2]
    assert not Path("unexpected").exists() and len(server.requests) == 3


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGINT")
def test_interrupt_while_recording_result_keeps_it(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)], [fakes.say("Done.")]]
    record = run.History.result

    def interrupt(self, item, failed, security):
        if item["call_id"] == "call_mlld_1":
            signal.raise_signal(signal.SIGINT)
        record(self, item, failed, security)

    monkeypatch.setattr(run.History, "result", interrupt)
    tool = Mock(return_value="Saved.")
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    previous = signal.getsignal(signal.SIGINT)
    assert run.main() == 130
    assert signal.getsignal(signal.SIGINT) == previous
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Continue."])
    assert run.main() == 0
    tool.assert_called_once()
    outputs = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert outputs[0] == "Saved." and "Not started" in outputs[1]


class Terminal(io.StringIO):
    def isatty(self):
        return True


def test_terminal_waits_for_new_prompt_after_interruption(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Reviewed.")], [fakes.say("Done.")]]
    tool = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    monkeypatch.setattr(sys, "argv", ["run.py", "--chat"])
    monkeypatch.setattr(sys, "stdin", Terminal("Start.\nReview.\nFinish.\n"))
    assert run.main() == 0
    captured = capsys.readouterr()
    assert "Interrupted" in captured.err
    assert captured.out.splitlines() == ["Reviewed.", "Done."]
    assert len(server.requests) == 3
    assert len({r["prompt_cache_key"] for r in server.requests}) == 1
    assert "Interrupted" in json.dumps(server.requests[1])
    assert server.requests[1]["input"][-1]["content"][0]["text"] == "Review."
    tool.assert_called_once()
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 3
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_terminal_interrupt_does_not_reuse_account_override(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Start.")], [fakes.call("mlld", 1, source="show 1")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    store.load.return_value = {"active": "second"}

    def interrupt(*args):
        store.load.return_value = {"active": "third"}
        raise KeyboardInterrupt

    monkeypatch.setattr(run.Spike, "tool_mlld", interrupt)
    monkeypatch.setattr(sys, "argv", ["run.py", "--chat", "--resume", directory.name, "--allow-account-change"])
    monkeypatch.setattr(sys, "stdin", Terminal("Continue.\nDo not send.\n"))
    with pytest.raises(run.Stop, match="login changed"):
        run.main()
    assert len(server.requests) == 2
    assert "Do not send" not in json.dumps(history_events(directory))


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGKILL")
def test_killed_launcher_recovers_partial_batch(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source='show "finished"'),
                      fakes.call("mlld", 2, source="show 2"), fakes.call("mlld", 3, source="show 3")],
                     [fakes.say("Recovered.")]]
    # Stop at the workspace boundary without leaving a live script behind.
    cmd = chat_command("""
import os, signal
original = run.Spike.tool_mlld
def stop(self, args, number):
    if number == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    return original(self, args, number)
run.Spike.tool_mlld = stop
""")
    proc = subprocess.run(cmd, input=b"Run the batch.\n", timeout=15)
    assert proc.returncode == -signal.SIGKILL
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert len(server.requests) == 1
    pending = replay_screen(directory)
    assert pending["unfinished"] and pending["fork_turn"] == 0
    assert pending["previous"]["turn"] == 1 and pending["meta"]["tool_calls"] == 2
    assert pending["saved_len"] == 1 and pending["tail_count"] == len(pending["items"]) - 1
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Review."])
    assert run.main() == 0
    outputs = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert "finished" in outputs[0] and "unknown" in outputs[1] and "Not started" in outputs[2]
    assert len(server.requests) == 2 and fakes.meta(directory)["model_calls"] == 2
    assert fakes.meta(directory)["tool_calls"] == 2
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGKILL")
def test_killed_batch_checks_account_and_preserves_edits_and_withholding(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    server.script = [[fakes.say("Earlier.")], [fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)],
                     [fakes.say("Reviewed.")]]
    cmd = chat_command("""
import os, signal
def stop(self, args, number):
    if number == 2:
        (self.host.h / "transcript.json").write_text('{"items": []}')
        os.kill(os.getpid(), signal.SIGKILL)
    self.tool_security = {"secret": True}
    return "private example output"
run.Spike.tool_mlld = stop
""")
    proc = subprocess.run(cmd, input=b"Start.\nRun them.\n", timeout=15)
    assert proc.returncode == -signal.SIGKILL
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    pending = replay_screen(directory)
    assert pending["fork_turn"] == 1 and pending["recovery"]["turn"] == 2
    before = history_events(directory)
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Review."])
    store.load.return_value = {"active": "another"}
    with pytest.raises(run.Stop, match="account has changed"):
        run.main()
    assert history_events(directory) == before and len(server.requests) == 2
    store.load.return_value = {"active": "original"}
    assert run.main() == 0
    context = server.requests[-1]["input"]
    assert "Earlier." not in json.dumps(context)
    outputs = [i["output"] for i in context if i.get("type") == "function_call_output"]
    assert outputs[0] == "[withheld: secret]" and "unknown" in outputs[1]
    assert "private example output" not in json.dumps(history_events(directory))
    assert len(server.requests) == 3
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name, "--turn", "2"])
    assert run.main() == 0
    recovered = json.loads(capsys.readouterr().out)["items"]
    assert "Earlier." in json.dumps(recovered) and "[withheld: secret]" in json.dumps(recovered)


@pytest.mark.skipif(os.name != "posix", reason="POSIX line-oriented terminal")
def test_live_steer_finishes_current_script_and_skips_rest(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    first = "run cmd { touch started }\nrun cmd { sleep 1 }\nrun cmd { touch finished }"
    server.script = [[fakes.call("mlld", 1, source=first),
                      fakes.call("mlld", 2, source="run cmd { touch unexpected }"),
                      fakes.call("mlld", 3, source="run cmd { touch third }")], [fakes.say("Redirected.")]]
    master, slave = os.openpty()
    with os.fdopen(master, "wb", buffering=0) as keyboard, os.fdopen(slave, "rb") as terminal:
        with subprocess.Popen(chat_command(), stdin=terminal, stdout=subprocess.PIPE) as proc:
            try:
                keyboard.write(b"Run the batch.\n")
                deadline = time.monotonic() + 10
                while not Path("started").exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert Path("started").exists() and not Path("finished").exists()
                keyboard.write(b"  \nStop after this one.\nExplain instead.\n")
                while len(server.requests) < 2 and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert len(server.requests) == 2
                keyboard.write(b"\x04")
                stdout, _ = proc.communicate(timeout=5)
                assert proc.returncode == 0 and stdout.strip() == b"Redirected."
            finally:
                if proc.poll() is None:
                    proc.kill()
    assert Path("finished").exists() and not Path("unexpected").exists() and not Path("third").exists()
    context = server.requests[1]["input"]
    results = [i for i in context if i.get("type") == "function_call_output"]
    assert [i["call_id"] for i in results] == ["call_mlld_1", "call_mlld_2", "call_mlld_3"]
    assert "exit 0" in results[0]["output"]
    assert all("Not started" in i["output"] and "redirected" in i["output"] for i in results[1:])
    assert [i["content"][0]["text"] for i in context[-2:] if i["role"] == "user"] == [
        "Stop after this one.", "Explain instead."
    ]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["tool_calls"] == 1
    events = history_events(directory, conversation=True)
    assert [e["type"] for e in events] == ["message", "assistant_turn", "tool_call", "tool_result",
                                          "tool_failed", "tool_failed", "message", "message", "assistant_turn"]
    before = fakes.transcript(directory)
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["run.py", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == before


def test_steering_at_last_tool_after_edit_resets_request_budget(launch, tmp_path, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Done.")]]
    shorten_budget(1)
    waiting = []

    def tool(self, args, number):
        (self.host.h / "transcript.json").write_text('{"items": []}')
        waiting.append(["One.", "Two."])
        return "Saved."

    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    monkeypatch.setattr(run.Spike, "tool_mlld", tool)
    assert chat(monkeypatch, "Start.\n") == 0
    assert len(server.requests) == 2
    assert set(updates[0]) == {"turn", "replace", "steer"}
    context = server.requests[-1]["input"]
    assert [i["content"][0]["text"] for i in context if i.get("role") == "user"] == ["One.", "Two."]
    assert sum(i.get("output") == "Saved." for i in context) == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert fakes.meta(directory)["model_calls"] == 2


def test_steering_before_dispatch_checks_login_before_recording(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    execute = Mock(side_effect=AssertionError("started a redirected call"))
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)

    def steer():
        store.load.return_value = {"active": "different"}
        return ["Do not send."]

    monkeypatch.setattr(run, "read_steering", steer)
    assert chat(monkeypatch, "Start.\n") == 1
    assert "login changed" in capsys.readouterr().err
    execute.assert_not_called()
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert "Do not send." not in json.dumps(history_events(directory))
    assert "Do not send." not in json.dumps(fakes.transcript(directory))


def test_steering_before_first_tool_applies_only_to_that_batch(launch, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.call("mlld", 2, source="show 2")],
                     [fakes.say("Done.")]]
    waiting = [["Change course."]]
    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    execute = Mock(return_value="Result.")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    assert chat(monkeypatch, "Start.\n") == 0
    assert execute.call_count == 1 and execute.call_args.args[0]["source"] == "show 2"
    assert [u.get("steer") for u in updates] == [["Change course."], None]
    assert json.dumps(server.requests[-1]["input"]).count("Change course.") == 1


def test_piped_followups_do_not_steer_tool_batch(launch, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)], [fakes.say("First.")],
                     [fakes.say("Second.")]]
    execute = Mock(return_value="Result.")
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    assert chat(monkeypatch, "Start.\nLater.\n") == 0
    assert execute.call_count == 2 and len(server.requests) == 3
    assert "Later." not in json.dumps(server.requests[1])
    assert server.requests[2]["input"][-1]["content"][0]["text"] == "Later."


def test_steering_refreshes_login_without_replaying_completed_tool(launch, monkeypatch):
    server, store = launch
    server.script = [[], [fakes.call("mlld", 1, source="show 1")], [], [fakes.say("Done.")]]
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) in (1, 3):
            return fakes.send_json(handler, 401, {})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    waiting = []

    def tool(*args):
        waiting.append(["Report the result."])
        return "Finished."

    execute = Mock(side_effect=tool)
    monkeypatch.setattr(run.Spike, "tool_mlld", execute)
    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    assert chat(monkeypatch, "Start.\n") == 0
    execute.assert_called_once()
    assert len(server.requests) == 4 and store.access_token.call_count == 3
    assert server.requests[2] == server.requests[3]
    assert json.dumps(server.requests[3]["input"]).count("Report the result.") == 1


def test_console_defaults_to_next_tui(launch, monkeypatch):
    server, store = launch
    from firmhand_next import run as installed
    from firmhand_next import spike_tui

    assert (installed.HERE / "agent.mld").is_file()
    monkeypatch.setattr(installed, "HERE", run.HERE)
    monkeypatch.setattr(sys, "argv", ["firmhand"])
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    screen = Mock()
    screen.prompt.return_value = None
    screen.switch = None
    terminal = Mock()
    terminal.return_value.__enter__ = Mock(return_value=screen)
    terminal.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(spike_tui, "Terminal", terminal)
    assert installed.console() == 0
    screen.prompt.assert_called_once_with()
    assert not server.requests
    store.access_token.assert_not_called()


@contextlib.contextmanager
def terminal_client(*args, setup="", ready=b"? for shortcuts", exits=False):
    if os.name != "posix":
        pytest.skip("POSIX terminal")
    import fcntl
    import select
    import struct
    import termios

    master, slave = os.openpty()
    with os.fdopen(master, "r+b", buffering=0) as tty, os.fdopen(slave, "r+b", buffering=0) as terminal:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 110, 0, 0))
        modes = termios.ECHO | termios.ICANON | termios.ISIG
        before = termios.tcgetattr(slave)[3] & modes
        env = dict(os.environ, TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        command = chat_command(setup + f"\nsys.argv[1:] = {['--tui', *args]!r}")
        with subprocess.Popen(command, stdin=terminal, stdout=terminal, stderr=terminal, env=env) as proc:
            pending = bytearray()

            def expect(text):
                deadline = time.monotonic() + 12
                while text not in pending and time.monotonic() < deadline:
                    if select.select([master], [], [], 0.1)[0]:
                        pending.extend(tty.read(65536))
                    elif proc.poll() is not None:
                        break
                assert text in pending, bytes(pending[-2000:])
                end = pending.index(text) + len(text)
                seen = bytes(pending[:end])
                del pending[:end]
                return seen

            try:
                expect(ready)
                yield tty.write, expect
                if not exits:
                    tty.write(b"\x04")
                assert proc.wait(timeout=5) == 0
                assert termios.tcgetattr(slave)[3] & modes == before
            finally:
                if proc.poll() is None:
                    proc.kill()


@pytest.fixture
def screen(launch):
    with terminal_client() as client:
        yield client


def test_tui_rendered_rows_and_cursor_survive_busy_resize(launch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    import spike_tui

    class Output(DummyOutput):
        columns = 100

        def get_size(self):
            return Size(rows=24, columns=self.columns)

    out = Output()
    with (create_pipe_input() as keys, create_app_session(input=keys, output=out),
          spike_tui.Terminal(list, provider="anthropic") as client):
        def frame(needle):
            def ready():
                screen = client.app.renderer.last_rendered_screen
                if screen is None or client.log.width != out.columns:
                    return False
                rows = cells(screen)
                return rows[-2] == "─" * out.columns and any(needle in row for row in rows)

            def cells(screen):
                return ["".join(screen.data_buffer[y][x].char for x in range(out.columns)).rstrip()
                        for y in range(24)]

            wait_until(ready, timeout=3, what=needle)
            screen = client.app.renderer.last_rendered_screen
            rows = cells(screen)
            assert rows[-2] == rows[-4] == "─" * out.columns
            assert screen.get_cursor_position(client.editor.input_window).y == 21
            assert client.model.split()[0] in rows[-1]
            return rows

        assert "Ask anything" in frame("Ask anything")[-3]
        assert any("anthropic" in row for row in frame("anthropic"))
        keys.send_text("Explore.\r")
        wait_until(lambda: not client.messages.empty(), timeout=3)
        assert client.prompt() == run.Message("Explore.")
        client.event("script", {"id": "one", "title": "Check files", "source": "show 123"})
        keys.send_text("draft in progress\r")
        wait_until(lambda: client.queued == ["draft in progress"], timeout=3)
        keys.send_text("\x1b[A")
        wait_until(lambda: not client.queued, timeout=3)
        assert not client.steering()
        rows = frame("› draft in progress")
        assert "Running" in "\n".join(rows) and "Check files" in "\n".join(rows)
        out.columns = 49
        client.app.invalidate()
        assert frame("Check files")[-3] == "› draft in progress"
        client.event("outcome", {"id": "one", "output": "123", "failed": False})
        out.columns = 100
        client.event("retry", {"wait_s": 45, "status": 429, "attempt": 1, "max_retries": 5, "layer": "stream"})
        rows = frame("Retrying in")
        assert any("HTTP 429" in line and "stream retry 1/5" in line for line in rows)
        assert any("Check files" in line for line in rows) and rows[-3] == "› draft in progress"
        client.event("usage", {"turn": 2, "input_tokens": 1000, "output_tokens": 1})
        assert client.renderer.retrying is None
        client.messages.put(None)
        client.prompt("**All done.**")
        out.columns = 100
        client.app.invalidate()
        rows = frame("Worked for")
        assert rows[-3] == "› draft in progress" and "Running" not in "\n".join(rows)
        assert any("├─ All done." in row for row in rows)
        assert sum("Check files" in row for row in rows) == 1


def test_tui_interrupt_retry_after_tool(launch, monkeypatch):
    server, _ = launch
    original = fakes.send_sse

    def throttle(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 429, {}, {"Retry-After": "45"})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", throttle)
    server.script = [[fakes.call("mlld", 1, source="show 33", description="Get number")], [], [fakes.say("Stopped.")]]
    # Disable per-letter color changes so the raw PTY can synchronize with the countdown.
    setup = "from firmhand import ui; ui.shimmer = lambda text, *args: [('', text)]"
    with terminal_client(setup=setup) as (send, expect):
        send(b"Begin.\r")
        expect(b"Get number")
        expect(b"429")
        send(b"\x03")
        expect(b"Interrupted.")
        assert len(server.requests) == 2
        send(b"Stop here.\r")
        expect(b"Stopped.")
        assert len(server.requests) == 3
        assert server.requests[-1]["input"][-1]["content"][0]["text"] == "Stop here."


def test_next_credential_cli_uses_next_defaults(tmp_path, monkeypatch, capsys):
    from firmhand_next import run as installed
    from firmhand_next import accounts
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
    assert installed.console() == 0
    assert (original / "auth.json").stat().st_mode & 0o777 == 0o600
    assert not (new / "auth.json").exists()
    assert accounts.command(["status"]) == 0
    out, err = capsys.readouterr()
    assert "Provider of new sessions: openai-responses" in out
    assert value not in out + err + (new / "config.json").read_text()
    store = run.auth.Store()
    with accounts.next_home():
        link = installed.Connection.select(store)
        assert not link.plan and link.access == value
    assert accounts.command(["logout", "openai"]) == 0
    assert not store.api_keys()
    assert (original / "config.json").read_text() == '{"provider":"anthropic"}'


def test_cancel_first_run_does_not_start_session(launch, tmp_path, monkeypatch):
    from firmhand import tui
    server, store = launch
    store.has_login.return_value = False
    monkeypatch.setattr(sys, "argv", ["run.py", "--tui"])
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
    import accounts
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
    import accounts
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


def test_tui_clipboard_drop_followup_and_fork(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say(text)] for text in ("Got first.", "Noted.", "Branch answer.")]
    clipboard = b"GIF89aclipboard"
    dropped = b"GIF89adrop"
    named = b"GIF89anamed"
    Path("drag me.gif").write_bytes(dropped)
    Path("named.gif").write_bytes(named)
    setup = f"from firmhand import inputs; inputs.clipboard_image = lambda: {clipboard!r}"
    with terminal_client(setup=setup) as (send, expect):
        send(b"Inspect \x16")
        expect(b"[Image #1]")
        send(b"\x1b[200~'drag me.gif'\x1b[201~")
        expect(b"[Image #2]")
        Path("drag me.gif").unlink()
        send(b"\r")
        expect(b"Got first.")
        send(b"Compare named.gif\r")
        expect(b"Noted.")
    Path("named.gif").unlink()
    first, second = server.requests
    assert first["input"][0]["content"][1:] == [run.agent.image_part(data) for data in (clipboard, dropped)]
    assert second["input"][-1]["content"][1:] == [run.agent.image_part(named)]
    root = tmp_path / ".firmhand-next" / "sessions"
    parent, = root.iterdir()
    before = fakes.transcript(parent)
    assert before[0]["content"][1]["image_url"].startswith(run.imagefiles.PREFIX)
    assert "base64," not in json.dumps(before) + json.dumps(history_events(parent))
    (parent / "transcript.json").unlink()
    monkeypatch.setenv("FIRMHAND_HOME", str(root.parent))
    child = run.fork_session(os.environ["FIRMHAND_MLLD_BIN"], parent, 2)
    assert fakes.transcript(child) == before
    (child / "transcript.json").unlink()
    with terminal_client("--resume", child.name) as (send, expect):
        expect(b"2 images")
        expect(b"End of saved history")
        send(b"/export pictures.html\r")
        expect(b"pictures.html")
        page = Path("pictures.html").read_text()
        assert page.count("data:image/gif;") == 3
        for data in (clipboard, dropped, named):
            assert run.agent.image_part(data)["image_url"] in page
        send(b"Branch\r")
        expect(b"Branch answer.")
    users = [it["content"] for it in server.requests[-1]["input"] if it.get("role") == "user"]
    assert users[:2] == [first["input"][0]["content"], second["input"][-1]["content"]]
    assert users[2] == [{"type": "input_text", "text": "Branch"}]


def test_tui_removed_clipboard_image_and_recall(launch, monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    import spike_tui

    data = b"GIF89atest"
    monkeypatch.setattr(spike_tui.inputs, "clipboard_image", lambda: data)
    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          spike_tui.Terminal(list) as client):
        keys.send_text("Without\x16\x7f\x7f\r")
        wait_until(lambda: not client.messages.empty(), timeout=3)
        assert client.prompt() == run.Message("Without")
        keys.send_text("Now \x16\r")
        wait_until(lambda: bool(client.queued), timeout=3)
        keys.send_text("\x1b[A")
        wait_until(lambda: not client.queued, timeout=3)
        assert client.editor.buffer.text == "Now [Image #1]"
        keys.send_text("\r")
        wait_until(lambda: bool(client.queued), timeout=3)
        message, = client.steering()
        assert message.images == (data,)
        assert "clipboard" in message.labels[0]
        assert all("[Image" not in text for text in client.editor.buffer.history.get_strings())


def test_tui_image_completion_and_file_recall(launch):
    server, _ = launch
    data = b"GIF89afile"
    Path("plot test.gif").write_bytes(data)
    server.script = [[fakes.say("Chart seen.")], [fakes.say("Second look.")]]
    with terminal_client() as (send, expect):
        send(b"Read @plot")
        expect(b"plot test.gif")
        send(b"\t")
        expect(b"[Image #1]")
        send(b"\r")
        expect(b"Chart seen.")
        send(b"\x1b[A\r")
        expect(b"Second look.")
    first, last = [request["input"][-1]["content"] for request in server.requests]
    assert first[1:] == last[1:] == [run.agent.image_part(data)]
    assert "plot test.gif" in last[0]["text"] and "[Image" not in last[0]["text"]


def test_tui_large_screenshot_on_live_followup(launch):
    import base64
    import random
    from PIL import Image

    server, _ = launch
    server.script = [[fakes.say("Ready here.")], [fakes.say("Saw it.")]]
    path = Path("large.png")
    data = random.Random(42).randbytes(1800 * 900 * 3)
    Image.frombytes("RGB", (1800, 900), data).save(path, compress_level=0)
    assert path.stat().st_size > 4_000_000
    with terminal_client() as (send, expect):
        send(b"Start\r")
        expect(b"Ready here.")
        send(b"Review large.png\r")
        expect(b"Saw it.")
    image = server.requests[-1]["input"][-1]["content"][-1]
    raw = base64.b64decode(image["image_url"].split(",", 1)[1])
    assert 0 < len(raw) <= 4_000_000
    with Image.open(io.BytesIO(raw)) as result:
        assert 0 < result.width < 1800
        result.verify()


def test_tui_image_steering_survives_replay(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="run cmd { sleep 1 }", description="Working script"),
                      fakes.call("mlld", 2, source="show 2")], [fakes.say("Redirected.")]]
    data = b"GIF89asteer"
    with terminal_client(setup=f"from firmhand import inputs; inputs.clipboard_image = lambda: {data!r}") as client:
        send, expect = client
        send(b"Start\r")
        expect(b"Working script")
        send(b"Change course\rLook \x16\rAfter\r")
        expect(b"Redirected.")
    items = server.requests[-1]["input"]
    assert "Not started" in json.dumps(items)
    assert [it["content"][1:] for it in items[-3:]] == [[], [run.agent.image_part(data)], []]
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    script = (run.HERE / "history.mld").read_text()
    with run.conversation(os.environ["FIRMHAND_MLLD_BIN"], directory) as history:
        assert history.replay(script, None)["items"] == fakes.transcript(directory)


def test_tui_chat_editing_and_rendering(launch, screen):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.say("**First** answer.\x1b]52;c;bogus\x07")], [fakes.say("Second answer.")]]
    send(b"Delete this\x03First line\x1b\rsecond line\r")
    output = expect(b"answer.")
    assert b"start: model=" not in output
    assert b"**First**" not in output and b"First" in output
    assert b"bogus" not in output + expect(b"Worked for")
    assert "First line\nsecond line" in server.requests[0]["input"][-1]["content"][0]["text"]
    assert "Delete this" not in json.dumps(server.requests[0])
    send(b"\x1b[200~Next\nquestion\x1b[201~\r")
    expect(b"Second answer.")
    assert server.requests[1]["input"][-1]["content"][0]["text"] == "Next\nquestion"


@pytest.mark.parametrize("interrupt", [False, True])
def test_tui_during_tool(launch, screen, interrupt):
    server, _ = launch
    send, expect = screen
    delay = 30 if interrupt else 1
    first = f"run cmd {{ touch started }}\nrun cmd {{ sleep {delay} }}\nrun cmd {{ touch finished }}"
    server.script = [[fakes.say("Checking."), fakes.call("mlld", 1, source=first, description="Check status"),
                      fakes.call("mlld", 2, source="run cmd { touch unexpected }")], [fakes.say("Redirected.")]]
    send(b"Start.\r")
    expect(b"Checking.")
    expect(b"Check status")
    deadline = time.monotonic() + 5
    while not Path("started").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert Path("started").exists()
    if interrupt:
        send(b"Discard.\r\x03")
        expect(b"Pending messages discarded")
        assert len(server.requests) == 1
    send(b"Explain instead.\r")
    expect(b"Redirected.")
    assert Path("finished").exists() != interrupt
    assert not Path("unexpected").exists()
    assert len(server.requests) == 2
    context = server.requests[1]["input"]
    assert context[-1]["content"][0]["text"] == "Explain instead."
    assert "Discard." not in json.dumps(context)
    assert "Not started" in json.dumps(context)


def test_tui_requires_terminal(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run.py", "--tui"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("Hello\n"))
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2
    assert "use --chat" in capsys.readouterr().err


def test_tui_exit_without_message(launch, tmp_path):
    server, store = launch
    with terminal_client():
        pass
    assert not server.requests
    store.access_token.assert_not_called()
    assert not (tmp_path / ".firmhand-next" / "sessions").exists()


def test_tui_resume_from_tape(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Previous answer.")], [fakes.say("Resumed.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    with terminal_client("--resume", directory.name) as (send, expect):
        send(b"Continue.\r")
        assert b"resumed at turn" not in expect(b"Resumed.")
    assert len(server.requests) == 2
    assert "Previous answer." in json.dumps(server.requests[1]["input"])
    assert server.requests[0]["prompt_cache_key"] == server.requests[1]["prompt_cache_key"]
    assert fakes.meta(directory)["turn"] == 2


def test_tui_history_separate_from_context(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Removed message.")], [fakes.say("Retained message.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    transcript = directory / "transcript.json"
    transcript.write_text('{"items": []}')
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Fresh start."])
    assert run.main() == 0
    transcript.unlink()
    before = history_events(directory)
    meta = fakes.meta(directory)
    with terminal_client("--resume", directory.name) as (send, expect):
        output = expect(b"End of saved history")
        assert b"Removed message." in output and b"Retained message." in output
        assert b"Working context updated" in output and b"<environment>" not in output
        send(b"/export edits.md\r")
        expect(b"edits.md")
        body = Path("edits.md").read_text()
        assert body.index("Removed message.") < body.index("Retained message.")
        assert "Working context updated" in body
        send(b"/context\r")
        current = expect(b"Retained message.")
        assert b"Removed message." not in current
        send(b"\x1b")
        expect(b"Removed message.")
    assert not transcript.exists()
    assert fakes.meta(directory) == meta
    assert history_events(directory) == before
    assert len(server.requests) == 2


def test_tui_context_preview_never_sent(launch, screen, tmp_path):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.say("Initial reply.")], [fakes.say("Resumed.")]]
    send(b"First.\r")
    expect(b"Initial reply.")
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    edited = [{"type": "message", "role": "user", "content": "Replacement."}]
    (directory / "transcript.json").write_text(json.dumps({"items": edited}))
    send(b"/context\r")
    output = expect(b"Replacement.")
    assert b"Pending transcript edit" in output
    assert len(server.requests) == 1
    send(b"Continue.\r")
    expect(b"Resumed.")
    assert len(server.requests) == 2
    assert server.requests[-1]["input"][:-1] == edited
    prompts = [e["payload"]["text"] for e in history_events(directory) if e["type"] == "message"]
    assert len(prompts) == 2 and prompts[-1] == "Continue."


def test_tui_context_does_not_steer(launch, screen):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.call("mlld", 1, description="Wait for input", source="run cmd { sleep 1 }"),
                      fakes.call("mlld", 2, source="run cmd { touch second }")], [fakes.say("Both ran.")]]
    send(b"Start.\r")
    expect(b"Wait for input")
    send(b"/context\r")
    expect(b"closing")
    send(b"/context\r")
    expect(b"Both ran.")
    assert Path("second").exists()
    assert len(server.requests) == 2
    prompts = [item for item in server.requests[-1]["input"] if item.get("role") == "user"]
    assert len(prompts) == 1 and prompts[0]["content"][0]["text"].endswith("Start.\n")


def test_context_never_dumps_tool_or_provider_payloads():
    from spike_tui import context_line

    items = [{"type": "function_call_output", "output": "hidden result"},
             {"type": "reasoning", "encrypted_content": "opaque"},
             {"type": "function_call", "arguments": "hidden source"},
             {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "data:..."}]}]
    assert [context_line(i)[1] for i in items] == ["[result hidden]", "[reasoning hidden]", "[call]", "[image]"]


def test_tui_editor_preferences_and_appearance(launch, tmp_path, monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.key_binding.vi_state import InputMode
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    import spike_tui

    monkeypatch.setenv("FIRMHAND_HOME", str(tmp_path / ".firmhand-next"))
    monkeypatch.setattr(spike_tui.style, "_asked", ["dark"])
    monkeypatch.setattr(spike_tui.tui, "mouse_capture", [True])
    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          spike_tui.Terminal(list) as client):
        editor = client.editor
        keys.send_text("/theme\r")
        wait_until(lambda: client.picker_kind == "/theme", timeout=3)
        keys.send_text("\x1b[B\r")
        wait_until(lambda: client.theme_setting == "dark", timeout=3)
        keys.send_text("/theme light\r")
        wait_until(lambda: client.palette == spike_tui.style.PALETTES["light"], timeout=3)
        keys.send_text("\x1b[?997;1nkeep")
        wait_until(lambda: editor.buffer.text == "keep", timeout=3)
        assert client.renderer.theme == "light"
        keys.send_text("\x03/theme auto\r")
        wait_until(lambda: client.terminal_theme.auto, timeout=3)
        keys.send_text("draft\x1b[?997;1n stays")
        wait_until(lambda: client.renderer.theme == "dark" and editor.buffer.text == "draft stays", timeout=3)
        keys.send_text("\x03/mouse\r")
        wait_until(lambda: not client.app.mouse_support(), timeout=3)
        keys.send_text("/vim\r")
        wait_until(lambda: editor.vim, timeout=3)
        keys.send_text("hello world\x1b")
        wait_until(lambda: client.app.vi_state.input_mode == InputMode.NAVIGATION, timeout=3)
        keys.send_text("0xxA!")
        wait_until(lambda: editor.buffer.text == "llo world!", timeout=3)
        keys.send_text("\x03/thinking\r")
        wait_until(lambda: client.picker_kind == "/thinking", timeout=3)
        keys.send_text("\x1b[B\r")
        wait_until(lambda: client.renderer.thinking == "full", timeout=3)
        assert client.messages.empty()
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        restored = spike_tui.Terminal(list)
        assert restored.editor.vim and not restored.app.mouse_support()
        assert restored.renderer.thinking == "full" and restored.theme_setting == "auto"
        restored._preference("/vim", "off")
        restored._preference("/mouse", "on")
        assert not restored.editor.vim and restored.app.mouse_support()
        restored._preference("/theme", "light")
        restored._preference("/theme", "invalid")
        restored._preference("/thinking", "invalid")
        assert spike_tui.session.load_settings() == {
            "editor_mode": "emacs", "theme": "light", "show_thinking": "full", "mouse": True,
        }
    assert not launch[0].requests


def test_tui_summary_display_live_and_resumed(launch, tmp_path):
    from repl_driver import wait_until

    server, _ = launch
    step = {"type": "reasoning", "id": "extra", "encrypted_content": "opaqueExample",
            "summary": [{"type": "summary_text", "text": "**Overview**\n\nPublic summary."}],
            "content": [{"type": "reasoning_text", "text": "unrelatedPayload"}]}
    server.script = [[step, fakes.say("First answer.")], [step, fakes.say("Another answer.")]]
    with terminal_client() as (send, expect):
        send(b"First.\r")
        assert b"Public summary" not in expect(b"First answer.")
        send(b"/thinking full\r")
        expect(b"Reasoning summaries: full")
        send(b"Second.\r")
        visible = expect(b"Another answer.")
        assert b"Public summary" in visible and b"opaqueExample" not in visible and b"unrelatedPayload" not in visible
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    (directory / "transcript.mld").write_text('bail "untrusted namesake"')
    before = history_events(directory)
    with terminal_client("--resume", directory.name) as (send, expect):
        visible = expect(b"End of saved history")
        assert b"Public summary" in visible and b"unrelatedPayload" not in visible and b"opaqueExample" not in visible
        send(b"/export answers.md\r")
        expect(b"answers.m")
        output = Path("answers.md")
        wait_until(lambda: output.exists() and "Another answer." in output.read_text(), timeout=5)
        assert "Public summary" not in output.read_text()
        send(b"/thinking off\r")
        expect(b": off")
        settings = tmp_path / ".firmhand-next" / "config.json"
        wait_until(lambda: json.loads(settings.read_text())["show_thinking"] == "off", timeout=3)
    with terminal_client("--resume", directory.name) as (_, expect):
        assert b"Public summary" not in expect(b"End of saved history")
    assert history_events(directory) == before
    assert len(server.requests) == 2 and all(r["reasoning"]["summary"] == "auto" for r in server.requests)
    assert "/thinking" not in json.dumps(server.requests)


def test_display_summary_fields_only(provider_call):
    output = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Public"}, {"text": "other"}]},
        {"type": "reasoning", "encrypted_content": "opaque"},
        {"role": "assistant", "type": "message", "vendor": {"anthropic": {"type": "thinking", "thinking": "Claude",
                                                                         "signature": "signed"}}},
        {"role": "assistant", "type": "message", "vendor": {"anthropic": {"type": "redacted_thinking",
                                                                         "data": "opaque"}}},
        {"role": "assistant", "type": "message", "vendor": {"reasoning_content": "Chat"}},
        {"role": "assistant", "type": "message", "vendor": {"reasoning_details": [
            {"type": "reasoning.encrypted", "data": "opaque"}, {"type": "reasoning.summary", "summary": "Gateway"}]}},
        {"type": "function_call", "vendor": {"reasoning": "tool metadata"}},
    ]
    summaries = provider_call("summaries", module="./transcript.mld", output=output)
    assert summaries == ["Public", "Claude", "Chat", "Gateway"]


def test_tui_local_commands_before_first_message(launch, tmp_path):
    server, _ = launch
    with terminal_client() as (send, expect):
        send(b"/status\r")
        expect(b"ChatGPT subscription")
        expect(b"not started")
        send(b"/usage\r")
        expect(b"0 model calls")
        send(b"/help\r")
        expect(b"/export")
        expect(b"/provider")
        send(b"/copy\r")
        expect(b"No reply to copy")
        send(b"/export\r")
        expect(b"before exporting")
    assert not server.requests
    assert not list((tmp_path / ".firmhand-next" / "sessions").glob("*"))


def test_tui_export_and_copy_from_tape(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("First reply.")], [fakes.say("Second.\n```py\nfirst()\n```\n```sh\nsecond\n```")]]
    setup = "from firmhand import tui; tui.copy_to_clipboard = lambda text, out: Path('copied').write_text(text)"
    with terminal_client(setup=setup) as (send, expect):
        send(b"Initial question\r")
        expect(b"First reply.")
        send(b"/copy\r")
        expect(b"Copied last reply")
        assert Path("copied").read_text() == "First reply."
        send(b"/export my session.md\r")
        expect(b"Saved my session.md")
        text = Path("my session.md").read_text()
        assert "Initial question" in text and "First reply." in text and "<environment>" not in text
        send(b"Follow up\r")
        expect(b"Second.")
        send(b"/export my session.md\r")
        expect(b"/export PATH")
        assert Path("my session.md").read_text() == text
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    before = history_events(directory)
    with terminal_client("--resume", directory.name, setup=setup) as (send, expect):
        expect(b"End of saved history")
        send(b"/usage\r")
        expect(b"2 model calls")
        send(b"/copy code\r")
        expect(b"Copy which code block?")
        send(b"\x1b[B\r")
        expect(b"Copied code block")
        assert Path("copied").read_text() == "second"
        send(b"/copy 2\r")
        expect(b"reply 2 from the end")
        assert Path("copied").read_text() == "First reply."
        send(b"/export\r")
        expect(b".html")
    page = Path(f"firmhand-{directory.name}.html").read_text()
    assert all(term in page for term in ("Initial question", "First reply.", "Follow up", "Second."))
    assert "&lt;environment&gt;" not in page
    assert history_events(directory) == before and not (directory / "transcript.json").exists()
    assert len(server.requests) == 2


def test_tui_shell_sharing_and_privacy(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("First answer.")], [fakes.say("Blueberry.")]]
    Path("local-file").write_text("onlyOnScreen")
    with terminal_client() as (send, expect):
        send(b"!printf sharedOne; exit 7\r")
        expect(b"The model will see this output")
        send(b"!!cat local-file\r")
        expect(b"onlyOnScreen")
        assert not server.requests
        send(b"First prompt.\r")
        expect(b"First answer.")
        send(b"!printf shared%s Two\r")
        expect(b"sharedTwo")
        expect(b"The model will see this output")
        assert len(server.requests) == 1
        send(b"Second prompt.\r")
        expect(b"Blueberry.")
    assert len(server.requests) == 2
    users = [item["content"][0]["text"] for item in server.requests[-1]["input"] if item.get("role") == "user"]
    assert len(users) == 4
    assert users[0].endswith("$ printf sharedOne; exit 7\nsharedOne\n[exit 7]")
    assert users[1].strip() == "First prompt."
    assert users[2].endswith("$ printf shared%s Two\nsharedTwo\n[exit 0]")
    assert users[3] == "Second prompt."
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    assert [e["payload"]["text"] for e in history_events(directory) if e["type"] == "message"] == users
    assert run.session.info(directory)["title"] == "First prompt."
    (directory / "transcript.json").unlink()
    restored = replay_screen(directory)
    assert [row["text"] for row in restored["timeline"] if row["kind"] == "user"] == users
    for marker in ("onlyOnScreen", "cat local-file"):
        assert marker not in json.dumps(server.requests)
        assert not any(marker.encode() in f.read_bytes() for f in directory.rglob("*") if f.is_file())


def test_tui_shell_private_recall_and_literal_steering(launch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    import spike_tui

    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          spike_tui.Terminal(list) as client):
        keys.send_text("!!echo localOnly\r")
        wait_until(lambda: client.renderer.last_output and not client.shell, timeout=5)
        assert not client.editor.buffer.history.get_strings() and client.messages.empty()
        keys.send_text("Start\r")
        wait_until(lambda: not client.messages.empty(), timeout=3)
        assert client.prompt() == run.Message("Start")
        keys.send_text(" !touch unintended\r")
        wait_until(lambda: bool(client.queued), timeout=3)
        keys.send_text("\x1b[A")
        wait_until(lambda: not client.queued, timeout=3)
        assert client.editor.buffer.text == " !touch unintended"
        keys.send_text("\r")
        wait_until(lambda: bool(client.queued), timeout=3)
        assert client.steering() == [run.Message("!touch unintended")]
        assert not Path("unintended").exists()


def test_tui_shell_cancel_and_literal_recall(launch, screen):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.say("Literal answer.")], [fakes.say("Repeated answer.")]]
    send(b"!printf partial; sleep 20; touch leaked\r")
    expect(b"partial")
    send(b"\x03")
    expect(b"Shell stopped")
    send(b" !touch literal\r")
    expect(b"Literal answer.")
    send(b"\x1b[A\r")
    expect(b"Repeated answer.")
    assert not Path("literal").exists() and not Path("leaked").exists()
    assert len(server.requests) == 2 and "partial" not in json.dumps(server.requests)
    assert server.requests[-1]["input"][-1]["content"][0]["text"] == "!touch literal"


@pytest.mark.parametrize("private", [False, True])
def test_tui_shell_during_batch(launch, screen, private):
    server, _ = launch
    send, expect = screen
    first = "run cmd { touch running }\nrun cmd { sleep 2 }\nrun cmd { touch finished }"
    server.script = [[fakes.call("mlld", 1, description="First script", source=first),
                      fakes.call("mlld", 2, source="run cmd { touch second }")], [fakes.say("Batch complete.")]]
    send(b"Run both.\r")
    expect(b"First script")
    from repl_driver import wait_until
    wait_until(lambda: Path("running").exists(), what="the running workspace script")
    send((b"!!" if private else b"!") + b"printf boundary%s Result\r")
    expect(b"boundaryResult")
    expect(b"Batch complete.")
    assert Path("finished").exists() and Path("second").exists() == private
    assert len(server.requests) == 2
    body = json.dumps(server.requests[-1]["input"])
    assert ("Not started" in body) != private
    assert ("boundaryResult" in body) != private


def test_tui_shell_cancel_keeps_model_running(launch, screen):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.call("mlld", 1, description="Original script", source="run cmd { sleep 2 }"),
                      fakes.call("mlld", 2, source="run cmd { touch second }")], [fakes.say("Finished normally.")]]
    send(b"Run both.\r")
    expect(b"Original script")
    send(b"!printf live%s Tail; sleep 30\r")
    expect(b"liveTail")
    send(b"\x1b")
    expect(b"Shell stopped")
    expect(b"Finished normally.")
    assert Path("second").exists() and len(server.requests) == 2
    assert "liveTail" not in json.dumps(server.requests)


def test_tui_info_commands_do_not_steer(launch, screen):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.call("mlld", 1, description="Holding the batch", source="run cmd { sleep 2 }"),
                      fakes.call("mlld", 2, source="run cmd { touch ran }")], [fakes.say("Completed both.")]]
    send(b"Go.\r")
    expect(b"Holding the batch")
    send(b"/export busy.md\r")
    expect(b"Export between prompts")
    send(b"/theme light\r/mouse off\r/thinking full\r/vim on\r")
    expect(b"Vim keys: on")
    send(b"/status\r/usage\r/copy\r/help\r")
    expect(b"Completed both.")
    assert not Path("busy.md").exists() and Path("ran").exists()
    assert len(server.requests) == 2
    users = [item for item in server.requests[-1]["input"] if item.get("role") == "user"]
    assert len(users) == 1 and users[0]["content"][0]["text"].endswith("Go.\n")


def test_tui_toggle_live_and_resumed_tools(launch, tmp_path):
    server, _ = launch
    Path("first").write_text("firstValue")
    Path("second").write_text("secondValue")
    first = "run cmd { sleep 1 }\nrun cmd { cat first }"
    second = "run cmd { cat second }"
    server.script = [[fakes.call("mlld", 1, description="Read first file", source=first),
                      fakes.call("mlld", 2, description="Read second file", source=second)], [fakes.say("Both read.")]]
    with terminal_client() as (send, expect):
        send(b"Read both.\r")
        assert b"cat first" not in expect(b"Read first file")
        send(b"\x0f")
        expect(b"cat first")
        expect(b"firstValue")
        expect(b"Read second file")
        collapsed = expect(b"Both read.")
        assert b"secondValue" not in collapsed and b"cat second" not in collapsed
        send(b"\x0f")
        expect(b"secondValue")
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    before = history_events(directory)
    Path("first").unlink()
    Path("second").unlink()
    (directory / "transcript.json").unlink()
    with terminal_client("--resume", directory.name) as (send, expect):
        collapsed = expect(b"End of saved history")
        assert b"firstValue" not in collapsed and b"cat first" not in collapsed
        assert b"secondValue" not in collapsed and b"cat second" not in collapsed
        send(b"/tool 1\r")
        expect(b"cat first")
        expect(b"firstValue")
        send(b"/tool 99\r")
        expect(b"Choose /tool")
        send(b"/tool 2\r")
        expect(b"secondValue")
    assert len(server.requests) == 2
    assert history_events(directory) == before


def test_tui_protected_result_never_expands(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, description="Protected script", source="show 42")], [fakes.say("OK.")]]
    setup = """
def tool(self, args, number):
    self.tool_security = {"labels": [".secret"]}
    return "protectedValue"
run.Spike.tool_mlld = tool
"""
    with terminal_client(setup=setup) as (send, expect):
        send(b"Start.\r")
        assert b"protectedValue" not in expect(b"OK.")
        send(b"\x0f")
        output = expect(b"withheld: secret")
        assert b"protectedValue" not in output and b"show 42" in output
        send(b"/export protected.md\r")
        expect(b"protected.md")
        body = Path("protected.md").read_text()
        assert "show 42" in body and "[withheld: secret]" in body and "protectedValue" not in body
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    with terminal_client("--resume", directory.name) as (send, expect):
        assert b"protectedValue" not in expect(b"End of saved history")
        send(b"/tool 1\r")
        assert b"protectedValue" not in expect(b"withheld: secret")
        send(b"/export protected.html\r")
        expect(b"protected.html")
        page = Path("protected.html").read_text()
        assert "show 42" in page and "[withheld: secret]" in page and "protectedValue" not in page
    assert len(server.requests) == 2


def test_tool_entry_collapses_after_resize(monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    import spike_tui

    monkeypatch.setattr(spike_tui.style, "detect", lambda *args: "dark")
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        screen = spike_tui.Terminal(list)

        def visible():
            return "\n".join(screen.log.plain(i) for i in range(len(screen.log.lines)))

        screen.event("script", {"id": "first", "title": "Check status", "source": "show 123"})
        screen.event("outcome", {"id": "first", "failed": True, "output": "[red]error\x1b]52;c;bogus\x07"})
        screen.event("script", {"id": "second", "title": "Try again", "source": "show 456"})
        assert "Check status" in visible() and "failed" in visible()
        assert "show 123" not in visible() and "error" not in visible()
        screen._toggle_tool("1")
        screen.scrollback.reflow(35)
        assert "show 123" in visible() and "[red]error" in visible()
        assert "bogus" not in visible() and "show 456" not in visible()
        screen._toggle_tool("1")
        screen.scrollback.reflow(90)
        assert "show 123" not in visible() and "error" not in visible()
        assert "failed" in visible() and "Try again" in visible()


def test_tui_new_and_switch_sessions(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say(answer)] for answer in ("Apricot response.", "Berry response.", "Back again.")]
    with terminal_client() as (send, expect):
        send(b"/sessions\r")
        expect(b"No saved sessions")
        send(b"First subject.\r")
        expect(b"Apricot response.")
        send(b"/new\r")
        expect(b"Firmhand")
        send(b"\x1b[ASecond subject.\r")
        expect(b"Berry response.")
        send(b"/sessions\r")
        expect(b"Workspace sessions")
        expect(b"current")
        send(b"\x1b[B\r")
        expect(b"Apricot response.")
        expect(b"End of saved history")
        send(b"Continue.\r")
        expect(b"Back again.")
    assert len(server.requests) == 3
    first, second, resumed = server.requests
    assert first["prompt_cache_key"] == resumed["prompt_cache_key"] != second["prompt_cache_key"]
    assert "First subject." not in json.dumps(second["input"])
    assert "Berry response." not in json.dumps(resumed["input"])
    assert sorted(fakes.meta(d)["turn"] for d in (tmp_path / ".firmhand-next" / "sessions").iterdir()) == [1, 2]


def test_tui_fork_turn(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say(answer)] for answer in ("First response.", "Second response.", "Branch response.")]
    root = tmp_path / ".firmhand-next" / "sessions"
    with terminal_client() as (send, expect):
        send(b"/fork\r")
        expect(b"No completed turn")
        send(b"Start.\r")
        expect(b"First response.")
        send(b"Continue.\r")
        expect(b"Second response.")
        parent, = root.iterdir()
        send(b"/fork 3\r")
        # The renderer can leave the existing space between the two fragments in place.
        expect(b"Choose /fork 1")
        expect(b"through /fork 2")
        send(b"/fork 1\r")
        expect(b"End of saved history")
        send(b"New direction.\r")
        expect(b"Branch response.")
    child, = set(root.iterdir()) - {parent}
    assert len(server.requests) == 3
    assert "First response." in json.dumps(server.requests[-1]["input"])
    assert "Second response." not in json.dumps(server.requests[-1]["input"])
    assert "New direction." not in json.dumps(fakes.transcript(parent))
    assert fakes.meta(child)["turn"] == fakes.meta(parent)["turn"] == 2


def test_tui_picker_cancel_and_fork_latest(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Saved answer.")]]
    assert run.main() == 0
    root = tmp_path / ".firmhand-next" / "sessions"
    parent, = root.iterdir()
    with terminal_client() as (send, expect):
        send(b"/sessions\r")
        expect(b"Workspace sessions")
        send(b"\x1b")
        expect(b"Firmhand")
        send(b"/sessions\r")
        expect(b"Workspace sessions")
        send(b"\r")
        expect(b"End of saved history")
        send(b"/fork\r")
        expect(b"End of saved history")
    child, = set(root.iterdir()) - {parent}
    assert fakes.transcript(parent) == fakes.transcript(child)
    assert len(server.requests) == 1


def test_tui_navigation_never_steers(launch, screen):
    server, _ = launch
    send, expect = screen
    server.script = [[fakes.call("mlld", 1, description="First script", source="run cmd { sleep 1 }"),
                      fakes.call("mlld", 2, source="run cmd { touch last }")], [fakes.say("Batch finished.")]]
    send(b"Start.\r")
    expect(b"First script")
    send(b"/fork\r/new\r/sessions\r/rename Not now\r/model other\r/effort high\r/provider anthropic\r")
    expect(b"Switch sessions between prompts.")
    expect(b"Switch models between prompts.")
    expect(b"Batch finished.")
    assert Path("last").exists()
    assert len(server.requests) == 2
    assert len([item for item in server.requests[-1]["input"] if item.get("role") == "user"]) == 1


def test_tui_switch_drops_account_override(launch, tmp_path):
    server, store = launch
    server.script = [[fakes.say("Original account.")]]
    store.load.return_value = {"active": "different"}
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    setup = """
import time
main = run.main
original = run.run_session
def delayed(args, *rest):
    if not args.resume:
        time.sleep(0.4)
    return original(args, *rest)
run.run_session = delayed
def blocked():
    try:
        return main()
    except run.Stop as exc:
        assert 'account has changed' in str(exc)
        print('Switch blocked.', flush=True)
        return 0
run.main = blocked
"""
    with terminal_client("--resume", directory.name, "--allow-account-change", setup=setup) as (send, expect):
        expect(b"End of saved history")
        send(b"/new\r")
        expect(b"Firmhand")
        send(b"/sessions\r")
        expect(b"Workspace sessions")
        send(b"\r")
        expect(b"Switch blocked.")
    assert len(server.requests) == 1


def test_session_title_from_first_prompt(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("First answer.")], [fakes.say("Second answer.")]]
    first = "Explain the function that reads the settings and initializes the service for our environment"
    monkeypatch.setattr(sys, "argv", ["run.py", "-p", first + "\nSecond line."])
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    title = json.loads((directory / "session.json").read_text())["title"]
    assert title == first.rsplit(" ", 2)[0] + "…" and len(title) <= 80
    monkeypatch.setattr(sys, "argv", ["run.py", "--resume", directory.name, "-p", "Follow up."])
    assert run.main() == 0
    assert json.loads((directory / "session.json").read_text())["title"] == title
    assert "Second line." in json.dumps(server.requests[-1])
    assert len(server.requests) == 2


def test_tui_rename_is_local_and_fork_is_independent(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Ready to review.")], [fakes.say("Review complete.")]]
    root = tmp_path / ".firmhand-next" / "sessions"
    with terminal_client() as (send, expect):
        send(b"/rename Not yet\r")
        expect(b"Send a message before naming")
        send(b"Review this project.\r")
        expect(b"Ready to review.")
        parent, = root.iterdir()
        send(b"/rename\r")
        expect(b"Use /rename TITLE.")
        send(b"/rename Project   review\r")
        expect(b"Renamed: Project review")
        send(b"Continue.\r")
        expect(b"Review complete.")
    before = history_events(parent)
    with terminal_client("--resume", parent.name) as (send, expect):
        expect(b"End of saved history")
        send(b"/sessions\r")
        expect(b"Workspace sessions")
        expect(b"Project review")
        send(b"\r")
        expect(b"End of saved history")
        send(b"/fork\r")
        expect(b"End of saved history")
        child, = set(root.iterdir()) - {parent}
        assert json.loads((child / "session.json").read_text())["title"] == "Project review (branch)"
        send(b"/rename Separate work\r")
        expect(b"Renamed: Separate work")
    assert json.loads((parent / "session.json").read_text())["title"] == "Project review"
    assert json.loads((child / "session.json").read_text())["title"] == "Separate work"
    assert history_events(parent) == before
    assert len(server.requests) == 2
    assert "Project review" not in json.dumps([before, server.requests])
    assert "/rename" not in json.dumps([before, server.requests])


@pytest.mark.parametrize("key,cap", [("max_turns", 1), ("max_cost_usd", 0.001)])
def test_session_budget_stops_followup(launch, tmp_path, key, cap, capsys):
    server, _ = launch
    server.script = [[fakes.say("First.")], [fakes.call("mlld", 1, source='show "retained-result"')],
                     [fakes.say("Later.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next" / "sessions").iterdir()
    path = directory / "config.json"
    cfg = json.loads(path.read_text())
    # The first reply is already priced. Allow exactly one more before hitting the session cost cap.
    cfg[key] = cap + (fakes.meta(directory)["cost_usd"] if key == "max_cost_usd" else 0)
    cfg["pricing_per_token"] = {"input": 0.01, "cached_input": 0.01, "output": 0.01}
    path.write_text(json.dumps(cfg))
    args = ["--resume", directory.name, "-p", "Continue"]
    assert run.main(args) == 1
    assert key in capsys.readouterr().err
    assert len(server.requests) == 2
    assert fakes.meta(directory)["turn"] == 2
    if key == "max_cost_usd":
        assert run.main(args) == 1
        assert len(server.requests) == 2
        cfg[key] = None
        path.write_text(json.dumps(cfg))
    assert run.main(args) == 0
    assert len(server.requests) == 3
    outputs = [item["output"] for item in server.requests[-1]["input"] if item.get("type") == "function_call_output"]
    assert len(outputs) == 1 and "retained-result" in outputs[0]


def test_post_turn_per_message_not_per_tool_or_driver(launch, tmp_path, monkeypatch):
    server, _ = launch
    home = tmp_path / ".firmhand-next"
    home.mkdir()
    hooks = {"post_turn": "cat >> events.jsonl; exit 1"}
    (home / "config.json").write_text(json.dumps({"hooks": hooks}))
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("OK")], [fakes.say("Done")]]
    assert chat(monkeypatch, "Hello\nFollow up\n") == 0
    directory, = (home / "sessions").iterdir()
    server.script.extend([[fakes.say("Headless")], [fakes.call("mlld", 2, source="show 2")]])
    assert run.main(["--resume", directory.name, "-p", "Hello"]) == 0
    monkeypatch.setattr(run.Spike, "tool_mlld", Mock(side_effect=KeyboardInterrupt))
    assert run.main(["--resume", directory.name, "-p", "Hello"]) == 130
    events = [json.loads(line) for line in Path("events.jsonl").read_text().splitlines()]
    assert [e["status"] for e in events] == ["replied", "replied", "done", "interrupted"]
    assert all(e["event"] == "post_turn" and e["session"] == directory.name for e in events)
    assert all(e["cwd"] == str(Path.cwd()) and e["elapsed_s"] >= 0 for e in events)


@pytest.mark.parametrize("trusted", [True, False])
def test_project_trust_precedes_first_prompt(launch, tmp_path, trusted, capsys):
    server, _ = launch
    cwd = Path.cwd()
    (cwd / "AGENTS.md").write_text("project-notice")
    skill = cwd / ".agents/skills/sample"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: project-skill\n---\nRead me.")
    server.script = [[fakes.say("Received.")] for _ in range(3)]
    assert run.main() == 0
    assert "not trusted" in capsys.readouterr().err
    with terminal_client(ready=b"Do you trust") as (send, expect):
        send(b"\r" if trusted else b"no\r")
        expect(b"? for shortcuts")
        send(b"Hello\r")
        expect(b"Received.")
    assert run.session.trust(cwd) is trusted
    assert run.main() == 0
    assert len(server.requests) == 3
    for request, include in zip(server.requests, [False, trusted, trusted]):
        body = json.dumps(request["input"])
        assert ("project-notice" in body) == ("project-skill" in body) == include


def test_cancel_project_trust_before_session(launch, tmp_path):
    server, _ = launch
    Path("CLAUDE.md").write_text("project instructions")
    with terminal_client(ready=b"Do you trust", exits=True) as (send, expect):
        send(b"\x1b")
    assert not server.requests and not (tmp_path / ".firmhand-next/sessions").exists()


def test_check_probes_model_authorship_offline(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    assert run.main(["--check"]) == 0
    assert "mlld available" in capsys.readouterr().out
    assert not list(Path.cwd().iterdir())
    assert not (tmp_path / ".firmhand-next/sessions").exists()
    monkeypatch.setenv("FIRMHAND_MLLD_BIN", shutil.which("false"))
    with pytest.raises(run.Stop, match="mlld serve live"):
        run.main(["--check"])
    assert not server.requests
    store.access_token.assert_not_called()


def test_check_rejects_older_live_protocol(monkeypatch):
    request = Mock()
    request.return_value.wait.return_value = {"error": {"code": "INVALID_REQUEST"}}
    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", request)
    with pytest.raises(run.Stop, match="host_session.author"):
        run.check_mlld("mlld")
    assert request.call_args.kwargs["host_session"]["author"] == "model"


def test_tui_local_project_commands_and_quit(launch, tmp_path):
    server, _ = launch
    home = tmp_path / ".firmhand-next"
    skill = home / "skills/demo"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Sample project skill\n---\nBody")
    servers = {"local-fixture": {"command": "should-not-start"}}
    (home / "config.json").write_text(json.dumps({"mcp_servers": servers}))
    with terminal_client(exits=True) as (send, expect):
        send(b"/skills\r")
        expect(b"Sample project skill")
        send(b"/mcp\r")
        assert b"should-not-start" not in expect(b"local-fixture")
        send(b"/resume\r")
        expect(b"No saved sessions")
        send(b"/context wrong\r")
        expect(b"without arguments")
        send(b"\x15/typo private\r")
        expect(b"Unknown command")
        send(b"\x15/quit\r")
    assert not server.requests and not (home / "sessions").exists()


def test_tui_unsupported_commands_dont_steer(launch, screen):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, description="Wait briefly", source="run cmd { sleep 2 }"),
                      fakes.call("mlld", 2, description="Next script", source="show 1")], [fakes.say("Completed.")]]
    send, expect = screen
    send(b"Run.\r")
    expect(b"Wait briefly")
    send(b"/diff secret-argument\r")
    expect(b"Unknown command")
    send(b"\x15/skills\r")
    expect(b"No skills")
    expect(b"Next script")
    expect(b"Completed.")
    assert "secret-argument" not in json.dumps(server.requests)


def test_sessions_command_uses_next_for_list_export_and_rm(launch, tmp_path, monkeypatch, capsys):
    from firmhand_next import run as installed

    server, store = launch
    server.script = [[fakes.say("First response.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand-next/sessions").iterdir()
    (directory / "transcript.json").unlink()
    original = tmp_path / "original"
    other = original / "sessions" / directory.name
    other.mkdir(parents=True)
    (other / "marker").write_text("original")
    monkeypatch.setenv("FIRMHAND_HOME", str(original))
    store.reset_mock()
    capsys.readouterr()

    def sessions(*args):
        monkeypatch.setattr(sys, "argv", ["firmhand", "sessions", *args])
        assert installed.console() == 0
        assert os.environ["FIRMHAND_HOME"] == str(original)
        return capsys.readouterr().out

    assert directory.name in sessions()
    monkeypatch.chdir(tmp_path)
    assert directory.name not in sessions("list")
    assert directory.name in sessions("--all")
    assert "First response." in sessions("export", directory.name[:-1])
    sessions("export", directory.name, "-o", "export.html")
    assert "First response." in Path("export.html").read_text()
    sessions("rm", directory.name, "-y")
    assert not directory.exists() and (other / "marker").read_text() == "original"
    assert len(server.requests) == 1
    store.access_token.assert_not_called()
