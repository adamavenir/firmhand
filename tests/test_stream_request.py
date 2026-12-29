"""Compare private mlld request planning with the legacy wire contract, using local providers only."""
import copy
import json

import pytest

import fakes
from fake_providers import FakeAnthropic, FakeChat, text, thinking, tool_use
from fakes import FakeResponses, call, make_session, say
from firmhand import copilot_bridge
from firmhand.runtime import copilot, providers
from firmhand.runtime.agent import Cancelled
from firmhand.host import stream as adapter
from firmhand.host.history import History, HistoryError
from firmhand.host.stream import StreamingClient
from firmhand.runtime.calltrace import mark_cache_points


def responses(tmp_path, url):
    root = make_session(tmp_path, url, auth="none", model="gw-test", accounts={"gw-": "team-a"},
                        reasoning_summary="auto", service_tier="priority", max_output_tokens="600",
                        stream=False, parallel_tool_calls=False)
    client = StreamingClient(root)
    client.start()
    client.before_submit()
    client.items = [
        {"type": "reasoning", "id": "unfinished", "summary": []},
        {"type": "reasoning", "id": "finished", "summary": [], "encrypted_content": "opaque"},
        dict(say("hello"), vendor={"extension": True}),
        call("mlld", 1, source='show "ok"'),
        {"type": "function_call_output", "call_id": "call_mlld_1", "output": "ok"},
    ]
    return client


@pytest.mark.parametrize("plan", [False, True])
def test_responses_request_matches_stateless_replay_without_mutation(tmp_path, plan):
    client = responses(tmp_path, "https://example.invalid")
    client.cfg.update(prompt_cache_key=not plan, reasoning_effort=None)
    before = copy.deepcopy(client.items)
    request, _ = client.provider_request("chatgpt" if plan else "none")
    assert request["instructions"] == client.prompt and request["store"] is False
    assert request["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert request["service_tier"] == "priority" and request["parallel_tool_calls"] is False
    assert request.get("max_output_tokens") == (None if plan else 600)
    assert request.get("prompt_cache_key") == (None if plan else client.meta["session_id"])
    assert request["input"][1]["vendor"] == {"extension": True}
    assert request["model"] == "gw/test@team-a"
    assert request["stream"] is plan
    assert len(request["input"]) == 4 and not any("id" in it for it in request["input"])
    assert client.items == before


def test_streaming_http_uses_mlld_for_the_traced_request(tmp_path, monkeypatch):
    srv = FakeResponses([[say("done")]])
    try:
        client = responses(tmp_path, srv.url)
        expected, _ = client.provider_request("none")
        traced = []
        monkeypatch.setattr(client, "sending", lambda body, key: traced.append((body, key)))
        assert client.run_turn() == ("replied", "done")
        assert traced == [(expected, "input")]
        assert srv.requests == [expected]
        assert type(srv.requests[0]["max_output_tokens"]) is int
    finally:
        srv.close()


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
def test_native_http_never_round_trips_through_python_wire_adapters(tmp_path, monkeypatch, provider):
    server = {
        providers.RESPONSES: lambda: FakeResponses([[say("done")]]),
        providers.CHAT: lambda: FakeChat([("error", 400, {"error": {"message": "unsupported stream_options"}}),
                                          ("json", {"content": "done"})]),
        providers.ANTHROPIC: lambda: FakeAnthropic([[text("done")]]),
    }[provider]()
    try:
        monkeypatch.setenv("FH_TEST_PROVIDER", "fake")
        root = make_session(tmp_path, server.url, provider=provider, model="test", api_key_env="FH_TEST_PROVIDER",
                            stream=provider != providers.RESPONSES)
        client = StreamingClient(root)
        client.start()

        def legacy(*args, **kwargs):
            pytest.fail("HTTP provider left the native request lifecycle")

        pure = History.pure

        def no_digest_rpc(self, module, function, **args):
            if function == "streamDigest":
                pytest.fail("started a separate planner after the native HTTP reply")
            return pure(self, module, function, **args)

        monkeypatch.setattr(History, "pure", no_digest_rpc)
        monkeypatch.setattr(client, "provider_request", legacy)
        monkeypatch.setattr(providers.Anthropic, "_sdk_stream", legacy)
        monkeypatch.setattr(providers.Anthropic, "usage", legacy)
        traced = []
        monkeypatch.setattr(client, "sending", lambda body, *args: traced.append(body))
        assert client.submit("hello") == ("replied", "done")
        assert len(traced) == len(server.requests) == (2 if provider == providers.CHAT else 1)
        if provider != providers.ANTHROPIC:
            assert traced == server.requests
        if provider == providers.CHAT:
            assert client._no_stream_options and "stream_options" not in traced[1]
    finally:
        server.close()


@pytest.mark.parametrize("stream", [True, False])
def test_native_digest_is_bound_to_this_response_not_provider_extensions(tmp_path, monkeypatch, stream):
    server = FakeResponses([[call("mlld", 1, source="show 1")], [say("partial")], [say("done")]])
    details = {"reason": "max_output_tokens", "note": "two: words, café"}
    send_json, send_sse = fakes.send_json, fakes.send_sse

    def extend(reply):
        reply["plan"] = reply["digest"] = {"disposition": "empty"}
        if len(server.requests) == 2:
            reply.update(status="incomplete", incomplete_details=details)

    def buffered(handler, status, reply):
        extend(reply)
        send_json(handler, status, reply)

    def events(handler, frames):
        frames = list(frames)
        reply = frames[-1]["response"]
        extend(reply)
        frames[-1]["type"] = "response." + reply["status"]
        send_sse(handler, frames)

    monkeypatch.setattr(fakes, "send_json", buffered)
    monkeypatch.setattr(fakes, "send_sse", events)
    try:
        root = make_session(tmp_path, server.url, auth="none", stream=stream, keep_reasoning_items=False)
        client = StreamingClient(root)
        client.start()
        ran = []
        client.execute_script = lambda args, k, *a, **kw: ran.append(args["source"]) or "ok"
        assert client.submit("hello") == ("replied", "done")
        assert ran == ["show 1"] and len(server.requests) == 3
        history = server.requests[-1]["input"]
        assert not any(i.get("type") == "reasoning" for i in history)
        notice = "[harness] the model response was cut off: " + json.dumps(details)
        assert client.provider.note(notice) in history
        assert "partial" in str(history) and "call_mlld_1" in str(history)
    finally:
        server.close()


def test_missing_http_plan_stops_before_dispatch(tmp_path, monkeypatch):
    server = FakeResponses([[call("mlld", 1, source="show 1")]])
    execute = adapter.Exchange.execute

    def drop_plan(exchange, *args, **kwargs):
        frame = execute(exchange, *args, **kwargs)
        if exchange.interface == adapter.DISPLAY:
            result = json.loads(frame["result"]["output"])
            result["reply"]["plan"] = result.pop("plan")
            frame["result"]["output"] = json.dumps(result)
        return frame

    monkeypatch.setattr(adapter.Exchange, "execute", drop_plan)
    try:
        client = StreamingClient(make_session(tmp_path, server.url, auth="none"))
        client.start()
        client.execute_script = lambda *a, **kw: pytest.fail("ran a tool without an adapter plan")
        with pytest.raises(HistoryError, match="Missing native response plan"):
            client.submit("hello")
        assert len(server.requests) == 1 and not client.meta["model_calls"]
    finally:
        server.close()


def test_nested_http_refusal_vetoes_an_earlier_call(tmp_path):
    refused = dict(say(""), content=[{"type": "refusal", "refusal": "declined"}])
    server = FakeResponses([[call("mlld", 1, source="show 1"), refused]])
    try:
        client = StreamingClient(make_session(tmp_path, server.url, auth="none"))
        client.start()
        client.execute_script = lambda *a, **kw: pytest.fail("ran a refused tool")
        assert client.submit("hello")[0] == "stopped_refusal"
        assert len(server.requests) == client.meta["model_calls"] == 1
        assert "call_mlld_1" not in str(client.items)
    finally:
        server.close()


def test_http_deployment_mismatch_aborts_before_post(tmp_path, monkeypatch):
    server = FakeResponses([])
    try:
        client = responses(tmp_path, server.url)
        original = client.request_inputs

        def misroute(kind):
            cfg, items = original(kind)
            return dict(cfg, accounts={"gw-": "team-b"}), items

        monkeypatch.setattr(client, "request_inputs", misroute)
        with pytest.raises(HistoryError, match="destination"):
            client.run_turn()
        assert not server.requests
    finally:
        server.close()


def test_mismatched_request_route_stops_before_send(tmp_path, monkeypatch):
    client = responses(tmp_path, "https://example.invalid")
    monkeypatch.setattr(History, "pure", lambda *args, **kwargs: {"model": "gw/test@team-b"})
    with pytest.raises(HistoryError, match="destination"):
        client.provider_request("none")


@pytest.mark.parametrize("hostname,model,reasoning", [
    ("example.invalid", None, "auto"),
    ("example.invalid", "local", "off"),
    ("example.invalid", "gw-gpt-6", "auto"),
    ("api.deepseek.com", "deepseek-v4", "auto"),
    ("openrouter.ai", "anthropic/claude-opus-5", "auto"),
    ("api.mistral.ai", "mistral-large-4", "auto"),
    ("generativelanguage.googleapis.com", "gemini-3", "on"),
])
def test_chat_request_preserves_native_parts_and_provider_fields(tmp_path, hostname, model, reasoning):
    root = make_session(tmp_path, f"https://{hostname}", provider="openai-chat", auth="none", model=model,
                        send_reasoning=reasoning, reasoning_effort="high", accounts={"gw-": "team-a"},
                        max_output_tokens=123, request_extra={"temperature": 0.2, "nested": {"empty": []}})
    client = StreamingClient(root)
    client.start()
    ids = ["call_123456789-1", "call_123456789-2"]
    calls = [{"id": name, "type": "function", "function": {"name": "mlld", "arguments": "{}"},
              "extra_content": {"google": {"thought_signature": "opaque"}}} for name in ids]
    client.items = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": None, "reasoning_details": [{"index": 0, "signature": "signed"}]},
        {"role": "assistant", "content": None, "tool_calls": calls, "reasoning": "earlier"},
        *({"role": "tool", "tool_call_id": name, "content": [{"type": "output_text", "text": name}]} for name in ids),
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "input_text", "text": "inspect"},
                                     {"type": "image_url", "image_url": {"image_url": "data:image/png;base64,YQ==",
                                                                         "detail": "low"}},
                                     {"type": "image", "source": {"type": "url", "url": "https://example.invalid/i"}},
                                     {"type": "image_url"}]},
    ]
    before = copy.deepcopy(client.items)
    body, points = client.provider_request("none")
    assert points is None and body["temperature"] == 0.2 and body["nested"] == {"empty": []}
    assert body["model"] == ("gw/gpt-6@team-a" if model == "gw-gpt-6" else model or "")
    messages = body["messages"]
    assistant = next(m for m in messages if m.get("tool_calls"))
    assert ("reasoning" in assistant) is (reasoning != "off")
    tools = assistant["tool_calls"]
    assert [tc["extra_content"] for tc in tools] == [tc["extra_content"] for tc in calls]
    assert [tc["id"] for tc in tools] == [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert messages[-1]["content"][1]["image_url"]["detail"] == "low"
    assert client.items == before


@pytest.mark.parametrize("stream", [True, False])
def test_chat_generated_ids_reserve_later_ids_and_pair_results(tmp_path, stream):
    calls = [("mlld", {"source": 'show "ok"'}, {"id": key}) for key in (None, "call_0", "", "call_0_1")]
    entry = {"tool_calls": calls}
    srv = FakeChat([entry if stream else ("json", entry), {"content": "done"}])
    try:
        root = make_session(tmp_path, srv.url, provider="openai-chat", auth="none", model="local")
        client = StreamingClient(root)
        client.start()
        client.execute_script = lambda args, k, *a, **kw: f"result {k}"
        assert client.submit("hello") == ("replied", "done")
        messages = srv.requests[1]["messages"]
        ids = [call["id"] for call in messages[2]["tool_calls"]]
        assert len(set(ids)) == 4 and all(ids)
        assert ids[1:] == ["call_0", "call_2", "call_0_1"]
        assert [m for m in messages if m["role"] == "tool"] == [
            client.provider.tool_result(key, f"result {i}") for i, key in enumerate(ids, 1)]
    finally:
        srv.close()


def test_chat_rebuilds_in_mlld_after_gateway_rejects_options(tmp_path, monkeypatch):
    srv = FakeChat([("error", 400, {"error": {"message": "unsupported stream_options"}}),
                    ("json", {"content": "done"})])
    try:
        root = make_session(tmp_path, srv.url, provider="openai-chat", auth="none", model="gpt-6",
                            request_extra={"temperature": 0.25}, max_output_tokens=400)
        client = StreamingClient(root)
        client.start()
        assert client.submit("hello") == ("replied", "done")
        first, retry = srv.requests
        assert first == dict(retry, stream_options={"include_usage": True})
        assert "stream_options" not in retry and retry["temperature"] == 0.25
        assert type(retry["max_completion_tokens"]) is int
    finally:
        srv.close()


def anthropic_history(client):
    result = client.provider.tool_result
    client.items = [
        {"role": "user", "content": [text("intro")]},
        {"role": "system", "content": "note"},
        {"role": "assistant", "content": [thinking("unsigned", ""), text(""), {"type": "redacted_thinking"}]},
        {"role": "assistant", "content": [thinking("signed", "opaque")]},
        {"role": "assistant", "content": [tool_use("mlld", 1), tool_use("mlld", 2)]},
        result("toolu_mlld_1", "one"), result("toolu_mlld_2", "two"),
        {"role": "system", "content": "must demote"},
        {"role": "user", "content": [text("tail")]},
    ]
    client.request_ends = [3, 4, 7]


@pytest.mark.parametrize("model,effort", [("claude-3", "low"), ("gw-claude-opus-5", "high"), ("claude-opus-6", "off")])
@pytest.mark.parametrize("marked", [False, True])
def test_anthropic_native_history_and_cache_points(tmp_path, model, effort, marked):
    root = make_session(tmp_path, "https://example.invalid", provider="anthropic", auth="none", model=model,
                        accounts={"gw-": "team-a"}, reasoning_summary=True, reasoning_effort=effort,
                        parallel_tool_calls=False)
    client = StreamingClient(root)
    client.start()
    anthropic_history(client)
    if marked:
        client.items[0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    before = copy.deepcopy(client.items)
    body, points = client.provider_request("none")
    assert points == ([3, 4] if marked else [0, 3, 4])
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert body["messages"][2]["content"] == [thinking("signed", "opaque")]
    assert len(body["messages"][4]["content"]) == 2 and body["messages"][5]["role"] == "user"
    assert body.get("output_config") == ({"effort": effort} if effort == "high" else None)
    assert client.items == before


def test_anthropic_traced_breakpoints_match_wire(tmp_path, monkeypatch):
    srv = FakeAnthropic([[text("done")]])
    try:
        monkeypatch.setenv("FH_ANTHROPIC_KEY", "fake")
        root = make_session(tmp_path, srv.url, provider="anthropic", api_key_env="FH_ANTHROPIC_KEY",
                            model="claude-opus-5", max_output_tokens=700)
        client = StreamingClient(root)
        client.start()
        client.before_submit()
        anthropic_history(client)
        expected, points = client.provider_request("none")
        traced = []
        monkeypatch.setattr(client, "sending", lambda *args: traced.append(args))
        assert client.run_turn() == ("replied", "done")
        assert traced == [(expected, "messages", points)] and points == [0, 3, 4]
        wire = dict(expected, messages=mark_cache_points(expected["messages"], points), stream=True)
        assert srv.requests == [wire]
        assert type(srv.requests[0]["max_tokens"]) is int
    finally:
        srv.close()


def test_deepseek_retains_empty_reasoning_on_edited_tool_call(tmp_path):
    root = make_session(tmp_path, "https://api.deepseek.com", provider="openai-chat", model="deepseek-v4", auth="none")
    client = StreamingClient(root)
    client.start()
    tool = {"id": "one", "type": "function", "function": {"name": "mlld", "arguments": "{}"}}
    client.items = [{"role": "assistant", "content": None, "tool_calls": [tool]}]
    request, _ = client.provider_request("none")
    assert request["messages"][1]["reasoning_content"] == ""
    assert "reasoning_content" not in client.items[0]


def copilot_client(tmp_path):
    root = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="gw-test",
                        reasoning_effort="high", accounts={"gw-": "not-a-deployment"})
    client = StreamingClient(root)
    client.start()
    return client


def test_copilot_sdk_import_keeps_message_indexes_and_inline_parts(tmp_path):
    client = copilot_client(tmp_path)
    part = {"type": "text", "text": "one"}
    photo = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}
    calls = [{"id": i, "function": {"name": "mlld", "arguments": '{"source":"show 1"}'}} for i in ("a", "b")]
    client.items = [{"role": "user", "content": [part, photo, part]},
                    {"role": "assistant", "content": [part], "tool_calls": calls},
                    *[client.provider.tool_result(i, [part]) for i in ("a", "b")],
                    {"role": "assistant", "content": "done"}]
    expected = copilot_bridge.history(client.items)
    body, points = client.provider_request("copilot")
    assert points is None
    assert body == dict(events=expected, prompt=client.prompt, tools=client.tools, model="gw-test", effort="high")
    for bad in ("https://example.invalid/photo", "file:///image.png", "data:plain"):
        photo["image_url"]["url"] = bad
        with pytest.raises(providers.HTTPStatusError):
            client.provider_request("copilot")
    client.items.pop(0)
    calls[0]["function"]["arguments"] = "{"
    with pytest.raises(providers.HTTPStatusError):
        client.provider_request("copilot")


def test_copilot_delivers_validated_answer_once_with_login_only_at_bridge(tmp_path, monkeypatch):
    client = copilot_client(tmp_path)
    traced, live = [], []
    monkeypatch.setattr(client, "sending", lambda body, key: traced.append((body, key)))
    client.stream_listener = lambda kind, data: live.append((kind, data))

    class Bridge:
        def request(self, operation, body=None, **kwargs):
            if operation == "status":
                return {"authenticated": True, "login": "fixture-user"}
            assert operation == "call" and body.pop("expected_login") == "fixture-user"
            assert "stream" not in body and traced == [(body, "events")]
            assert body["events"][-1]["data"]["content"].endswith("hello")
            kwargs["notify"]({"event": "progress"})
            assert live == [("progress", {})]
            return {"model": body["model"], "messages": [{"content": "do"}, {"content": "ne"}],
                    "usage": {"inputTokens": 8},
                    "_provider_context_tokens": 99, "_provider_context_window": 50000}

    client.provider.bridge = Bridge()
    assert client.submit("hello") == ("replied", "done")
    assert live == [("progress", {}), ("response.output_text.delta", {"delta": "done"}),
                    ("response.output_item.done", {}), ("response.completed", {})]
    assert client.meta["input_tokens"] == 8 and client.meta["last_context_tokens"] == 99
    assert client.cfg["context_window"] == 50000


def test_copilot_stream_rejects_missing_chunks_before_dispatch(tmp_path):
    client = copilot_client(tmp_path)
    tool = dict(toolCallId="one", name="mlld", arguments={"source": "show 1"})
    start = dict(chunkIndex=0, chunkCount=2, toolRequests=[tool])
    end = dict(chunkIndex=1, chunkCount=2, toolRequests=[tool], content="done")
    for messages in ([start], [end], [end, end], [start, {"content": "done"}]):
        with pytest.raises(providers.StreamInterrupted):
            client.sdk_reply(dict(model="gw-test", messages=messages, usage={}))
    result = dict(model="gw-test", messages=[start, end], usage={})
    response = client.sdk_reply(result)
    assert response["output"]["content"] == "done"
    assert [c["id"] for c in response["output"]["tool_calls"]] == ["one"]
    with pytest.raises(providers.StreamInterrupted):
        client.sdk_reply(dict(result, usage={"finishReason": "length"}))
    refusal = client.sdk_reply(dict(result, usage={"contentFilterTriggered": True}))
    assert refusal["refusal"] == {"type": "content_filter"} and not refusal["output"]


def test_copilot_stream_window_uses_configured_cap_after_restart(tmp_path, monkeypatch):
    limits = iter([128000, 272000, 400000, None])

    class Bridge:
        def request(self, operation, body=None, **kwargs):
            if operation == "status":
                return {"authenticated": True, "login": "fixture-user"}
            return {"model": body["model"], "messages": [{"content": "ok"}], "usage": {},
                    "_provider_context_window": next(limits)}

    monkeypatch.setattr(copilot, "Bridge", Bridge)
    monkeypatch.setattr(providers.Copilot, "apply_window", lambda *_: pytest.fail("legacy window planner"))
    root = make_session(tmp_path, providers.Copilot.api_base, provider="copilot", model="test", context_window=300000)
    initial = (root / "config.json").read_bytes()
    first = StreamingClient(root)
    first.start()
    assert first.submit("hello")[0] == "replied"
    assert first.cfg["context_window"] == 128000
    resumed = StreamingClient(root)
    assert resumed.start() and resumed.cfg["context_window"] == 128000
    for cap in (272000, 300000, 300000):
        assert resumed.submit("again")[0] == "replied"
        assert resumed.cfg["context_window"] == cap
    assert resumed.meta["copilot_window"] == dict(model="test", limit=400000)
    assert (root / "config.json").read_bytes() == initial


@pytest.mark.parametrize("blocked,status", [("policy", "error"), ("filter", "stopped_refusal"), ("cancel", None)])
def test_copilot_blocked_reply_releases_only_progress(tmp_path, blocked, status):
    client = copilot_client(tmp_path)
    live = []
    client.stream_listener = lambda kind, data: live.append((kind, data))

    class Bridge:
        def request(self, operation, body=None, **kwargs):
            if operation == "status":
                return {"authenticated": True, "login": "fixture-user"}
            # Even an older bridge sending text events cannot publish them to the UI before approval.
            for kind in ("response.output_text.delta", "response.reasoning_summary_text.delta"):
                kwargs["notify"]({"event": kind, "data": {"delta": "blocked fixture"}})
            if blocked == "cancel":
                client.cancel()
                kwargs["check"]()
            if blocked == "policy":
                raise copilot.CopilotError("Managed settings changed.", 403)
            return {"model": body["model"], "messages": [{"content": "blocked fixture"}],
                    "usage": {"contentFilterTriggered": True}}

    client.provider.bridge = Bridge()
    if blocked == "cancel":
        with pytest.raises(Cancelled):
            client.submit("hello")
    else:
        assert client.submit("hello")[0] == status
    assert live and all(event == ("progress", {}) for event in live)
    assert "blocked fixture" not in str(client.items)
    assert "blocked fixture" not in (client.log_dir / "journal.jsonl").read_text()
