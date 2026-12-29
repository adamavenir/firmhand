"""Retired settings cannot trigger a summary; old journal entries remain readable."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from fakes import convert_view, FakeResponses, make_session, say
from fake_providers import FakeAnthropic, FakeChat, text as anthropic_text
from firmhand.runtime import providers


def user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def history(provider="openai-responses"):
    items = [user("old user request\n" + "x" * 12000), say("old progress\n" + "y" * 6000),
             user("recent request\n" + "z" * 1200)]
    return convert_view(items, providers.RESPONSES, provider)


@pytest.mark.parametrize("provider", [providers.RESPONSES, providers.CHAT, providers.ANTHROPIC])
@pytest.mark.parametrize("enabled", [True, False])
def test_legacy_settings_never_trigger_summary(tmp_path, provider, enabled, monkeypatch):
    from firmhand.host.stream import StreamingClient
    server = {providers.RESPONSES: lambda: FakeResponses([[say("finished")]]),
              providers.CHAT: lambda: FakeChat([{"content": "finished"}]),
              providers.ANTHROPIC: lambda: FakeAnthropic([[anthropic_text("finished")]])}[provider]()
    try:
        monkeypatch.setenv("FH_TEST_KEY", "fake")
        h = make_session(tmp_path, server.url, provider=provider, api_key_env="FH_TEST_KEY", context_window=2000,
                         compaction={"enabled": enabled, "threshold_tokens": 1000, "keep_recent_tokens": 200})
        client = StreamingClient(h)
        client.start()
        client.before_submit()
        client.items = history(provider)
        original = copy.deepcopy(client.items)
        assert client.run_turn() == ("replied", "finished")
        request, = server.requests
        assert request["tools"] and "old user request" in json.dumps(request)
        assert client.items[:len(original)] == original
        assert client.meta["model_calls"] == 1
        assert not list(client.out_dir.glob("compaction-*.json"))
    finally:
        server.close()


def test_runtime_stays_python39_compatible():
    for path in (Path(__file__).parents[1] / "src" / "firmhand" / "runtime").glob("*.py"):
        ast.parse(path.read_text(), feature_version=(3, 9))


def test_old_compaction_notifications_survive_history_and_html_export(tmp_path):
    from firmhand import control, export, ui
    from firmhand.host.stream import StreamingClient
    h = make_session(tmp_path, "http://127.0.0.1:1")
    client = StreamingClient(h)
    client.journal("compaction", tokens_before=5000, estimated_tokens_after=1000)
    event = next(e for e in control.history(h) if e.get("type") == "compaction")
    assert "Context compacted:" in event["note"] and "archived" in event["note"]
    assert "Context compacted:" in export.export_html(h)
    assert ui.compaction_note({"error": "summary failed"}) == "Context compaction skipped: summary failed"
