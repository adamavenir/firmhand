"""Real HTTP streams, local fake providers only."""
import io
import json
import os
import sys
import threading
from pathlib import Path

import pytest

import fake_providers as fake
import fakes
from firmhand.host import driver as run
from .support import configure_api


def observe(monkeypatch, callback, cancelled=None):
    start = run.Driver.start

    def instrument(self):
        self.host.observer = callback
        self.cancelled = cancelled
        return start(self)

    monkeypatch.setattr(run.Driver, "start", instrument)


def wait_for_close(handler, closed):
    handler.connection.settimeout(3)
    try:
        if handler.connection.recv(1) == b"":
            closed.set()
    except ConnectionResetError:
        closed.set()
    except TimeoutError:
        pass


def headers(handler):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()


@pytest.mark.parametrize("keyed", [False, True])
def test_stream_open_failure_cannot_fall_through_to_second_transport(launch, tmp_path, monkeypatch, keyed):
    server, _ = launch
    server.script = [[fakes.say("Unexpected fallback")]]
    if keyed:
        configure_api(tmp_path, monkeypatch, run.providers.RESPONSES, server.url + "/v1")
    # Simulate the old method error without running an unsupported interpreter or contacting a real endpoint.
    path = run.AGENT_DIR / "providers" / ("transport.mld" if keyed else "openai.mld")
    source = path.read_text()
    call, = [line for line in source.splitlines() if "let @opened = try" in line]
    failure = "  let @opened = { ok: false, error: { message: \"Unknown @http method 'stream'\" } }"
    path.write_text(source.replace(call, failure))
    assert run.main() == 1
    assert not server.requests


@pytest.mark.parametrize("keyed", [False, True])
def test_answer_precedes_completion(launch, tmp_path, monkeypatch, capsys, keyed):
    server, _ = launch
    if keyed:
        configure_api(tmp_path, monkeypatch, run.providers.RESPONSES, server.url + "/v1")
    progress = threading.Event()
    observed = []
    early = []

    def display(kind, data):
        if kind == "stream" and data["event"] == "response.output_text.delta":
            observed.append(data["data"]["delta"])
            progress.set()

    def send(handler, events):
        headers(handler)
        # Split both a UTF-8 character and the SSE data across writes. Hold back the terminal event.
        handler.wfile.write(b'event: response.output_text.delta\r\ndata: {\r\ndata: "delta":"private \xf0\x9f')
        handler.wfile.flush()
        handler.wfile.write(b'\x8d\x8f"}\r\n\r\n')
        handler.wfile.flush()
        early.append(progress.wait(3))
        for event in events:
            handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())

    observe(monkeypatch, display)
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("Accepted.")]]
    assert run.main() == 0
    assert early == [True] and observed[0] == "private 🍏"
    assert capsys.readouterr().out.strip() == "Accepted."
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "private 🍏" not in json.dumps(fakes.transcript(directory), ensure_ascii=False)
    assert len(server.requests) == 1


@pytest.mark.parametrize("refused", [False, True])
def test_tui_previews_before_completion_without_committing_deltas(launch, monkeypatch, refused):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    from firmhand.host import terminal

    server, _ = launch
    server.script = [[fakes.say("**Accepted answer**")]]
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    early = []
    screens = []

    class Screen(terminal.Terminal):
        def prompt(self, answer=None):
            if self.busy or screens:
                self.messages.put(None)
            else:
                screens.append(self)
            return super().prompt(answer)

    def send(handler, events):
        headers(handler)
        handler.wfile.write(b'data: {"type":"response.output_text.delta","delta":"Live preview"}\n\n')
        handler.wfile.flush()
        client, = screens

        def visible():
            screen = client.app.renderer.last_rendered_screen
            return screen and any("Live preview" in "".join(row[x].char for x in range(80))
                                  for row in screen.data_buffer.values())

        wait_until(visible, timeout=3, what="provisional answer")
        early.append(not client.replies)
        frames = list(events)
        if refused:
            frames[-1]["response"]["refusal"] = {"category": "blocked"}
        for frame in frames:
            handler.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())

    monkeypatch.setattr(fakes, "send_sse", send)
    monkeypatch.setattr(terminal, "Terminal", Screen)
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        run.main(["--tui", "Hello"])
    client, = screens
    assert early == [True] and not client.provisional
    assert client.replies == ([] if refused else ["**Accepted answer**"])
    rendered = "".join(client.log.plain(n) for n in range(client.log.mark()))
    assert "Live preview" not in rendered and "**Accepted" not in rendered
    assert rendered.count("Accepted answer") == int(not refused)
    assert ("declined" in rendered) == refused


@pytest.mark.skipif(os.name != "posix", reason="line previews require a POSIX terminal")
@pytest.mark.parametrize("redirected", [None, "stdin", "stdout", "stderr"])
def test_line_chat_preview_never_enters_pipes(launch, monkeypatch, redirected):
    server, _ = launch
    server.script = [[fakes.say("Committed")]]
    monkeypatch.setenv("TERM", "xterm")
    for name in ("stdin", "stdout", "stderr"):
        stream = io.StringIO("One question\n" if name == "stdin" else "")
        stream.isatty = lambda name=name: name != redirected
        monkeypatch.setattr(sys, name, stream)

    def preview(handler, events):
        headers(handler)
        first = {"type": "response.output_text.delta", "delta": "Preview\x1b]52;c;bogus\x07"}
        handler.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
        handler.wfile.flush()
        if not redirected:
            from repl_driver import wait_until
            wait_until(lambda: "Preview" in sys.stderr.getvalue(), timeout=3)
        for frame in events:
            if frame["type"] != "response.output_text.delta":
                handler.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())

    monkeypatch.setattr(fakes, "send_sse", preview)
    assert run.main(["--chat"]) == 0
    assert sys.stdout.getvalue() == "Committed\n"
    status = sys.stderr.getvalue()
    assert ("Preview" in status) == (redirected is None)
    assert "bogus" not in status and "Committed" not in status
    assert "summary" not in server.requests[0].get("reasoning", {})


def test_cancel_closes_idle_stream_before_dispatch(launch, monkeypatch, tmp_path):
    server, _ = launch
    cancelled, closed = threading.Event(), threading.Event()

    def display(kind, data):
        if kind == "stream" and data["data"].get("phase") == "writing":
            cancelled.set()

    def send(handler, events):
        headers(handler)
        for event in list(events)[:-1]:
            handler.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        handler.wfile.write(b'data: {"type":"response.function_call_arguments.delta","delta":"pending"}\n\n')
        handler.wfile.flush()
        wait_for_close(handler, closed)

    observe(monkeypatch, display, cancelled)
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source='output "bad" to "bad.txt"')]]
    assert run.main() == 1
    assert cancelled.is_set() and closed.wait(1)
    assert not Path("bad.txt").exists() and len(server.requests) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 0


def assert_only_provisional(marker, observed, out, err):
    assert marker not in out + err
    for kind, data in observed:
        if marker in str(data):
            assert kind == "stream" and data == {"event": "response.output_text.delta", "data": {"delta": marker}}


@pytest.mark.parametrize("ending", ["truncated", "partial_call", "idle", "refused"])
def test_unaccepted_stream_never_commits_tools(launch, tmp_path, monkeypatch, capsys, ending):
    server, _ = launch
    observed = []
    observe(monkeypatch, lambda kind, data: observed.append((kind, data)))
    if ending == "idle":
        home = tmp_path / ".firmhand"
        home.mkdir()
        (home / "config.json").write_text(json.dumps({"stream_idle_timeout_ms": 150}))
    marker = "discarded-stream-data"
    closed = threading.Event()

    def send(handler, events):
        frames = list(events)
        if ending == "partial_call":
            frames[-2]["item"]["status"] = "in_progress"
        if ending == "refused":
            frames[-1]["response"]["refusal"] = {"detail": marker}
        frames.insert(0, {"type": "response.output_text.delta", "delta": marker})
        if ending == "idle":
            frames.pop()
        data = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Content-Length", str(len(data) + int(ending in ("truncated", "idle"))))
        handler.end_headers()
        handler.wfile.write(data)
        handler.wfile.flush()
        if ending == "idle":
            wait_for_close(handler, closed)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source='output "bad" to "bad.txt"')], [fakes.say("Unexpected")]]
    assert run.main() == 1
    if ending == "idle":
        assert closed.wait(1)
    assert not Path("bad.txt").exists() and len(server.requests) == 1
    out, err = capsys.readouterr()
    assert ("declined" if ending == "refused" else "stream ended") in err
    assert_only_provisional(marker, observed, out, err)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert all(marker.encode() not in f.read_bytes() for f in directory.rglob("*") if f.is_file())


@pytest.mark.parametrize("chunked", [False, True])
def test_framed_success_ignores_events_after_completion(launch, monkeypatch, capsys, chunked):
    server, _ = launch

    def send(handler, events):
        late = {"type": "response.output_item.done", "item": fakes.say("Too late")}
        data = "".join(f"data: {json.dumps(frame)}\r\n\r\n" for frame in [*events, late]).encode()
        handler.send_response(200)
        if chunked:
            handler.send_header("Transfer-Encoding", "chunked")
            data = f"{len(data):x}\r\n".encode() + data + b"\r\n0\r\n\r\n"
        else:
            handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("Accepted.")]]
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "Accepted."


def test_retry_after_progress_discards_unaccepted_output(launch, monkeypatch, tmp_path, capsys):
    server, _ = launch
    original = fakes.send_sse
    progress = []

    def send(handler, events):
        if len(server.requests) == 1:
            error = {"type": "error", "code": "rate_limit_error", "retry_after_ms": 1}
            return original(handler, [*list(events)[:-1], error])
        return original(handler, events)

    def display(kind, data):
        if kind in ("stream", "retry", "usage"):
            progress.append(kind)

    observe(monkeypatch, display)
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("Provisional"), fakes.call("mlld", 1, source='output "bad" to "bad.txt"')],
                     [fakes.say("Accepted.")]]
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "Accepted."
    assert progress[0] == "stream" and progress.count("retry") == progress.count("usage") == 1
    first, second = server.requests
    assert first == second and not Path("bad.txt").exists()
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["model_calls"] == 1


@pytest.fixture
def chat_api(launch, tmp_path, monkeypatch):
    api = fake.FakeChat([])
    try:
        configure_api(tmp_path, monkeypatch, run.providers.CHAT, api.url, model="gemini-3-pro")
        yield api
    finally:
        api.close()


def track_display(phases, observed):
    def display(kind, data):
        if kind != "stream":
            return
        part = data["data"]
        if part.get("phase") == "thinking" and part["chars"]:
            observed.append(part)
            phases["thinking"].set()
        elif data["event"] == "response.output_text.delta":
            observed.append(part)
            phases["writing"].set()
    return display


def test_chat_progress_before_finish_and_trailing_usage(chat_api, monkeypatch, tmp_path, capsys):
    phases = {name: threading.Event() for name in ("thinking", "writing")}
    observed = []
    early = []

    def send(handler, events):
        headers(handler)
        handler.wfile.write(b": OPENROUTER PROCESSING\r\n\r\n")
        for phase, delta in [("thinking", {"reasoning": "private"}), ("writing", {"content": "Accep"})]:
            choice = {"delta": delta, "finish_reason": None}
            handler.wfile.write(b'data: {\r\ndata: "choices":[' + json.dumps(choice).encode() + b']}\r\n\r\n')
            handler.wfile.flush()
            early.append(phases[phase].wait(3))
        for _, frame in events:
            payload = frame if isinstance(frame, str) else json.dumps(frame)
            handler.wfile.write(f"data: {payload}\n\n".encode())

    observe(monkeypatch, track_display(phases, observed))
    monkeypatch.setattr(fake, "_sse", send)
    chat_api.script = [{"content": "ted."}]
    assert run.main() == 0
    assert early == [True, True]
    assert observed == [{"phase": "thinking", "chars": 7}, {"delta": "Accep"}, {"delta": "ted."}]
    assert capsys.readouterr().out.strip() == "Accepted."
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["cached_tokens"] == 800


def test_chat_cancel_during_arguments(chat_api, monkeypatch):
    cancelled, closed = threading.Event(), threading.Event()

    def display(kind, data):
        if kind == "stream" and data["data"].get("phase") == "writing":
            cancelled.set()

    def send(handler, events):
        headers(handler)
        handler.wfile.write(f"data: {json.dumps(events[0][1])}\n\n".encode())
        handler.wfile.flush()
        wait_for_close(handler, closed)

    observe(monkeypatch, display, cancelled)
    monkeypatch.setattr(fake, "_sse", send)
    chat_api.script = [{"tool_calls": [("mlld", {"source": 'output "bad" to "bad.txt"'})]}]
    assert run.main() == 1
    assert cancelled.is_set() and closed.wait(1)
    assert not Path("bad.txt").exists() and len(chat_api.requests) == 1


@pytest.mark.parametrize("ending", ["no_finish", "length", "truncated", "refused", "retry"])
def test_chat_unaccepted_tools(chat_api, monkeypatch, tmp_path, capsys, ending):
    original = fake._sse
    marker = "discarded-chat-data"
    observed = []
    observe(monkeypatch, lambda kind, data: observed.append((kind, data)))

    def send(handler, events):
        if len(chat_api.requests) != 1:
            return original(handler, events)
        if ending == "truncated":
            data = b"".join(f"data: {json.dumps(frame)}\n\n".encode() for _, frame in events[:-1]) + b"data: [DONE]\n\n"
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Content-Length", str(len(data) + 1))
            handler.end_headers()
            handler.wfile.write(data)
            return
        if ending == "retry":
            error = {"error": {"code": "rate_limit_error", "retry_after_ms": 1}}
            events.insert(-1, (None, error))
        else:
            reason = {"no_finish": None, "length": "length", "refused": "content_filter"}[ending]
            events[-3][1]["choices"][0]["finish_reason"] = reason
        original(handler, events)

    monkeypatch.setattr(fake, "_sse", send)
    chat_api.script = [{"content": marker, "tool_calls": [("mlld", {"source": 'output "bad" to "bad.txt"'})]},
                       {"content": "Accepted."}]
    assert run.main() == (0 if ending == "retry" else 1)
    out, err = capsys.readouterr()
    assert not Path("bad.txt").exists()
    assert_only_provisional(marker, observed, out, err)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert all(marker.encode() not in f.read_bytes() for f in directory.rglob("*") if f.is_file())
    if ending == "retry":
        first, second = chat_api.requests
        assert first == second and out.strip() == "Accepted."
        assert fakes.meta(directory)["model_calls"] == 1
    else:
        assert len(chat_api.requests) == 1
        assert ("declined" if ending == "refused" else "stream ended") in err


@pytest.fixture
def messages_api(launch, tmp_path, monkeypatch):
    api = fake.FakeAnthropic([])
    try:
        configure_api(tmp_path, monkeypatch, run.providers.ANTHROPIC, api.url, model="claude-opus-4-8")
        yield api
    finally:
        api.close()


def test_anthropic_progress_before_message_stop(messages_api, monkeypatch, capsys):
    phases = {name: threading.Event() for name in ("thinking", "writing")}
    observed = []
    early = []

    def send(handler, events):
        headers(handler)
        for name, frame in events:
            handler.wfile.write(f"event: {name}\r\ndata: {json.dumps(frame)}\r\n\r\n".encode())
            handler.wfile.flush()
            kind = frame.get("delta", {}).get("type")
            if kind in ("thinking_delta", "text_delta"):
                phase = "thinking" if kind == "thinking_delta" else "writing"
                early.append(phases[phase].wait(3))

    observe(monkeypatch, track_display(phases, observed))
    monkeypatch.setattr(fake, "_sse", send)
    messages_api.script = [[fake.thinking("private", "opaque-signature"), fake.text("Accepted.")]]
    assert run.main() == 0
    assert early == [True, True]
    assert observed == [{"phase": "thinking", "chars": 7}, {"delta": "Accepted."}]
    assert capsys.readouterr().out.strip() == "Accepted."


def test_anthropic_cancel_during_tool_input(messages_api, monkeypatch):
    cancelled, closed = threading.Event(), threading.Event()

    def display(kind, data):
        if kind == "stream" and data["data"].get("phase") == "writing":
            cancelled.set()

    def send(handler, events):
        headers(handler)
        for name, frame in events:
            handler.wfile.write(f"data: {json.dumps(frame)}\n\n".encode())
            if name == "content_block_delta":
                break
        handler.wfile.flush()
        wait_for_close(handler, closed)

    observe(monkeypatch, display, cancelled)
    monkeypatch.setattr(fake, "_sse", send)
    messages_api.script = [[fake.tool_use("mlld", 1, source='output "bad" to "bad.txt"')]]
    assert run.main() == 1
    assert cancelled.is_set() and closed.wait(1)
    assert not Path("bad.txt").exists() and len(messages_api.requests) == 1


@pytest.mark.parametrize("ending", ["missing_stop", "bad_index", "invalid_json", "end_turn", "refusal", "overloaded"])
def test_anthropic_discard_unaccepted_blocks(messages_api, monkeypatch, tmp_path, capsys, ending):
    original = fake._sse
    marker = "discarded-messages-data"
    observed = []
    observe(monkeypatch, lambda kind, data: observed.append((kind, data)))

    def send(handler, events):
        if len(messages_api.requests) != 1:
            return original(handler, events)
        frames = list(events)
        if ending == "missing_stop":
            frames.pop()
        elif ending == "bad_index":
            frames[-3][1]["index"] += 1
        elif ending == "invalid_json":
            frames[-4][1]["delta"]["partial_json"] = "{"
        elif ending in ("refusal", "end_turn"):
            frames[-2][1]["delta"]["stop_reason"] = ending
        else:
            error = {"type": "overloaded_error", "retry_after_ms": 1}
            frames[-1] = ("error", {"type": "error", "error": error})
        original(handler, frames)

    monkeypatch.setattr(fake, "_sse", send)
    tool = fake.tool_use("mlld", 1, source='output "bad" to "bad.txt"')
    messages_api.script = [[fake.thinking(marker, marker), fake.text(marker), tool], [fake.text("Accepted.")]]
    assert run.main() == (0 if ending == "overloaded" else 1)
    out, err = capsys.readouterr()
    assert not Path("bad.txt").exists()
    assert_only_provisional(marker, observed, out, err)
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert all(marker.encode() not in f.read_bytes() for f in directory.rglob("*") if f.is_file())
    if ending == "overloaded":
        first, second = messages_api.requests
        assert first == second and out.strip() == "Accepted."
        assert fakes.meta(directory)["model_calls"] == 1
    else:
        assert len(messages_api.requests) == 1
        assert ("declined" if ending == "refusal" else "stream ended") in err
