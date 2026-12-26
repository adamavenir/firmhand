import io
import json
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import history_events, terminal_client


def test_console_defaults_to_tui(launch, monkeypatch):
    server, store = launch
    from firmhand.host import terminal as terminal_ui

    assert (run.AGENT_DIR / "agent.mld").is_file()
    monkeypatch.setattr(sys, "argv", ["firmhand"])
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    screen = Mock()
    screen.prompt.return_value = None
    screen.switch = None
    terminal = Mock()
    terminal.return_value.__enter__ = Mock(return_value=screen)
    terminal.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(terminal_ui, "Terminal", terminal)
    assert run.console() == 0
    screen.prompt.assert_called_once_with()
    assert not server.requests
    store.access_token.assert_not_called()


def test_tui_rendered_rows_and_cursor_survive_busy_resize(launch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    from firmhand.host import terminal as terminal_ui

    class Output(DummyOutput):
        columns = 100

        def get_size(self):
            return Size(rows=24, columns=self.columns)

    out = Output()
    with (create_pipe_input() as keys, create_app_session(input=keys, output=out),
          terminal_ui.Terminal(list, provider="anthropic") as client):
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
        assert "enter queues a message" in rows[-1]
        out.columns = 49
        client.app.invalidate()
        assert frame("Check files")[-3] == "› draft in progress"
        client.renderer.phase_t0 -= 60
        assert client.renderer.doing() == "Running"
        client.event("outcome", {"id": "one", "output": "123\n[exit 0, 1.2s]", "failed": False})
        assert client.renderer.doing() == "Processing script results"
        second = "".join(text for _, text in client.activity()).splitlines()[1]
        assert "Check files · 1.2s" in second

        client.renderer.phase_t0 -= 60
        assert client.renderer.doing() == "Waiting for model response"
        assert "".join(text for _, text in client.activity()).splitlines()[1] == second
        out.columns = 100
        client.event("retry", {"wait_s": 45, "status": 429, "attempt": 1, "max_retries": 5, "layer": "stream"})
        rows = frame("Retrying in")
        assert any("HTTP 429" in line and "stream retry 1/5" in line for line in rows)
        assert any("Check files" in line for line in rows) and rows[-3] == "› draft in progress"
        client.event("usage", {"turn": 2, "input_tokens": 1000, "output_tokens": 1})
        assert client.renderer.retrying is None and client.renderer.doing() == "Thinking"
        assert "Check files" not in "".join(text for _, text in client.activity())

        client.messages.put(None)
        client.prompt("**All done.**")
        out.columns = 100
        client.app.invalidate()
        rows = frame("Worked for")
        assert rows[-3] == "› draft in progress" and "Running" not in "\n".join(rows)
        assert any("├─ All done." in row for row in rows)
        assert sum("Check files" in row for row in rows) == 1


def test_response_progress_is_provisional(launch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal

    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        client = Terminal(list, provider="ChatGPT")
        client.event("response_progress", {"phase": "writing", "chars": 120})
        assert client.renderer.doing() == "Writing"
        assert "↓ 30 tokens" in "".join(text for _, text in client.activity())
        client.event("retry", {"wait_s": 5, "attempt": 1, "max_retries": 2, "layer": "stream"})
        assert client.renderer.stream_chars == 0
        client.event("response_progress", {"phase": "thinking", "chars": 40})
        assert client.renderer.doing() == "Thinking" and client.renderer.stream_chars == 40
        client.event("usage", {"turn": 1})
        assert client.renderer.stream_chars == 0


def test_tui_footer_keeps_usage_details_out_of_the_status_bar(launch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal

    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          Terminal(list) as client):
        client.configure("model", "high", 10_000)
        usage = dict(turn=3, input_tokens=12000, output_tokens=900, last_context_tokens=4200, auth="chatgpt")
        client.event("usage", dict(usage, cost_usd=0.009))
        assert client.footer_parts() == ("model · high", 0.42, "")
        client.event("usage", dict(usage, cost_usd=1.23))
        footer = "".join(text for _, text in client.editor._footer()).strip()
        assert footer.startswith("model · high   ? for shortcuts")
        assert footer.endswith("42%   ≈$1.23")
        assert "turn" not in footer and "12.0K" not in footer and "900" not in footer
        assert client.turn == 3 and client.stats["input_tokens"] == 12000
        client.event("usage", dict(usage, cost_usd=1.23, cost_known=False))
        assert client.footer_parts()[-1] == ""


def test_live_edit_animates_and_holds_scrollback(launch, monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal

    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        client = Terminal(list, provider="ChatGPT")
        client.window = 10_000
        usage = dict(turn=1, input_tokens=7800, output_tokens=1, last_context_tokens=7800)
        client.event("usage", usage)
        edit = dict(when="mid-turn", before=60, after=20, tokens_before=7800, tokens_after_est=1560)
        rendered = []
        monkeypatch.setattr(client.renderer, "context_edit", lambda data: rendered.append("edit"))
        monkeypatch.setattr(client, "_message", lambda text: rendered.append(text))
        client.event("transcript_edit", edit)
        assert client.editor.slam is not None and client.level == pytest.approx(0.156)
        client.event("commentary", {"text": "next"})
        assert not rendered
        client._wait_stage(cut=True)
        assert rendered == ["edit", "next"]
        client.event("usage", dict(usage, last_context_tokens=2000))
        assert client.level == 0.2
        client.event("transcript_edit", dict(edit, tokens_after_est=2010))
        client.event("transcript_edit", dict(edit, viewed=[dict(kb=300, w=640, h=480)], tokens_after_est=5000))
        client.event("transcript_edit", {"turn": 2})
        assert client.level == 0.5 and client.stage_closed.is_set()


def test_tui_failed_first_request_waits_for_new_input(launch, tmp_path, monkeypatch):
    server, _ = launch
    original = fakes.send_sse

    def reject(handler, events):
        if len(server.requests) == 1:
            return fakes.send_json(handler, 403, {})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", reject)
    server.script = [[], [fakes.say("Recovered.")]]
    with terminal_client() as (send, expect):
        send(b"Failed prompt.\r")
        expect(b"HTTP 403")
        assert len(server.requests) == 1
        send(b"Fresh input.\r")
        expect(b"Recovered.")
    assert len(server.requests) == 2
    before, after = server.requests
    assert before["prompt_cache_key"] == after["prompt_cache_key"]
    assert "Failed prompt." not in json.dumps(after["input"])
    assert "Fresh input." in json.dumps(after["input"])
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "Failed prompt." not in json.dumps(fakes.transcript(directory))


def test_tui_recovers_unfinished_tool_after_reconciliation_failure(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, description="Record result", source='show "saved result"')],
                     [fakes.say("Back in business.")]]
    setup = """
finish = run.History.finish_turn
def fail_once(self, **args):
    run.History.finish_turn = finish
    raise run.HistoryError('Cannot reconcile transcript notes')
run.History.finish_turn = fail_once
"""
    with terminal_client(setup=setup) as (send, expect):
        send(b"Start.\r")
        expect(b"Cannot reconcile transcript notes")
        assert len(server.requests) == 1
        send(b"Continue.\r")
        expect(b"Back in business.")
    assert len(server.requests) == 2
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert sum(row["type"] == "tool_call" for row in history_events(directory)) == 1
    items = server.requests[-1]["input"]
    outputs = [item["output"] for item in items if item.get("type") == "function_call_output"]
    assert len(outputs) == 1 and "saved result" in outputs[0]
    assert items[-1]["content"][0]["text"] == "Continue."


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
    monkeypatch.setattr(sys, "argv", ["firmhand", "--tui"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("Hello\n"))
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2
    assert "use --chat" in capsys.readouterr().err


def test_tui_theme_reports_cannot_echo_onto_shell_screen(launch, monkeypatch):
    from contextlib import contextmanager
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal

    echo = True
    writes = []

    @contextmanager
    def raw_mode():
        nonlocal echo
        previous, echo = echo, False
        try:
            yield
        finally:
            echo = previous

    class Output(DummyOutput):
        def write_raw(self, data):
            if data.startswith("\x1b[?2031"):
                writes.append((data, echo))
            if data == "\x1b[?2031$p":
                keys.send_text("\x1b[?2031;2$y")

    with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
        monkeypatch.setattr(keys, "raw_mode", raw_mode)
        with Terminal(list) as client:
            keys.send_text("\x04")
            assert client.closed.wait(3)
    assert writes == [("\x1b[?2031$p", False), ("\x1b[?2031h", False), ("\x1b[?2031l", False)]
    assert echo


def test_tui_exit_without_message(launch, tmp_path):
    server, store = launch
    with terminal_client():
        pass
    assert not server.requests
    store.access_token.assert_not_called()
    assert not (tmp_path / ".firmhand" / "sessions").exists()


def test_resume_screen_hides_composer_and_reveals_history_at_once(launch, tmp_path, monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    from firmhand.host.terminal import Terminal

    class Output(DummyOutput):
        columns = 96

        def get_size(self):
            return Size(rows=24, columns=self.columns)

    out = Output()
    with (create_pipe_input() as keys, create_app_session(input=keys, output=out),
          Terminal(list, resuming=True) as client):
        def frame():
            screen = client.app.renderer.last_rendered_screen
            if screen is None:
                return ""
            return "\n".join("".join(screen.data_buffer[y][x].char for x in range(out.columns)) for y in range(24))

        def expect(text):
            wait_until(lambda: text in frame(), timeout=3, what=text)
            return frame()

        folder = tmp_path / ".llm/tapes/history"
        folder.mkdir(parents=True)
        (folder / "first.tape.jsonl").write_bytes(b"x" * 1024)
        client.session(tmp_path)
        progress = client.resume
        progress.verifying(307)
        rows = expect("Verifying session history")
        assert "Resuming session " + tmp_path.name in rows and "307 turns · 1 KB of history" in rows
        assert "Ask anything" not in rows and "? for shortcuts" not in rows
        assert not client.app.renderer.last_rendered_screen.show_cursor
        assert client.editor.input_window not in client.app.layout.visible_windows
        keys.send_text("/new\rignore me\r\x1b[200~pasted\x1b[201~\r\x06")
        out.columns = 48
        progress.started -= 11
        progress.verified()
        rows = expect("Reconstructing conversation")
        assert "Session history verified" in rows and "11s" in rows and "Large sessions" in rows
        progress.reconstructed()
        expect("Conversation reconstructed")
        assert not client.switch and not client.queued and not client.editor.buffer.text and not client.editor.finding

        original = client._message

        def render(text):
            if text == "Next reply":
                assert "Old reply" not in expect("1 / 2")
            original(text)

        monkeypatch.setattr(client, "_message", render)
        timeline = [{"kind": "assistant", "text": text} for text in ("Old reply", "Next reply")]
        client.messages.put(None)
        client.resume_prompt({"timeline": timeline, "meta": {"turn": 307}, "fork_turn": 307, "unfinished": True})
        rows = expect("End of saved history")
        assert "Old reply" in rows and "Unfinished turn" in rows and "Ask anything" in rows
        assert "Resuming session" not in rows and "Esc to cancel" not in rows
        monkeypatch.setattr(client, "_message", original)
        keys.send_text("Continue.\r")
        wait_until(lambda: not client.messages.empty(), timeout=3)
        assert client.prompt() == run.Message("Continue.")


@pytest.mark.parametrize("key, method", [("\x1b", "process"), ("\x04", "tape:verify")])
def test_resume_cancellation_interrupts_history_wait(launch, tmp_path, monkeypatch, key, method):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    server, _ = launch
    server.script = [[fakes.say("Saved reply.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = history_events(directory)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--tui", "--resume", directory.name, "Not sent."])
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    wait = run.mlldlive.Request.wait
    cancelled = []

    def interrupt(request, timeout_s, event=None, on_wait=None):
        if request.method == method and on_wait:
            keys.send_text(key)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    on_wait(request.done, deadline)
                except run.EndChat:
                    cancelled.append(method)
                    raise
                time.sleep(0.01)
            pytest.fail("resume did not stop")
        return wait(request, timeout_s, event, on_wait)

    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        monkeypatch.setattr(run.mlldlive.Request, "wait", interrupt)
        assert run.main() == 0
    assert cancelled == [method]
    assert history_events(directory) == before and len(server.requests) == 1


def test_resume_checks_session_before_revealing_prompt(launch, tmp_path, monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal

    server, _ = launch
    server.script = [[fakes.say("Saved reply.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = history_events(directory)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--tui", "--resume", directory.name])
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True)
    prompt = Terminal.prompt
    replies = []

    def leave(client):
        assert client.resume is None
        replies.extend(client.replies)
        keys.send_text("\x04")
        return prompt(client)

    monkeypatch.setattr(Terminal, "prompt", leave)
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        with monkeypatch.context() as change:
            change.setattr(run.History, "replay", Mock(side_effect=run.HistoryError("Cannot read history")))
            with pytest.raises(run.Stop, match=f"{directory.name} .*Verifying session history.*Cannot read history"):
                run.main()
        assert not replies
        assert run.main() == 0
    assert replies == ["Saved reply."]
    assert history_events(directory) == before and len(server.requests) == 1


def test_tui_resume_from_tape(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Previous answer.")], [fakes.say("Resumed.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    with terminal_client("--resume", directory.name) as (send, expect):
        expect(b"End of saved history")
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    transcript = directory / "transcript.json"
    transcript.write_text('{"items": []}')
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Fresh start."])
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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
    from firmhand.host.terminal import context_line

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
    from firmhand.host import terminal as terminal_ui

    monkeypatch.setenv("FIRMHAND_HOME", str(tmp_path / ".firmhand"))
    monkeypatch.setattr(terminal_ui.style, "_asked", ["dark"])
    monkeypatch.setattr(terminal_ui.tui, "mouse_capture", [True])
    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          terminal_ui.Terminal(list) as client):
        editor = client.editor
        keys.send_text("/theme\r")
        wait_until(lambda: client.picker_kind == "/theme", timeout=3)
        keys.send_text("\x1b[B\r")
        wait_until(lambda: client.theme_setting == "dark", timeout=3)
        keys.send_text("/theme light\r")
        wait_until(lambda: client.palette == terminal_ui.style.PALETTES["light"], timeout=3)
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
        restored = terminal_ui.Terminal(list)
        assert restored.editor.vim and not restored.app.mouse_support()
        assert restored.renderer.thinking == "full" and restored.theme_setting == "auto"
        restored._preference("/vim", "off")
        restored._preference("/mouse", "on")
        assert not restored.editor.vim and restored.app.mouse_support()
        restored._preference("/theme", "light")
        restored._preference("/theme", "invalid")
        restored._preference("/thinking", "invalid")
        assert terminal_ui.session.load_settings() == {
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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
        settings = tmp_path / ".firmhand" / "config.json"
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


def test_sent_messages_reflow_when_the_terminal_itself_changes_width(monkeypatch):
    import os
    from rich.console import Console
    from firmhand import tui, ui

    monkeypatch.setenv("TERM", "xterm-256color")

    width = 112
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.setattr(os, "get_terminal_size", lambda fd=1: os.terminal_size((width, 80)))
    log = tui.ScreenLog()
    console = Console(file=log, force_terminal=True, highlight=False, markup=False)
    scrollback = tui.LogConsole(console, log)
    renderer = ui.Renderer(console, live=True)
    control = tui.LogControl(log)
    control.create_content(112, 80)
    question = "Does the session retry the request if the model stops responding while running a long script?"
    reply = "The recorded script finished successfully and the next request should see the saved output."
    image = "clipboard-123456789-123456789-123456789-123456789.png"
    renderer.user(question, [image])
    renderer.reply(reply)
    desktop = log._count()
    for width in (46, 112, 39):
        # Rich sees the new PTY size before prompt_toolkit asks for the next frame.
        frame = control.create_content(width, 80)
        rows = ["".join(text for _, text in frame.get_line(i)) for i in range(frame.line_count)]
        assert max(map(tui.get_cwidth, rows)) <= width, rows
        assert (log._count() > desktop) == (width < 112)
        text = "".join("".join(rows).replace("│", "").split())
        for item in (question, image, reply):
            assert "".join(item.split()) in text
    assert scrollback.console.width == 39
    renderer.user(question)
    renderer.reply(reply)
    assert max(tui.get_cwidth(log.plain(i)) for i in range(log._count())) <= 39