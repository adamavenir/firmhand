import json
from pathlib import Path

import pytest

import fakes
from firmhand.host import driver as run
from .support import history_events, replay_screen, terminal_client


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
    assert not list((tmp_path / ".firmhand" / "sessions").glob("*"))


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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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
    from firmhand.host import terminal as terminal_ui

    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          terminal_ui.Terminal(list) as client):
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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
run.Driver.tool_mlld = tool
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    with terminal_client("--resume", directory.name) as (send, expect):
        assert b"protectedValue" not in expect(b"End of saved history")
        send(b"/tool 1\r")
        assert b"protectedValue" not in expect(b"withheld: secret")
        send(b"/export protected.html\r")
        expect(b"protected.html")
        page = Path("protected.html").read_text()
        assert "show 42" in page and "[withheld: secret]" in page and "protectedValue" not in page
    assert len(server.requests) == 2


@pytest.mark.parametrize("replay", [False, True])
def test_consecutive_scripts_fold_without_losing_numbered_details(launch, replay):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal

    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          Terminal(list) as screen):
        def visible():
            return "\n".join(screen.log.plain(i) for i in range(len(screen.log.lines)))

        def script(number):
            screen._tool_event("script", dict(id=str(number), title=f"Read file {number}", source=f"show {number}"),
                               replay=replay)
            screen._tool_event("outcome", dict(id=str(number), failed=False, output=f"result-{number}"), replay=replay)

        script(1)
        script(2)
        if not replay:
            screen.event("usage", dict(turn=2, input_tokens=10, output_tokens=5))
        script(3)
        script(4)
        assert "1–4  Ran 4 mlld scripts" in visible()
        assert "Read file" not in visible() and "result-" not in visible()
        screen.expand_last()
        for n in range(1, 5):
            assert f"Read file {n}" in visible() and f"show {n}" in visible() and f"result-{n}" in visible()
        screen.expand_last()
        assert "Ran 4 mlld scripts" in visible() and "result-" not in visible()
        screen.event("commentary", {"text": "Now for the next files."})
        script(5)
        script(6)
        assert "5–6  Ran 2 mlld scripts" in visible()
        screen._toggle_tool("3")
        assert "show 3" in visible() and "result-3" in visible() and visible().count("result-") == 1
        assert "5–6  Ran 2 mlld scripts" in visible()
        screen._toggle_tool("3")
        screen.scrollback.reflow(60)
        assert "1–4  Ran 4 mlld scripts" in visible() and "5–6  Ran 2 mlld scripts" in visible()
        assert "show " not in visible()


def test_tool_entry_collapses_after_resize(monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host import terminal as terminal_ui

    monkeypatch.setattr(terminal_ui.style, "detect", lambda *args: "dark")
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        screen = terminal_ui.Terminal(list)

        def visible():
            return "\n".join(screen.log.plain(i) for i in range(len(screen.log.lines)))

        screen.event("script", {"id": "first", "title": "Check status", "source": "show 123"})
        screen.event("outcome", {"id": "first", "failed": True, "output": "[red]error\x1b]52;c;bogus\x07"})
        screen.event("script", {"id": "second", "title": "Try again", "source": "show 456"})
        assert "Running 2 mlld scripts" in visible() and "1 failed" in visible()
        assert "Try again" in "".join(text for _, text in screen.activity())
        assert "show 123" not in visible() and "error" not in visible()
        screen._toggle_tool("1")
        screen.scrollback.reflow(35)
        assert "show 123" in visible() and "[red]error" in visible()
        assert "bogus" not in visible() and "show 456" not in visible()
        screen._toggle_tool("1")
        screen.scrollback.reflow(90)
        assert "show 123" not in visible() and "error" not in visible()
        screen.event("outcome", {"id": "second", "failed": False, "output": "success"})
        assert "Ran 2 mlld scripts · 1 failed" in visible() and "Try again" not in visible()
