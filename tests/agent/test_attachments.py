import io
import json
import os
from pathlib import Path

import fakes
from firmhand.host import driver as run
from .support import history_events, terminal_client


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
    from firmhand.host import terminal as terminal_ui

    data = b"GIF89atest"
    monkeypatch.setattr(terminal_ui.inputs, "clipboard_image", lambda: data)
    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          terminal_ui.Terminal(list) as client):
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
    script = (run.AGENT_DIR / "history.mld").read_text()
    with run.conversation(os.environ["FIRMHAND_MLLD_BIN"], directory) as history:
        assert history.replay(script, None)["items"] == fakes.transcript(directory)
