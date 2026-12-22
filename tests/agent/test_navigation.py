import json
import sys
from pathlib import Path

import fakes
from firmhand.host import driver as run
from .support import history_events, terminal_client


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
    assert sorted(fakes.meta(d)["turn"] for d in (tmp_path / ".firmhand" / "sessions").iterdir()) == [1, 2]


def test_tui_fork_turn(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say(answer)] for answer in ("First response.", "Second response.", "Branch response.")]
    root = tmp_path / ".firmhand" / "sessions"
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
    root = tmp_path / ".firmhand" / "sessions"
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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


def test_title_clipping_and_prompt_normalization(provider_call):
    lines = ["", "Short", "雪" * 81, "🌊" * 80, "🌊" * 81, "a" * 40 + " " + "b" * 60,
             "🌊" * 41 + " " + "b" * 60, "x" * 74 + ",;:- " + "y" * 10, "Title (branch)"]
    for line in lines:
        assert provider_call("renameTitle", module="./titles.mld", text=line) == run.session.clip_title(line)
        expected = run.session.clip_title(line.removesuffix(" (branch)"), 71) + " (branch)" if line else None
        assert provider_call("branchTitle", module="./titles.mld", title=line) == expected
    for end in ("\n", "\r", "\v", "\x1e", "\x85", "\u2028", "\u2029"):
        text = "\t  Name\u00a0\x1fthis\u200b\x07  chat  " + end + "Not part of the name"
        assert provider_call("promptTitle", module="./titles.mld", text=text) == "Name this chat"


def test_session_title_from_first_prompt(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("First answer.")], [fakes.say("Second answer.")]]
    first = "Explain the function that reads the settings and initializes the service for our environment"
    monkeypatch.setattr(sys, "argv", ["firmhand", "-p", first + "\nSecond line."])
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    title = json.loads((directory / "session.json").read_text())["title"]
    assert title == first.rsplit(" ", 2)[0] + "…" and len(title) <= 80
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Follow up."])
    assert run.main() == 0
    assert json.loads((directory / "session.json").read_text())["title"] == title
    assert "Second line." in json.dumps(server.requests[-1])
    assert len(server.requests) == 2


def test_rename_stays_local_between_prompts(launch, tmp_path, agent_mlld):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    from firmhand.host import terminal

    server, _ = launch
    directory = tmp_path / "session"
    directory.mkdir()
    (directory / "session.json").write_text("{}")
    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          terminal.Terminal(list) as screen):
        screen.session(directory)
        screen.rename = lambda text: run.rename_session(agent_mlld, directory, text)
        keys.send_text("/rename Project   review\r")
        wait_until(lambda: not screen.messages.empty(), timeout=3)
        screen.messages.put(None)
        assert screen.prompt() is None
        assert not screen.loading
    assert json.loads((directory / "session.json").read_text()) == {"title": "Project review"}
    assert not server.requests


def test_tui_rename_is_local_and_fork_is_independent(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("Ready to review.")], [fakes.say("Review complete.")]]
    root = tmp_path / ".firmhand" / "sessions"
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
