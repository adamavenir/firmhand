import subprocess
import threading
from types import SimpleNamespace

import pytest

from firmhand.host import activity


def observed(text):
    return activity.label(activity.observe(activity.parse(text), 10, 1))


def test_counts_jobs_without_wrappers_helpers_or_unrelated_processes():
    assert observed("""
      10 1 S /opt/bin/mlld
      11 10 S /bin/sh
      12 11 S claude
      13 12 S /bin/zsh
      14 13 S rg
      15 10 S node
      16 15 S /opt/bin/claude
      17 10 S -bash
      18 17 S cargo
      19 18 S rustc
      20 1 S codex
      21 10 S sh
    """) == "2 agents: claude ×2 · 1 process: cargo"


def test_agent_under_a_build_tool_and_plain_runtime():
    assert observed("10 1 S mlld\n11 10 S make\n12 11 S codex\n13 10 S python3.12") == \
        "1 agent: codex · 1 process: python3.12"


def test_exited_children_are_not_live_work():
    idle = """
      10 1 Ss mlld
      11 10 Z <defunct>
      12 10 Z+ claude
      13 10 X sleep
    """
    assert observed(idle) == ""
    assert observed(idle + "14 10 S+ sleep") == "1 process: sleep"
    assert observed(idle + "14 10 R unknown-name!") == "1 process: other"


def test_recycled_missing_and_cyclic_processes_are_ignored():
    assert observed("10 2 S mlld\n11 10 S claude") == ""
    assert observed("11 10 S claude") == ""
    assert observed("10 1 S mlld\n11 12 S cargo\n12 11 S cargo") == ""


@pytest.mark.parametrize("comm, name", [
    ("npm exec tool --token SECRET", "npm"), ("/bin/tool /private/SECRET", "other"), ("node: worker", "node"),
    ("\x1b[31mred", "other"), ("x" * 25, "other"), ("", "other"), ("-zsh", "zsh")])
def test_names_are_safe_and_bounded(comm, name):
    assert activity.safe_name(comm) == name


def test_label_is_bounded():
    assert activity.label([(False, name, i) for i, name in enumerate("abcde")]) == "5 processes: a, b, c, +2 more"


def test_poll_clears_after_failure_and_does_not_sample_without_a_workspace(monkeypatch):
    changes = []
    monitor = activity.Monitor(threading.Event(), lambda: changes.append(monitor.text))
    monkeypatch.setattr(activity.os, "getpid", lambda: 1)
    calls = []

    def run(argv, **options):
        calls.append(argv)
        if len(calls) > 1:
            raise subprocess.TimeoutExpired(argv, 1)
        return SimpleNamespace(stdout=b"10 1 S mlld\n11 10 S claude\n")

    monkeypatch.setattr(activity.subprocess, "run", run)
    monitor.poll()
    assert not calls
    monitor.pid = lambda: 10
    monitor.poll()
    monitor.poll()
    assert changes == ["1 agent: claude", ""]
    assert calls[0][1:] == ["-axo", "pid=,ppid=,stat=,comm="]


def test_tui_line_appears_only_with_activity(launch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from repl_driver import wait_until
    from firmhand.host.terminal import Terminal

    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          Terminal(list) as client):
        def shown():
            screen = client.app.renderer.last_rendered_screen
            return screen and any("Running now · 1 agent: claude" in
                                  "".join(row[x].char for x in range(80)) for row in screen.data_buffer.values())

        assert not shown()
        client.workspace_jobs.text = "1 agent: claude"
        client.app.invalidate()
        wait_until(shown, timeout=3)
        client.workspace_jobs.text = ""
        client.app.invalidate()
        wait_until(lambda: not shown(), timeout=3)


def test_four_native_agent_families():
    assert observed("10 1 S mlld-cli\n11 10 S pi\n12 10 S claude\n13 10 S codex\n14 10 S agy") == \
        "4 agents: agy, claude, codex, +1 more"


def test_conversation_wrappers_show_the_actual_participants_not_helpers():
    assert observed("""
      10 1 S mlld
      11 10 S firmhand
      12 11 S python3
      13 12 S claude
      14 13 S rg
      15 11 S codex
      16 11 S helper
    """) == "2 agents: claude, codex"
    assert observed("10 1 S mlld\n11 10 S firmhand\n12 11 S mlld\n13 12 S rg") == "1 agent: firmhand"


@pytest.mark.skipif(not activity.sys.platform.startswith(("darwin", "linux")), reason="requires POSIX ps")
def test_workspace_descendant_is_visible_until_it_exits():
    import sys

    from repl_driver import wait_until

    monitor = activity.Monitor(threading.Event(), lambda: None)
    script = "import subprocess; subprocess.run(['sleep', '10'])"
    with subprocess.Popen([sys.executable, "-c", script], start_new_session=True) as child:
        host = SimpleNamespace(_live=SimpleNamespace(proc=child))
        monitor.pid = lambda: activity.workspace_pid(host)
        try:
            wait_until(lambda: monitor.poll() or monitor.text == "1 process: sleep", timeout=3)
        finally:
            activity.os.killpg(child.pid, 15)
            child.wait(timeout=3)
    monitor.poll()
    assert not monitor.text


def test_agent_badge_follows_the_script_not_a_lingering_process(monkeypatch):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host import terminal

    monkeypatch.setattr(terminal.style, "detect", lambda *args: "dark")
    root = (activity.os.getpid(), "mlld")
    table = {10: root, 11: (10, "claude"), 12: (10, "cargo")}
    monkeypatch.setattr(activity, "snapshot", lambda: table)
    with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
        screen = terminal.Terminal(list)
        monitor = screen.workspace_jobs
        monitor.pid = lambda: 10
        event = dict(id="one", source='show "claude"', title="Review files")
        screen.event("script", event)
        assert "[agent" not in "".join(t for _, t in screen.activity())
        monitor.poll()
        assert "[agent: claude] Review files" in "".join(t for _, t in screen.activity())
        table[13] = (10, "codex")
        monitor.poll()
        del table[13]
        monitor.poll()
        assert "codex" not in monitor.text
        screen.event("outcome", dict(id="one", failed=True, output="error"))
        screen.event("script", dict(event, id="two", title="Build"))
        monitor.poll()
        screen.event("outcome", dict(id="two", failed=False, output="ok"))
        group = screen.tools[-1].group
        text = group.render().plain
        assert "[agents: claude, codex] Review files" in text and " · failed" in text
        assert "2  Build" in text and text.count("[agent") == 1
        assert screen.tools[0].title == "Review files" and "agents" not in event
        screen.scrollback.reflow(40)
        assert "[agents:" in group.render().plain
        screen._tool_event("script", dict(event, id="archived"), replay=True)
        assert screen.tools[-1].display_title == "Review files"


def test_sample_crossing_a_script_boundary_is_not_attributed(monkeypatch):
    monitor = activity.Monitor(threading.Event(), lambda: None)
    monitor.pid = lambda: 10
    first = monitor.begin("first")

    def sample():
        monitor.end("first")
        monitor.begin("second")
        return {10: (activity.os.getpid(), "mlld"), 11: (10, "claude")}

    monkeypatch.setattr(activity, "snapshot", sample)
    monitor.poll()
    assert not first.badge and not monitor.current.badge


def test_badge_shows_per_harness_peak_not_samples_and_freezes_at_end(monkeypatch):
    monitor = activity.Monitor(threading.Event(), lambda: None)
    monitor.pid = lambda: 10
    table = {10: (activity.os.getpid(), "mlld"), 11: (10, "claude"), 12: (10, "claude")}
    monkeypatch.setattr(activity, "snapshot", lambda: table)
    first = monitor.begin("first")
    monitor.poll()
    monitor.end("skipped")
    monitor.poll()
    assert first.badge == "[agents: claude ×2] "
    del table[12]
    monitor.poll()
    assert monitor.text == "1 agent: claude"
    monitor.end()
    table[13] = (10, "codex")
    monitor.poll()
    assert first.badge == "[agents: claude ×2] "
    assert monitor.current is None
