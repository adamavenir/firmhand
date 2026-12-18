"""Tool summaries count mlld scripts, regardless of the commands inside them."""
from __future__ import annotations

import io

import pytest
from rich.console import Console
from rich.text import Text

from firmhand import ui


@pytest.mark.parametrize("source", [
    'show "hello"',
    'const @text = <README.md>\nshow @text',
    'run cmd { ls }\nrun cmd { cat README.md }\nrun cmd { rg test src }',
    'run cmd { echo hello }\nrun cmd { make test }',
])
@pytest.mark.parametrize("active", [False, True])
def test_summary_counts_scripts_not_shell_commands(source, active):
    verb, suffix = ("Running", "…") if active else ("Ran", "")
    assert ui.summary_text([source], active).plain == f"{verb} 1 mlld script{suffix}"
    assert ui.summary_text([source, source], active).plain == f"{verb} 2 mlld scripts{suffix}"


@pytest.mark.parametrize("stopped", [False, True])
def test_replayed_scripts_have_the_same_summary_as_live_scripts(stopped):
    def renderer():
        buf = io.StringIO()
        r = ui.Renderer(Console(file=buf, width=100, highlight=False), live=True)
        return r, buf

    args = {"source": 'show "hello"', "description": "Show a greeting"}
    live, live_buf = renderer()
    live.tool_start("mlld", args)
    if stopped:
        live.interrupted()
    else:
        live.tool_end("mlld", args, "hello\n[exit 0, 0.1s]")
        live.close_turn(Text("done"))

    replay, replay_buf = renderer()
    entry = {"kind": "mlld", "args": args}
    if stopped:
        entry["stopped"] = True
        replay.replay(entry)
        replay.interrupted()
    else:
        entry["result"] = {"exit_code": 0, "duration_s": 0.1, "output": "hello"}
        replay.replay(entry)
        replay.close_turn(Text("done"))

    expected = "Ran 1 mlld script" + (" · stopped" if stopped else "")
    for buf in (live_buf, replay_buf):
        assert expected in buf.getvalue()
        assert "shell command" not in buf.getvalue()


def test_command_warnings_survive_folding_and_replay_without_marking_script_failed():
    args = {"source": "run cmd { false }"}
    for replay in (False, True):
        buf = io.StringIO()
        renderer = ui.Renderer(Console(file=buf, width=100, highlight=False), live=True)
        if replay:
            result = {"exit_code": 0, "duration_s": 0.1, "command_failures": [1]}
            renderer.replay({"kind": "mlld", "args": args, "result": result})
        else:
            renderer("tool_start", {"name": "mlld", "args": args})
            renderer("tool_end", {"name": "mlld", "args": args, "result": "[exit 0, 0.1s]", "command_failures": [1]})
        renderer.close_turn(Text("done"))
        assert "Ran 1 mlld script · 1 command failed (exit 1)" in buf.getvalue()
