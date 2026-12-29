import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import chat, chat_command, history_events, replay_screen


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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = fakes.transcript(directory)
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Fourth?"])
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
            self.tool_status = "ok"
            return "First finished."
        raise KeyboardInterrupt

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    assert chat(monkeypatch, "Do all three.\nDo not send.\n") == 130
    assert "scripts may have made changes" in capsys.readouterr().err
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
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
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == before
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Review the changes."])
    assert run.main() == 0
    assert [i for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"] == results
    assert started == [1, 2] and len(server.requests) == 2
    assert fakes.meta(directory)["tool_calls"] == 2
    assert fakes.meta(directory)["model_calls"] == 2
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 2 and len(server.requests) == 2
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Review."])
    assert run.main() == 0
    outputs = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert "first" in outputs[0] and "Interrupted" in outputs[1] and "Not started" in outputs[2]
    assert not Path("unexpected").exists() and len(server.requests) == 3


@pytest.mark.skipif(os.name == "nt", reason="POSIX SIGINT")
def test_interrupt_while_recording_result_keeps_it(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)], [fakes.say("Done.")]]
    record = run.History.result

    def interrupt(self, key, plan):
        if key == "call_mlld_1":
            signal.raise_signal(signal.SIGINT)
        return record(self, key, plan)

    monkeypatch.setattr(run.History, "result", interrupt)
    tool = Mock(return_value="Saved.")
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    previous = signal.getsignal(signal.SIGINT)
    assert run.main() == 130
    assert signal.getsignal(signal.SIGINT) == previous
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Continue."])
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
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--chat"])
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 3
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_terminal_interrupt_does_not_reuse_account_override(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Start.")], [fakes.call("mlld", 1, source="show 1")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    store.load.return_value = {"active": "second"}

    def interrupt(*args):
        store.load.return_value = {"active": "third"}
        raise KeyboardInterrupt

    monkeypatch.setattr(run.Driver, "tool_mlld", interrupt)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--chat", "--resume", directory.name, "--allow-account-change"])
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
original = run.Driver.tool_mlld
def stop(self, args, number):
    if number == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    return original(self, args, number)
run.Driver.tool_mlld = stop
""")
    proc = subprocess.run(cmd, input=b"Run the batch.\n", timeout=15)
    assert proc.returncode == -signal.SIGKILL
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert len(server.requests) == 1
    pending = replay_screen(directory)
    assert pending["unfinished"] and pending["fork_turn"] == 0
    assert pending["previous"]["turn"] == 1 and pending["meta"]["tool_calls"] == 2
    assert pending["saved_len"] == 1 and pending["tail_count"] == len(pending["items"]) - 1
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Review."])
    assert run.main() == 0
    outputs = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert "finished" in outputs[0] and "unknown" in outputs[1] and "Not started" in outputs[2]
    assert len(server.requests) == 2 and fakes.meta(directory)["model_calls"] == 2
    assert fakes.meta(directory)["tool_calls"] == 2
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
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
run.Driver.tool_mlld = stop
""")
    proc = subprocess.run(cmd, input=b"Start.\nRun them.\n", timeout=15)
    assert proc.returncode == -signal.SIGKILL
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    pending = replay_screen(directory)
    assert pending["fork_turn"] == 1 and pending["recovery"]["turn"] == 2
    before = history_events(directory)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Review."])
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
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name, "--turn", "2"])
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
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["tool_calls"] == 1
    events = history_events(directory, conversation=True)
    assert [e["type"] for e in events] == ["message", "assistant_turn", "tool_call", "tool_result",
                                          "tool_failed", "tool_failed", "message", "message", "assistant_turn"]
    before = fakes.transcript(directory)
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == before


def test_workspace_result_reports_steering_before_next_tool(launch, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2, 3)], [fakes.say("Redirected.")]]
    waiting = []

    def tool(self, args, number):
        assert number == 1
        waiting.append(["Report instead."])
        return "First finished."

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    assert chat(monkeypatch, "Start.\n") == 0
    assert len(server.requests) == 2 and updates[0]["steer"] == ["Report instead."]
    context = server.requests[1]["input"]
    results = [item for item in context if item.get("type") == "function_call_output"]
    assert [r["call_id"] for r in results] == ["call_mlld_1", "call_mlld_2", "call_mlld_3"]
    assert results[0]["output"] == "First finished."
    assert all("Not started" in r["output"] and "redirected" in r["output"] for r in results[1:])
    assert context[-1]["content"][0]["text"] == "Report instead."


def test_recover_redirected_batch(launch, monkeypatch, tmp_path):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2, 3)], [fakes.say("Recovered.")]]
    waiting = []
    original = run.History.result

    def tool(self, args, number):
        assert number == 1
        waiting.append(["Redirect."])
        return "Finished."

    def stop_after_skip(self, key, plan):
        result = original(self, key, plan)
        if plan["event"]["kind"] == "skipped":
            raise run.HistoryError("lost acknowledgement")
        return result

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    monkeypatch.setattr(run.History, "result", stop_after_skip)
    assert chat(monkeypatch, "Start.\n") == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert run.main(["--resume", directory.name, "-p", "continue"]) == 0
    items = server.requests[-1]["input"]
    first, second, third = [i["output"] for i in items if i.get("type") == "function_call_output"]
    assert first == "Finished." and "redirected" in second and "Not started" in third
    assert fakes.meta(directory)["tool_calls"] == 1


def test_steering_at_last_tool_after_edit_resets_turn_budget(launch, tmp_path, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Done.")]]
    monkeypatch.setitem(run.agent.DEFAULT_CONFIG, "max_turns", 1)
    waiting = []

    def tool(self, args, number):
        (self.host.h / "transcript.json").write_text('{"items": []}')
        waiting.append(["One.", "Two."])
        return "Saved."

    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    assert chat(monkeypatch, "Start.\n") == 0
    assert len(server.requests) == 2
    assert set(updates[0]) == {"turn", "replace", "steer"}
    context = server.requests[-1]["input"]
    assert [i["content"][0]["text"] for i in context if i.get("role") == "user"] == ["One.", "Two."]
    assert sum(i.get("output") == "Saved." for i in context) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["model_calls"] == 2


def test_steering_before_dispatch_checks_login_before_recording(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    execute = Mock(side_effect=AssertionError("started a redirected call"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)

    def steer():
        store.load.return_value = {"active": "different"}
        return ["Do not send."]

    monkeypatch.setattr(run, "read_steering", steer)
    assert chat(monkeypatch, "Start.\n") == 1
    assert "login changed" in capsys.readouterr().err
    execute.assert_not_called()
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "Do not send." not in json.dumps(history_events(directory))
    assert "Do not send." not in json.dumps(fakes.transcript(directory))


def test_steering_before_first_tool_applies_only_to_that_batch(launch, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.call("mlld", 2, source="show 2")],
                     [fakes.say("Done.")]]
    waiting = [["Change course."]]
    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    execute = Mock(return_value="Result.")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    assert chat(monkeypatch, "Start.\n") == 0
    assert execute.call_count == 1 and execute.call_args.args[0]["source"] == "show 2"
    assert [u.get("steer") for u in updates] == [["Change course."], None]
    assert json.dumps(server.requests[-1]["input"]).count("Change course.") == 1


def test_piped_followups_do_not_steer_tool_batch(launch, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", i, source=f"show {i}") for i in (1, 2)], [fakes.say("First.")],
                     [fakes.say("Second.")]]
    execute = Mock(return_value="Result.")
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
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
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    monkeypatch.setattr(run, "read_steering", lambda: waiting.pop() if waiting else [])
    assert chat(monkeypatch, "Start.\n") == 0
    execute.assert_called_once()
    assert len(server.requests) == 4 and store.access_token.call_count == 3
    assert server.requests[2] == server.requests[3]
    assert json.dumps(server.requests[3]["input"]).count("Report the result.") == 1
