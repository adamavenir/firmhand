import json
import os
import sys
import time
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import history_events, replay_screen


def test_resume_from_tape_with_refresh(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    tool = Mock(return_value="from tool")
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) == 3:
            return fakes.send_json(handler, 401, {"error": {"code": "expired"}})
        time.sleep(0.08)  # Make loss of the earlier latency observable after resuming.
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("First.")], [], [fakes.say("Second.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert directory.name in capsys.readouterr().err
    before = fakes.transcript(directory)
    (directory / "transcript.json").unlink()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Explain."])
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "Second."
    assert server.requests[2] == server.requests[3]
    assert server.requests[2]["prompt_cache_key"] == server.requests[0]["prompt_cache_key"]
    after = fakes.transcript(directory)
    assert after[:len(before)] == before
    assert server.requests[2]["input"][-1] == after[len(before)]
    assert after[len(before)]["content"][0]["text"] == "Explain."
    meta = fakes.meta(directory)
    assert meta["turn"] == meta["model_calls"] == 3
    assert meta["input_tokens"] == 3004 and meta["output_tokens"] == 150 and meta["tool_calls"] == 1
    rows = [json.loads(line) for line in (directory / "log" / "journal.jsonl").read_text().splitlines()]
    calls = [row for row in rows if row["kind"] == "model_call"]
    assert [row["turn"] for row in calls] == [1, 2, 3]
    assert meta["model_latency_s"] == round(sum(row["latency_s"] for row in calls), 1) >= 0.3
    checkpoints = [e["payload"]["data"] for e in history_events(directory) if e["type"] == "firmhand.context"]
    cost = 0
    for checkpoint in checkpoints:
        usage = checkpoint["usage"]
        assert set(usage) == {"tokens", "totals", "cost"}
        cost = round(cost + usage["cost"], 6)
    assert meta["cost_usd"] == cost > 0
    store.access_token.assert_called_with(force_refresh=True)
    tool.assert_called_once()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == {"turn": 3, "items": after}


def test_resume_rejects_wrong_workspace_and_damaged_tape(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = fakes.transcript(directory)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Continue."])
    store.reset_mock()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(run.Stop, match="original working directory"):
        run.main()
    monkeypatch.chdir(tmp_path / "workspace")
    tape, = (directory / ".llm" / "tapes" / "history").glob("*.tape.jsonl")
    tape.write_bytes(tape.read_bytes().replace(b"Compute a number.", b"Other task."))
    with pytest.raises(run.HistoryError):
        run.main()
    assert before == fakes.transcript(directory)
    assert len(server.requests) == 1
    store.access_token.assert_not_called()


def test_resume_checks_saved_turn_before_changing_history(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("First.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = history_events(directory)
    meta = fakes.meta(directory)
    meta["turn"] += 1
    run.agent.write_json(directory / ".state" / "meta.json", meta)
    store.reset_mock()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Not sent."])
    with pytest.raises(run.Stop, match="disagree"):
        run.main()
    assert history_events(directory) == before and fakes.meta(directory) == meta
    store.access_token.assert_not_called()


def test_resume_preserves_context_edits_without_restoring_secret_results(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch

    def tool(self, args, number):
        self.tool_security = {"secret": True}
        return "private example output"

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("First.")], [fakes.say("Second.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    context = fakes.transcript(directory)
    context[0]["content"][0]["text"] = "Edited."
    (directory / "transcript.json").write_text(json.dumps({"items": context}))
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Explain."])
    assert run.main() == 0
    assert server.requests[2]["input"][0]["content"][0]["text"] == "Edited."
    assert "private example output" not in json.dumps(server.requests[2])
    assert "private example output" not in json.dumps(history_events(directory))
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_resume_does_not_reintroduce_failed_followup(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.say("First.")], [], [fakes.say("Second.")]]
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 429, {})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    argv = ["firmhand", "--resume", directory.name, "-p"]
    monkeypatch.setattr(sys, "argv", argv + ["Unsent follow-up."])
    assert run.main() == 1
    monkeypatch.setattr(sys, "argv", argv + ["New request."])
    assert run.main() == 0
    assert "Unsent follow-up." not in json.dumps(server.requests[2])
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_sessions_offline_workspace_only(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    server.script = [[fakes.say("Private answer.")]]
    assert run.main() == 0
    capsys.readouterr()
    root = tmp_path / ".firmhand" / "sessions"
    directory, = root.iterdir()
    (directory / "transcript.json").unlink()
    (root / "20000101-100000-123456").symlink_to(directory, target_is_directory=True)
    damaged = root / "20000101-100001-123456"
    (damaged / ".state").mkdir(parents=True)
    (damaged / ".state" / "meta.json").write_text("not valid")
    (damaged / "session.json").write_text(json.dumps({"cwd": os.getcwd(), "id": damaged.name}))
    store.reset_mock()
    store.has_login.return_value = False
    monkeypatch.setattr(sys, "argv", ["firmhand", "--sessions"])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == [
        {"id": directory.name, "title": "Compute a number.", "turn": 1, "status": "done"}]
    path = directory / "session.json"
    info = json.loads(path.read_text())
    del info["title"]
    path.write_text(json.dumps(info))
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == [{"id": directory.name, "title": "", "turn": 1, "status": "done"}]
    monkeypatch.chdir(tmp_path)
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out) == []
    store.has_login.assert_not_called()
    assert len(server.requests) == 1


def test_fork_offline_then_continue_independently(launch, tmp_path, monkeypatch, capsys):
    # Even an explicit enclosing project should not own these conversations.
    config = tmp_path / "mlld-config.json"
    config.write_text("{}")
    server, store = launch
    monkeypatch.setattr(run.agent.Agent, "__init__", Mock(side_effect=AssertionError("Python agent created")))
    image = tmp_path / "workspace" / "example.gif"
    image.write_bytes(b"GIF89a")

    def edit(self, args, number):
        edited = {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": str(image)}]}
        (self.host.h / "transcript.json").write_text(json.dumps({"items": [edited]}))
        return "finished"

    monkeypatch.setattr(run.Driver, "tool_mlld", edit)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Original path.")], [fakes.say("New path.")]]
    assert run.main() == 0
    capsys.readouterr()
    root = tmp_path / ".firmhand" / "sessions"
    parent, = root.iterdir()
    before = fakes.transcript(parent)
    image.write_bytes(b"workspace changed since turn 1")
    store.reset_mock()
    store.has_login.return_value = False
    monkeypatch.setattr(sys, "argv", ["firmhand", "--fork", parent.name, "--turn", "1"])
    assert run.main() == 0
    child = root / capsys.readouterr().out.strip()
    for folder in (parent, child):
        assert json.loads((folder / "mlld-config.json").read_text()) == {}
        assert list((folder / ".llm/tapes/history").glob("*.tape.jsonl"))
    assert not (tmp_path / ".llm/tapes/history").exists()
    assert config.read_text() == "{}"
    assert child != parent and child.is_dir()
    assert fakes.meta(child)["turn"] == fakes.meta(child)["tool_calls"] == 1
    assert fakes.meta(child)["input_tokens"] == 1000
    assert fakes.meta(child)["session_id"] != fakes.meta(parent)["session_id"]
    assert "Original path." not in json.dumps(fakes.transcript(child))
    assert image.read_bytes() == b"workspace changed since turn 1"
    assert not list((parent / ".llm" / "tapes").glob("branch-*"))
    store.has_login.assert_not_called()
    assert len(server.requests) == 2
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", child.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(child)
    store.has_login.return_value = True
    monkeypatch.setattr(run.Driver, "tool_mlld", Mock(side_effect=AssertionError("tool replayed")))
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", child.name, "-p", "Try something else."])
    assert run.main() == 0
    assert capsys.readouterr().out.strip() == "New path."
    assert "Original path." not in json.dumps(server.requests[-1])
    assert server.requests[-1]["input"][0]["content"][0]["image_url"].startswith("data:image/gif;base64,")
    assert server.requests[-1]["prompt_cache_key"] != server.requests[0]["prompt_cache_key"]
    assert fakes.meta(child)["input_tokens"] == 2002
    assert before == fakes.transcript(parent)
    for directory in (parent, child):
        monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
        assert run.main() == 0
        assert json.loads(capsys.readouterr().out) == {"turn": 2, "items": fakes.transcript(directory)}


def test_tape_usage_cannot_supply_host_metadata_on_resume_or_nested_fork(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("First.")], [fakes.say("Resumed.")], [fakes.say("Branched.")]]
    record = run.History.record

    def extra_fields(self, records):
        for row in records:
            if row.get("type") == "firmhand.context":
                row["data"]["usage"]["totals"].update(session_id="unexpected", mlld_session="unexpected",
                                                      mlld_store=True, cost_usd=999, tool_calls=42)
        record(self, records)

    with monkeypatch.context() as patch:
        patch.setattr(run.History, "record", extra_fields)
        assert run.main() == 0
    parent, = (tmp_path / ".firmhand" / "sessions").iterdir()
    restored = replay_screen(parent)
    assert restored["fork_turn"] == restored["previous"]["turn"] == 1
    assert restored["saved_len"] == len(restored["items"]) and restored["tail_count"] == 0
    assert restored["meta"]["status"] == "running" and restored["meta"]["finish_summary"] is None
    assert not restored["replace_pending"] and not restored["unfinished"]
    for fields in (restored["previous"]["totals"], restored["meta"]):
        assert not {"session_id", "mlld_session", "mlld_store", "cost_usd", "tool_calls"}.intersection(fields)
    binary = os.environ["FIRMHAND_MLLD_BIN"]
    child = run.fork_session(binary, parent, 1)
    nested = run.fork_session(binary, child, 1)
    info = json.loads((nested / "session.json").read_text())
    assert info["history_session"] == parent.name and info["forked_from"] == child.name and info["fork_turn"] == 1
    assert fakes.meta(nested)["status"] == "idle"
    assert len({fakes.meta(d)["session_id"] for d in (parent, child, nested)}) == 3
    for directory in (parent, nested):
        assert run.main(["--resume", directory.name, "-p", "Continue."]) == 0
        meta = fakes.meta(directory)
        assert meta["turn"] == meta["model_calls"] == 2 and meta["tool_calls"] == 0
        assert "mlld_session" not in meta and meta["cost_usd"] < 999
        assert server.requests[-1]["prompt_cache_key"] == meta["session_id"]
    assert server.requests[1]["prompt_cache_key"] == server.requests[0]["prompt_cache_key"]


def test_branch_title_and_cost_come_from_pinned_modules(launch, tmp_path, monkeypatch, agent_mlld):
    server, _ = launch
    server.script = [[fakes.say("Ready.")], [fakes.say("Done.")]]
    record = run.History.record

    def fractional_cost(self, records):
        for row in records:
            if row.get("type") == "firmhand.context":
                row["data"]["usage"]["cost"] = 0.0000004
        record(self, records)

    monkeypatch.setattr(run.History, "record", fractional_cost)
    assert run.main() == 0
    parent, = (tmp_path / ".firmhand" / "sessions").iterdir()
    for module in ("titles.mld", "usage.mld"):
        (parent / module).write_text('bail "not trusted"')
    assert run.main(["--resume", parent.name, "-p", "Continue."]) == 0
    before = history_events(parent)
    name = "🌊" * 90
    assert run.rename_session(agent_mlld, parent, name) == "Renamed: " + name[:79] + "…"
    child = run.fork_session(agent_mlld, parent, 2)
    nested = run.fork_session(agent_mlld, child, 2)
    for directory in (child, nested):
        assert run.session.info(directory)["title"] == name[:70] + "… (branch)"
        assert fakes.meta(directory)["cost_usd"] == 0.000001
    assert run.session.info(parent)["title"] == name[:79] + "…"
    run.session.set_title(parent, "")
    untitled = run.fork_session(agent_mlld, parent, 1)
    assert "title" not in json.loads((untitled / "session.json").read_text())
    assert fakes.meta(untitled)["cost_usd"] == 0
    assert history_events(parent) == before and len(server.requests) == 2


def test_fork_missing_turn_leaves_no_session(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Done.")]]
    assert run.main() == 0
    root = tmp_path / ".firmhand" / "sessions"
    directory, = root.iterdir()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--fork", directory.name, "--turn", "2"])
    with pytest.raises(run.HistoryError, match="No matching"):
        run.main()
    assert list(root.iterdir()) == [directory]
