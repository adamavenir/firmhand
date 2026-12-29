import contextlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import history_events, replay_screen


def test_history_replay_allows_long_reads_but_keeps_routine_timeout(tmp_path):
    history = run.History("mlld", tmp_path)
    verify, replay, call = Mock(), Mock(), Mock()
    verify.wait.return_value = {"result": {"verified": True, "files": ["history"]}}
    replay.wait.return_value = {"result": {"output": '{"turn": 307}'}}
    call.wait.return_value = {"result": {}}
    history.live.request = Mock(side_effect=[verify, replay, call])

    assert history.replay(recover=True, timeline=True) == {"turn": 307}
    history.request("call")
    verify.wait.assert_called_once_with(300, on_wait=None)
    replay.wait.assert_called_once_with(300, on_wait=None)
    call.wait.assert_called_once_with(30, on_wait=None)
    assert all("timeout_s" not in request.kwargs for request in history.live.request.call_args_list)


@pytest.mark.parametrize("error, message", [
    (TimeoutError, "Session history request timed out after 300s (process)"),
    (ConnectionError, "Lost connection to mlld while accessing session history (process)"),
    (OSError, "Session history unavailable (process)"),
])
def test_history_request_reports_failure_without_rpc_details(tmp_path, error, message):
    history = run.History("mlld", tmp_path)
    history.live.request = Mock()
    history.live.request.return_value.wait.side_effect = error("private details")
    with pytest.raises(run.HistoryError) as exc:
        history.request("process", timeout_s=300)
    assert str(exc.value) == message


def test_native_history_survives_context_edit_and_refresh(launch, tmp_path, monkeypatch):
    server, _ = launch
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) == 2:
            return fakes.send_json(handler, 401, {"error": "expired"})
        original(handler, events)

    def tool(self, args, number):
        self.tool_status = "ok"
        if self.host.meta["turn"] == 2:
            (self.host.h / "transcript.json").write_text('{"items": []}')
            return "remaining result"
        return "earlier result"

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("First"), fakes.call("mlld", 1, source="show 1")], [],
                     [fakes.call("mlld", 2, source="show 2")], [fakes.say("Last")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert not (tmp_path / "workspace" / ".llm" / "tapes" / "history").exists()
    assert "earlier result" not in json.dumps(server.requests[-1]["input"])
    assert "earlier result" not in json.dumps(fakes.transcript(directory))
    events = history_events(directory, conversation=True)
    assert [e["type"] for e in events] == ["message", "assistant_turn", "tool_call", "tool_result",
                                          "assistant_turn", "tool_call", "tool_result", "assistant_turn"]
    assert events[0]["payload"]["text"].endswith("Compute a number.\n")
    assert events[1]["payload"]["tool_use_ids"] == ["call_mlld_1"]
    assert json.loads(events[1]["payload"]["message"])[0]["encrypted_content"] == "enc0"
    assert events[2]["payload"]["args"] == {"source": "show 1"}
    assert events[3]["payload"]["raw_value"]["data"] == "earlier result"
    checkpoints = [e["payload"]["data"] for e in history_events(directory) if e["type"] == "firmhand.context"]
    assert [c["turn"] for c in checkpoints] == [1, 2, 3]
    assert ["replace" in c for c in checkpoints] == [False, True, False]
    assert checkpoints[-1]["usage"]["totals"]["model_calls"] == 3
    data = replay_screen(directory)
    assert data["items"] == fakes.transcript(directory)
    rows = data["timeline"]
    assert rows[0]["kind"] == "user" and rows[0]["text"].endswith("Compute a number.\n")
    assert rows[1:] == [
        {"kind": "assistant", "text": "First"},
        {"kind": "script", "id": "call_mlld_1", "title": "Run mlld script", "source": "show 1"},
        {"kind": "outcome", "id": "call_mlld_1", "failed": False, "output": "earlier result"},
        {"kind": "script", "id": "call_mlld_2", "title": "Run mlld script", "source": "show 2"},
        {"kind": "outcome", "id": "call_mlld_2", "failed": False, "output": "remaining result"},
        {"kind": "transcript_edit", "turn": 2},
        {"kind": "assistant", "text": "Last"},
    ]


def test_submission_records_shared_context_and_snapshots_atomically(launch, tmp_path, monkeypatch):
    image = {"type": "input_image", "image_url": "snapshot", "detail": "auto"}
    messages = [{"text": "first", "before": ["one", "two"], "images": [image]},
                {"text": "second", "before": [], "images": []}]
    writes = []
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        monkeypatch.setattr(history, "record", writes.append)
        plan = history.submit(messages, "context\n", initial=True)
    items = plan["items"]
    assert plan["title"] == "first"
    assert plan["steer"] == [{"kind": "steered", "text": t} for t in ("first", "second")]
    assert plan["journal"][2] == {"kind": "user", "text": "first", "images": 1}
    records, = writes
    assert [r["kind"] for r in records] == ["user", "user", "user", "event", "user"]
    assert records[3] == {"kind": "event", "type": "firmhand.images", "data": {"parts": [image]}}
    texts = ["context\none", "two", "first", "second"]
    assert [r["text"] for r in records if r["kind"] == "user"] == texts
    assert items == [run.providers.Responses().user([{"type": "input_text", "text": t},
                                                    *([image] if t == "first" else [])]) for t in texts]


def save_result(history, call, status, text, security):
    key = call["call_id"]
    facts = history.tool_facts(key, status, text, security)
    error = None if facts["withheld"] else call.get("error")
    plan = history.pure("results.mld", "outcome", id=facts.pop("call_id"), skip=call.get("skip"), error=error, **facts)
    return history.result(key, plan)


def test_native_tape_record_shapes(launch, tmp_path, monkeypatch):
    # Only the installed module can construct records, even with a same-named file in the session.
    (tmp_path / "recording.mld").write_text('bail "not trusted"')
    writes = []
    tool = run.mlldlive.HostSession.TOOL
    output = [{"type": "reasoning", "summary": []}, {"text": 'café\n"hello"', "extra": None}]
    batch = {"turn": 3, "usage": {"cost": None}, "calls": ["id"], "disposition": "continue",
             "reply": {"status": "incomplete", "output": output}}
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        monkeypatch.setattr(history, "record", writes.append)
        history.submit([{"text": "hello", "before": [], "images": []}], "")
        batch["opening"] = history.pure("recording.mld", "checkpoint", batch=batch, model="fallback", notes=[],
                                        replacement=None, account=None, pending=True, rollback=None)
        history.record_opening(batch, None, "account")
        history.write("callRecord", call={"call_id": "id"})
        save_result(history, {"call_id": "id"}, "denied", "rejected", {"untrusted": True})
        history.recover(batch, [], "account")
        save_result(history, {"call_id": "other"}, "ok", "", {})
    user, (assistant, intent), call, failure, end, success = writes
    assert user == [{"kind": "user", "conversation": "main", "text": "hello"}]
    assert json.loads(assistant.pop("message")) == output
    assert assistant == {"kind": "assistant", "conversation": "main", "model": "fallback",
                         "toolUseIds": ["id"], "stopReason": "incomplete"}
    data = {"turn": 3, "usage": batch["usage"], "account_tag": "account", "notes": []}
    assert len(intent["data"].pop("batch")) == 32
    assert intent == {"kind": "event", "type": "firmhand.batch", "data": {**data, "ids": ["id"], "output_count": 2}}
    assert call == [{"kind": "tool_call", "tool": tool, "toolUseId": "id", "args": {}}]
    assert failure == [{"kind": "tool_result", "tool": tool, "toolUseId": "id", "labels": [".untrusted"],
                        "outcome": "failed", "error": "rejected"}]
    assert end == [{"kind": "event", "type": "firmhand.context", "data": {**data, "replace": []}}]
    assert success == [{"kind": "tool_result", "tool": tool, "toolUseId": "other", "labels": [], "value": ""}]


@pytest.mark.parametrize("with_tool", [True, False])
def test_invalid_checkpoint_rolls_back_assistant(launch, tmp_path, monkeypatch, with_tool):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1") if with_tool else fakes.say("Done.")]]
    execute = Mock(side_effect=AssertionError("ran before checkpoint"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)
    request = run.History.request

    def reject(self, method, **params):
        if method == "tape:record" and params["records"][0]["kind"] == "assistant":
            reply, checkpoint = params["records"]
            assert reply["kind"] == "assistant"
            assert checkpoint["type"] == ("firmhand.batch" if with_tool else "firmhand.context")
            checkpoint["kind"] = "invalid"
        return request(self, method, **params)

    monkeypatch.setattr(run.History, "request", reject)
    assert run.main() == 1
    execute.assert_not_called()
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert not any(e["type"] == "assistant_turn" for e in history_events(directory))
    assert "tape:record" in fakes.meta(directory)["finish_summary"]


@pytest.mark.parametrize("fault", ["missing", "turn", "ids", "snapshot", "account", "message"])
def test_malformed_pending_batch_stops_before_dispatch(launch, tmp_path, monkeypatch, fault):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    begin = run.Driver.begin
    execute = Mock(side_effect=AssertionError("ran without a verified checkpoint"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)

    def corrupt(self, batch):
        assistant, event = batch["opening"]
        data = event["data"]
        assert data["account_tag"] is None and "replace" not in data
        assert json.loads(assistant["message"]) == batch["reply"]["output"]
        if fault == "missing":
            del batch["opening"]
        elif fault == "turn":
            data["turn"] += 1
        elif fault == "ids":
            data["ids"] = ["other"]
        elif fault == "snapshot":
            data["replace"] = []
        elif fault == "message":
            assistant["message"] = "[]"
        else:
            data["account_tag"] = "other"
        return begin(self, batch)

    monkeypatch.setattr(run.Driver, "begin", corrupt)
    assert run.main() == 1 and len(server.requests) == 1
    execute.assert_not_called()
    directory, = (tmp_path / ".firmhand/sessions").iterdir()
    assert not any(e["type"] in ("assistant_turn", "firmhand.batch") for e in history_events(directory))


def test_history_failure_before_tool_stops_run(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source="show 1")]]
    record = run.History.record
    execute = Mock(side_effect=AssertionError("ran a tool after a failed tape write"))
    monkeypatch.setattr(run.Driver, "tool_mlld", execute)

    def fail(self, records):
        if records[0]["kind"] == "tool_call":
            raise run.HistoryError("Cannot write history")
        record(self, records)

    monkeypatch.setattr(run.History, "record", fail)
    assert run.main() == 1
    assert len(server.requests) == 1
    execute.assert_not_called()
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["finish_summary"] == "Cannot write history"
    assert history_events(directory)[-1]["type"] == "session_end"


@pytest.mark.parametrize("edit", [False, True])
def test_history_withholds_protected_output_even_after_edit(launch, tmp_path, monkeypatch, edit):
    server, _ = launch
    request = run.History.request
    functions = []

    def check(self, method, **params):
        if method == "call":
            assert params["noEffects"] is True
            assert "private example output" not in json.dumps(params["args"])
            if Path(params["module"]).name in ("recording.mld", "results.mld", "turn.mld"):
                functions.append(params["function"])
        return request(self, method, **params)

    monkeypatch.setattr(run.History, "request", check)

    returned = []
    rpc = run.mlldlive.LiveMlld.request

    def inspect(self, method, **params):
        if method in ("host:result", "state:update"):
            value = params["value"]
            assert "private example output" not in json.dumps(value)
            if isinstance(value, dict) and "call_id" in value:
                returned.append(value)
        return rpc(self, method, **params)

    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", inspect)

    def tool(self, args, number):
        self.tool_status = "ok"
        self.tool_security = {"secret": True} if edit else {"labels": [".secret"]}
        if edit:
            (self.host.h / "transcript.json").write_text('{"items": []}')
        return "private example output"

    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert functions == ["submission"]
    assert len(returned) == 1 and returned[0]["withheld"] and returned[0]["output"] is None
    events = history_events(directory)
    for items in (server.requests[1]["input"], fakes.transcript(directory)):
        assert "private example output" not in json.dumps(items)
        assert [i["output"] for i in items if i.get("type") == "function_call_output"] == ["[withheld: secret]"]
    assert "private example output" not in json.dumps(events)
    assert "private example output" not in json.dumps(replay_screen(directory))
    assert ".secret" in next(e["payload"]["asserted_labels"] for e in events if e["type"] == "tool_result")
    assert all(b"private example output" not in p.read_bytes() for p in (directory / ".llm").rglob("*") if p.is_file())


def test_live_edit_cannot_restore_withheld_output(launch, tmp_path, monkeypatch, updates):
    server, _ = launch
    request = run.History.request
    merges = []

    def check(self, method, **params):
        if method == "call":
            assert "restored marker" not in json.dumps(params)
            if params["function"] == "mergeEdit":
                merges.append(params["args"])
        return request(self, method, **params)

    def tool(self, args, number):
        self.tool_status = "ok"
        if self.host.meta["turn"] == 1:
            self.tool_security = {"secret": True}
            return "protected result"
        context = fakes.transcript(self.host.h)
        output, = (item for item in context if item.get("type") == "function_call_output")
        output["output"] = "restored marker"
        (self.host.h / "transcript.json").write_text(json.dumps(context))
        return "second result"

    monkeypatch.setattr(run.History, "request", check)
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    server.script = [[fakes.call("mlld", i, source="show 1")] for i in (1, 2)] + [[fakes.say("Done.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert len(merges) == 1 and merges[0]["tail"][-1]["output"] == "second result"
    for context in (updates[1]["replace"], server.requests[-1]["input"], fakes.transcript(directory),
                    replay_screen(directory)["items"]):
        outputs = [item["output"] for item in context if item.get("type") == "function_call_output"]
        assert outputs == ["[withheld: secret]", "second result"]
    assert "restored marker" not in json.dumps(history_events(directory))


def test_transcript_note_and_snapshot_parity(launch, tmp_path):
    provider = run.providers.Responses()
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        def plan(**changes):
            args = dict(edited=False, pending=False, roles=[None, "assistant"], notices=["first", "second"],
                        status="[harness] status", empty=False, more=True, chat=True, interrupted=False)
            return history.pure("transcript.mld", "finishTurn", **{**args, **changes})

        warning = provider.note("first\nsecond")
        notes = [warning, provider.note("[harness] status")]
        base = {"notes": notes, "update": "append", "snapshot": False, "route": "continue", "steer": True}
        assert plan() == base
        assert plan(pending=True) == {**base, "snapshot": True}
        assert plan(edited=True) == plan(roles=["user"]) == {**base, "update": "replace", "snapshot": True}
        assert plan(more=False) == {**base, "route": "prompt", "steer": False}
        assert plan(chat=False) == {**base, "steer": False}
        assert plan(interrupted=True) == plan(more=False, chat=False) == {**base, "route": "stop", "steer": False}
        assert plan(empty=True, more=False)["route"] == "stop"
        assert plan(empty=True)["notes"] == [warning]
        assert plan(empty=True, notices=[])["notes"] == []


def test_offline_turn_replay_from_tape(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    snapshots = []
    accept = run.Driver.accept

    def remember(self, batch, plan):
        result = accept(self, batch, plan)
        snapshots.append(fakes.transcript(self.host.h))
        return result

    def tool(self, args, number):
        self.tool_status = "ok"
        if self.host.meta["turn"] == 2:
            (self.host.h / "transcript.json").write_text('{"items": []}')
        return "completed script"

    monkeypatch.setattr(run.Driver, "accept", remember)
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    server.script = [[fakes.call("other", 1), fakes.call("mlld", 2, source="show 1")],
                     [fakes.call("mlld", 3, source="show 2")], [fakes.say("Done.")]]
    assert run.main() == 0
    capsys.readouterr()
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    (directory / "transcript.json").unlink()
    store.reset_mock()
    store.has_login.return_value = False
    argv = ["firmhand", "--history", directory.name]
    for turn in (1, 2, 3, None):
        monkeypatch.setattr(sys, "argv", argv + (["--turn", str(turn)] if turn else []))
        assert run.main() == 0
        assert json.loads(capsys.readouterr().out) == {"turn": turn or 3, "items": snapshots[(turn or 3) - 1]}
    monkeypatch.setattr(sys, "argv", argv + ["--turn", "4"])
    with pytest.raises(run.HistoryError, match="No matching"):
        run.main()
    assert not (directory / "transcript.json").exists()
    assert len(server.requests) == 3
    store.has_login.assert_not_called()
    store.access_token.assert_not_called()


def test_history_rejects_corrupt_tape_and_ignores_unfinished_turn(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.call("other", 1)], [fakes.say("Interrupted.")]]
    commit = run.History.commit

    def interrupted(self, plan, items):
        if plan["ack"]["turn"] == 2:
            raise run.HistoryError("interrupted")
        commit(self, plan, items)

    monkeypatch.setattr(run.History, "commit", interrupted)
    assert run.main() == 1
    capsys.readouterr()
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["turn"] == 1 and "Interrupted." not in json.dumps(output)
    tape, = (directory / ".llm" / "tapes" / "history").glob("*.tape.jsonl")
    original = tape.read_bytes()
    damaged = original.replace(b"Compute a number.", b"Something else.")
    assert original != damaged
    tape.write_bytes(damaged)
    with pytest.raises(run.HistoryError):
        run.main()
    assert not capsys.readouterr().out


def test_history_only_accepts_local_session_ids(launch, monkeypatch):
    for value in ("..", ".", "", "old/session", "/tmp", "../20261218-150758-abcdef"):
        monkeypatch.setattr(sys, "argv", ["firmhand", "--history", value])
        with pytest.raises(run.Stop, match="Unknown session"):
            run.main()


def test_mlld_outcomes_pair_transcript_and_record(launch, tmp_path, monkeypatch):
    marks = {"labels": [".custom", ".untrusted"], "influenced": True, "untrusted": True}
    writes = []
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        monkeypatch.setattr(history, "record", writes.append)
        for call, status, text, expected in [
            ({}, "ok", "", ""),
            ({}, "timeout", "partial", "partial"),
            ({}, "error", "failed", "failed"),
            ({}, "interrupted", None,
             "Interrupted by the user. No result available; workspace files may have changed."),
            ({"error": "bad arguments"}, None, None, "bad arguments"),
            ({"skip": "redirected"}, None, None, "Not started: the user redirected this batch."),
        ]:
            item, event = save_result(history, {"call_id": "id", **call}, status, text, marks)
            assert item == {"type": "function_call_output", "call_id": "id", "output": expected}
            failed = status != "ok"
            if "skip" in call:
                assert event == {"kind": "skipped", "reason": call["skip"]}
            else:
                assert event == {"kind": "outcome", "id": "id", "output": expected, "failed": failed}
            record, = writes.pop()
            assert record["labels"] == [".custom", ".untrusted", ".influenced"]
            assert record["error" if failed else "value"] == item["output"]


def test_reused_protected_id_never_sends_text_to_outcome_planner(launch, tmp_path, monkeypatch):
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        request = history.request

        def check(method, **params):
            assert "private marker" not in json.dumps(params)
            if method == "tape:record":
                record, = params["records"]
                assert ".secret" in record["labels"] and "value" not in record and "error" not in record
                return
            return request(method, **params)

        monkeypatch.setattr(history, "request", check)
        for call, status, security in [
            ({}, "error", {"labels": [".secret:example"], "detail": "private marker"}),
            ({}, "ok", {}),
            ({"error": "private marker"}, None, {}),
        ]:
            item, event = save_result(history, {"call_id": "id", **call}, status, "private marker", security)
            assert item["output"] == "[withheld: secret]" and event["failed"] is (status != "ok")


def test_mlld_tool_output_parity(launch, tmp_path, monkeypatch):
    with contextlib.closing(run.History(os.environ["FIRMHAND_MLLD_BIN"], tmp_path)) as history:
        security = {"influenced": True, "untrusted": True, "labels": [".one", ".two"]}
        monkeypatch.setattr(history, "record", lambda records: None)

        def rendered(facts, flags):
            item, _ = save_result(history, {"call_id": "id"}, "error", facts, flags)
            return item["output"]

        for text, limit in [("", 5), (" \n\t\x85", 1_000), ("\ufeff\n", -1), ("a\n\n", 3), ("x\r\n", 3),
                            ("🐳✨abcdef🐳", 5), ("a" * 100000, 10), ("🐳🐳", 1), ("a\nb\nc", 0)]:
            shown = run.agent.truncate_middle(text, limit, "log")
            body = shown.rstrip("\n") + "\n" if shown.strip() else ""
            result = history.tool_output("id", text, limit, "log", 1, "2.0", None, security)
            assert rendered(result, security) == body + "[exit 1, 2.0s, untrusted influenced, labels .one .two]"
        facts = history.tool_output("id", "line", 4, "log", 1, "1.0", 1, {})
        assert rendered(facts, {}) == "line\n[killed after 1s timeout]"
        monkeypatch.setattr(history, "pure", Mock(side_effect=AssertionError("protected output reached mlld")))
        for flags in ({"secret": True}, {"labels": [".secret"]}, {}):
            if not flags:
                history.withheld.add("id")
            assert history.tool_output("id", "hidden", 4, "log", 0, "0.1", None, flags) == "[withheld: secret]"


def test_native_status_and_edit_notices_match_host(tmp_path, provider_call, monkeypatch):
    worker = run.Driver(tmp_path, None)
    host = worker.host
    monkeypatch.setattr(run.agent, "now", lambda: host.meta["t0"] + 93)
    host.meta.update(turn=7, cost_usd=1.125, last_context_tokens=12000, input_tokens=2000000, output_tokens=4000)
    for known, window, cost in ((True, 200000, 1.125), (True, 12, 2.675), (True, None, 0), (False, None, 0)):
        host.meta["cost_usd"] = cost
        host.cfg["context_window"] = window
        host.meta["cost_known"] = known
        line = provider_call("statusLine", module="./transcript.mld", stats=run.status_facts(host))
        assert line == host.status_line()
    fact = dict(kind="edit", before=3, after=2, tail=1)
    assert provider_call("notice", module="./transcript.mld", fact=fact) == (
        "[harness] loaded your edited transcript.json (3 -> 2 items; the 1 items of the current turn were appended "
        "after them).")


def test_resume_transfer_converts_without_restoring_hidden_fallback(provider_call):
    args = dict(selection={"model": "old", "effort": "low"}, current={"model": "fallback"},
                requested={"defaultModel": "new"}, unfinished=False, saved=True)
    keep = provider_call("resumePlan", module="./resume.mld", transfer=False, **args)
    assert (keep["model"], keep["effort"], keep["convert"], keep["edit"]["rollback"]) == (
        "old", "low", False, "restore")
    move = provider_call("resumePlan", module="./resume.mld", transfer=True, **args)
    assert move["model"] == "new" and move["convert"] and move["edit"]["rollback"] == "clear"


def test_summary_and_tool_events_match_live_and_replayed_without_a_terminal(launch, tmp_path, monkeypatch):
    server, _ = launch
    step = {"type": "reasoning", "id": "step", "encrypted_content": "opaqueExample",
            "summary": [{"type": "summary_text", "text": "Public summary"}],
            "content": [{"type": "reasoning_text", "text": "unrelatedPayload"}]}
    server.script = [[step, fakes.say("Working"), fakes.call("mlld", 1, source="show 1")], [fakes.say("Final")]]
    live = []

    def observe(kind, fields):
        if kind in ("usage", "summary", "commentary", "script", "outcome"):
            live.append(dict(kind=kind, **fields))

    def tool(self, args, number):
        self.tool_status = "ok"
        return "1"

    begin = run.Driver.begin

    def attach(self, batch):
        self.host.observer = observe
        return begin(self, batch)

    monkeypatch.setattr(run.Driver, "begin", attach)
    monkeypatch.setattr(run.Driver, "tool_mlld", tool)
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    rows = replay_screen(directory)["timeline"]
    assert [e["kind"] for e in live] == ["usage", "summary", "commentary", "script", "outcome", "usage"]
    assert live[0]["turn"] == 1 and live[0]["input_tokens"] == 1000 and live[-1]["turn"] == 2
    assert live[1] == rows[1] == {"kind": "summary", "text": "Public summary"}
    assert live[2]["text"] == rows[2]["text"] == "Working"
    assert live[3:5] == rows[3:5]
    assert rows[-1] == {"kind": "assistant", "text": "Final"}
    assert not any(hidden in json.dumps([live, rows]) for hidden in ("opaqueExample", "unrelatedPayload"))


def test_private_policy_slots_only_link_once_in_the_current_opening(tmp_path, monkeypatch):
    history = run.History("mlld", tmp_path)
    writes = []
    monkeypatch.setattr(history, "record", writes.append)
    ids = ["same", "same"]

    def open_batch():
        history.record_checkpoint([dict(type="firmhand.batch", data=dict(ids=ids))], ids)
        return writes[-1][0]["data"]["batch"]

    def link(slot, key="same"):
        history.policy_link(key, slot, "session", "check", "result")

    first = open_batch()
    for slot, key in [(True, "same"), (0, "same"), (3, "same"), (1, "foreign")]:
        with pytest.raises(run.HistoryError):
            link(slot, key)
    link(1)
    with pytest.raises(run.HistoryError):
        link(1)
    history.commit(dict(records=[dict(type="firmhand.context")], snapshot=False), [])
    with pytest.raises(run.HistoryError):
        link(2)
    second = open_batch()
    assert first != second
    link(1)
    link(2)
    links = [item["data"] for item, in writes if item["type"] == "firmhand.policy"]
    assert [(row["batch"], row["slot"]) for row in links] == [(first, 1), (second, 1), (second, 2)]

    open_batch()

    def lost_ack(records):
        writes.append(records)
        raise run.HistoryError("lost acknowledgement")

    monkeypatch.setattr(history, "record", lost_ack)
    with pytest.raises(run.HistoryError, match="lost acknowledgement"):
        link(1)
    with pytest.raises(run.HistoryError, match="Invalid project policy slot"):
        link(1)
