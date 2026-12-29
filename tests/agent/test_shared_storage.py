"""Native tape interoperability between the interactive server and the console."""
import contextlib
import json
import shutil
from pathlib import Path

import pytest

import fake_providers as api
import fakes
from legacy_fixtures import PrivatePolicyFixture
from firmhand import session
from firmhand.host import driver, sessions, stream
from firmhand.host.workspace import Project

from .support import configure_api, history_events, replay_screen


def test_hosted_clients_use_one_batch_protocol(shared_session, monkeypatch):
    server, folder = shared_session
    callbacks = []
    service = stream.HostedBatch.__call__

    def observe(self, name, packet):
        if name != "request":
            number = packet["number"] if name in ("workspace", "save_result") else None
            callbacks.append((name, number))
        return service(self, name, packet)

    monkeypatch.setattr(stream.HostedBatch, "__call__", observe)
    monkeypatch.setattr(driver.Driver, "tool_mlld", lambda *args: "ok")
    calls = [fakes.call("mlld", k, source="show 1") for k in (1, 2)]
    server.script.extend([calls, [], [fakes.say("done")]] * 2)
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.execute_script = lambda *a, **kw: "ok"
        assert web.submit("first") == ("replied", "done")
    opening, facts, commit = ("open_batch", None), ("turn_facts", None), ("commit", None)
    expected = [opening, ("workspace", 0), ("workspace", 1), ("save_result", 1), ("workspace", 2),
                ("save_result", 2), facts, commit, opening, facts, commit, ("pause", None),
                opening, facts, commit]
    assert callbacks == expected
    callbacks.clear()
    assert driver.main(["--resume", folder.name, "-p", "second"]) == 0
    assert callbacks == expected
    assert fakes.meta(folder)["model_calls"] == 6


def test_stream_console_resume(shared_session, capsys):
    server, folder = shared_session
    server.script.extend([[fakes.call("mlld", 1, source='show "first"')], [fakes.say("second")],
                          [fakes.say("third")], [fakes.say("fourth")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.execute_script = lambda *a, **kw: "tool reply"
        assert web.submit("hello") == ("replied", "second")
    assert driver.main(["--history", folder.name]) == 0
    history = json.loads(capsys.readouterr().out)
    assert history["items"] == fakes.transcript(folder)
    assert driver.main(["--resume", folder.name, "-p", "continue"]) == 0
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("again") == ("replied", "fourth")
    assert fakes.meta(folder)["model_calls"] == 4
    for req in server.requests[2:]:
        assert str(req["input"]).count("tool reply") == 1
        assert "second" in str(req["input"])
    assert "third" in str(server.requests[-1]["input"])


@pytest.mark.parametrize("provider", ["openai-chat", "anthropic"])
def test_signed_tool_batch(launch, tmp_path, monkeypatch, provider):
    if provider == "openai-chat":
        extra = {"extra_content": {"google": {"thought_signature": "kept-signature"}}}
        first = dict(tool_calls=[("mlld", dict(source="show 1"), extra), ("mlld", dict(source="show 2"), {})])
        service = api.FakeChat([first, dict(content="second"), dict(content="third"), dict(content="fourth")])
    else:
        blocks = [api.thinking("thought", "kept-signature"), api.tool_use("mlld", 1, source="show 1"),
                  api.tool_use("mlld", 2, source="show 2")]
        service = api.FakeAnthropic([blocks, [api.text("second")], [api.text("third")], [api.text("fourth")]])
    with contextlib.closing(service) as server:
        configure_api(tmp_path, monkeypatch, provider, server.url, model="local")
        folder = session.create(Path.cwd(), interactive=True)
        with contextlib.closing(stream.StreamingClient(folder)) as web:
            web.start()
            web.execute_script = lambda args, *a, **kw: "tool reply: " + args["source"]
            assert web.submit("hello") == ("replied", "second")
        items = replay_screen(folder)["items"]
        assert [i["output"] for i in items if i.get("type") == "function_call_output"] == [
            "tool reply: show 1", "tool reply: show 2"]
        assert driver.main(["--resume", folder.name, "-p", "continue"]) == 0
        with contextlib.closing(stream.StreamingClient(folder)) as web:
            web.start()
            assert web.submit("again") == ("replied", "fourth")
        for req in server.requests[1:]:
            assert str(req["messages"]).count("tool reply: show 1") == 1
            assert str(req["messages"]).count("tool reply: show 2") == 1
            assert str(req["messages"]).count("kept-signature") == 1
        assert "third" in str(server.requests[-1]["messages"])


@pytest.fixture
def shared_session(launch, tmp_path):
    server, _ = launch
    cfg = dict(model="local", auth="none", provider="openai-responses", api_base=server.url)
    home = tmp_path / ".firmhand"
    home.mkdir(exist_ok=True)
    (home / "config.json").write_text(json.dumps(cfg))
    return server, session.create(Path.cwd(), interactive=True)


def test_rewind_revision_and_missing_working_file(shared_session, capsys):
    server, folder = shared_session
    server.script.extend([[fakes.say("first")], [fakes.say("removed")], [fakes.say("final")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.submit("hello")
        web.add_user_context("shell output")
        kept = list(web.items)
        assert replay_screen(folder)["items"] == kept
        web.submit("discard")
        web.save_prefix(kept, None, None)
    assert driver.main(["--history", folder.name, "--turn", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == kept
    (folder / "transcript.json").unlink()
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.items == kept
        assert web.submit("continue") == ("replied", "final")
    assert "removed" not in str(server.requests[-1]["input"])
    assert fakes.meta(folder)["model_calls"] == 3


def test_interrupted_batch_resume(shared_session, monkeypatch):
    server, folder = shared_session
    assert json.loads((folder / "mlld-config.json").read_text()) == {}
    server.script.extend([[fakes.call("mlld", n, source="show 1") for n in range(1, 4)], [fakes.say("done")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.execute_script = lambda *a, **kw: "first result"
        original = web.start_tool

        def disconnect(*args, **kwargs):
            if web.meta["tool_calls"]:
                raise stream.HistoryError("lost callback")
            return original(*args, **kwargs)

        monkeypatch.setattr(web, "start_tool", disconnect)
        with pytest.raises(stream.HistoryError, match="lost callback"):
            web.submit("hello")
    assert driver.main(["--resume", folder.name, "-p", "continue"]) == 0
    results = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert len(results) == 3 and results[0] == "first result"
    assert "Outcome unknown" in results[1] and "Not started" in results[2]


def test_pending_edit_after_failed_web_turn(shared_session, monkeypatch):
    server, folder = shared_session
    server.script.extend([[fakes.say("accepted")], [], [], [fakes.say("recovered")]])
    original = fakes.send_sse

    def reject(handler, events):
        if len(server.requests) in (2, 3):
            message = "Unsupported service tier" if len(server.requests) == 2 else "invalid transcript"
            return fakes.send_json(handler, 400, {"error": {"message": message}})
        return original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", reject)
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("first") == ("replied", "accepted")
        (folder / "transcript.json").write_text(json.dumps([{"role": "user", "content": "changed"}]))
        assert web.submit("discarded")[0] == "error"
    saved = replay_screen(folder)
    assert "accepted" in str(saved["rollback"]) and "changed" in str(saved["items"])
    assert driver.main(["--resume", folder.name, "-p", "follow-up"]) == 0
    before, after = [str(r["input"]) for r in server.requests[2:]]
    assert "changed" in before and "accepted" not in before
    assert "changed" not in after and "accepted" in after
    for request in (before, after):
        assert request.count("follow-up") == 1 and "discarded" not in request


def test_web_adopts_legacy_context_and_masked_results(shared_session):
    server, folder = shared_session
    server.script.extend([[fakes.say("new")], [fakes.say("console")], [fakes.say("again")]])
    masked = {"type": "function_call_output", "call_id": "protected", "output": "[withheld: secret]"}
    with contextlib.closing(stream.StreamingClient(folder)) as old:
        old.start()
        old.before_submit()
        old.meta.update(turn=1, model_calls=1)
        old.items = [fakes.say("previous answer"), fakes.call("mlld", 1, source="show 1") | {"call_id": "protected"},
                     masked]
        old.withheld.add("protected")
        old.save_transcript()
        old.save_meta()
    assert not driver.has_history(folder)
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("next") == ("replied", "new")
    assert driver.main(["--resume", folder.name, "-p", "continue"]) == 0
    assert "previous answer" in str(server.requests[-1]["input"])
    path = folder / "transcript.json"
    path.write_text(path.read_text().replace("[withheld: secret]", "replacement"))
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("last") == ("replied", "again")
    assert masked in server.requests[-1]["input"] and "replacement" not in str(server.requests[-1]["input"])
    assert fakes.meta(folder)["model_calls"] == 4


def test_open_web_client_follows_console_writer(shared_session):
    server, folder = shared_session
    server.script.extend([[fakes.say("first")], [fakes.say("second")], [fakes.say("third")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("web") == ("replied", "first")
        assert driver.main(["--resume", folder.name, "-p", "console"]) == 0
        assert web.submit("same browser") == ("replied", "third")
    assert "second" in str(server.requests[-1]["input"])
    assert replay_screen(folder)["items"] == fakes.transcript(folder)


def test_declined_transfer_never_retags_a_local_save(shared_session):
    from firmhand.host.transfer import Confirmation

    server, folder = shared_session
    server.script.append([fakes.say("private")])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("first") == ("replied", "private")
        tag = replay_screen(folder)["account_tag"]
        web.cfg["api_base"] = server.url + "/different"
        with pytest.raises(Confirmation):
            web.destination.authorize(web, None)
        web.add_user_context("local only")
        assert replay_screen(folder)["account_tag"] == tag
    assert len(server.requests) == 1


def test_live_loop_selects_deltas_and_mid_turn_replacements(shared_session, monkeypatch):
    server, folder = shared_session
    server.script.extend([[fakes.say("first")], [fakes.call("mlld", 1, source="show 1")], [fakes.say("after edit")]])
    plans = []
    service = stream.StreamTurn.service

    def watch(self, name, action):
        if name in ("open_batch", "commit"):
            plans.append(action["checkpoint"])
        return service(self, name, action)

    def edit(*args, **kwargs):
        (folder / "transcript.json").write_text(json.dumps([{"role": "user", "content": "shorter"}]))
        return "one result"

    monkeypatch.setattr(stream.StreamTurn, "service", watch)
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.execute_script = edit
        web.submit("hello")
        web.submit("run")
    assert plans == ["defer", "replace", "batch_append", "replace", "defer", "append"]
    saved = replay_screen(folder)
    assert saved["items"] == fakes.transcript(folder)
    assert "first" not in str(saved["items"]) and str(saved["items"]).count("one result") == 1


@pytest.mark.parametrize("bad", [None, "append", "defer", "batch_append"])
def test_missing_opening_plan_stops_before_dispatch(shared_session, monkeypatch, bad):
    server, folder = shared_session
    server.script.extend([[fakes.call("mlld", 1, source="show 1")], [fakes.say("unexpected")]])
    service = stream.StreamTurn.service

    def corrupt(self, name, action):
        if name == "open_batch":
            action = dict(action, checkpoint=bad)
        return service(self, name, action)

    monkeypatch.setattr(stream.StreamTurn, "service", corrupt)
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.execute_script = lambda *a, **kw: pytest.fail("uncommitted tool ran")
        with pytest.raises(stream.HistoryError, match="checkpoint|recorded prefix"):
            web.submit("hello")
        assert web.meta["turn"] == 0
    assert len(server.requests) == 1


@pytest.mark.parametrize("wrapped", [False, True])
def test_draft_prefix_is_scoped_to_its_turn_and_file(wrapped):
    saved = dict(window=dict(draft=1))
    rows = [{"role": "user", "content": "edit"}, {"role": "user", "content": "unanswered"}]
    raw = json.dumps({"items": rows} if wrapped else rows).encode()
    meta = dict(draft_turn=3, draft_prefix=1, transcript_sha=stream.agent.sha(raw))
    assert sessions.pending_prefix(saved, meta, lambda: raw) == rows[:1]
    assert sessions.pending_prefix(saved, meta, lambda: b"new offline edit") is None
    assert sessions.pending_prefix(dict(window=dict(draft=None)), meta, lambda: pytest.fail("stale read")) is None
    for length in (-1, True, 3):
        with pytest.raises(stream.HistoryError, match="boundary"):
            sessions.pending_prefix(dict(window=dict(draft=length)), meta, lambda: raw)


def test_replay_selects_view_and_draft_only_for_matching_checkpoint(shared_session):
    server, folder = shared_session
    server.script.extend([[fakes.say("accepted")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("first")[0] == "replied"
    meta = fakes.meta(folder)
    raw = (folder / "transcript.json").read_bytes()
    with sessions.conversation(stream.interpreter(), folder) as history:
        def window(data, source=raw, provider="openai-responses"):
            return sessions.resume(history, data, raw=source, provider=provider)["window"]

        assert window(meta)["source"] == "view"
        assert window(meta, raw + b" ")["source"] == "edit"
        assert window(meta, None)["source"] == "tape"
        assert window(meta, provider="anthropic")["source"] == "tape"
        assert window(dict(meta, transcript_edit_pending=True))["source"] == "tape"
        history.open()
        history.submit([dict(text="unanswered", images=[], before=[])], "")
        assert window(dict(meta, draft_turn=0, draft_prefix=1))["source"] == "tape"
        draft = dict(meta, draft_turn=1, draft_prefix=0)
        assert window(draft) == {"source": "draft", "draft": 0}
        assert window(draft, raw + b" ")["source"] == "edit"


def test_switched_view_reopens_without_rewriting_protected_ids_or_replaying_old_reasoning(shared_session):
    server, folder = shared_session
    key = "call|long" * 10
    call = fakes.call("mlld", 1, source="show 1") | {"call_id": key}
    server.script.extend([[call], [fakes.say("accepted")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        web.execute_script = lambda *a, **kw: "ok"
        assert web.submit("first")[0] == "replied"
        tag = replay_screen(folder)["account_tag"]
        web.withheld.add(key)
        web.items.insert(0, {"type": "reasoning", "encrypted_content": "old-reasoning"})
        web.switch_api("claude-opus-5-5", "anthropic")
        path = folder / "config.json"
        cfg = json.loads(path.read_text())
        path.write_text(json.dumps(dict(cfg, provider="anthropic", model="claude-opus-5-5")))
        expected = web.items
        assert "old-reasoning" not in str(expected)
        assert str(expected).count("[withheld: secret]") == 1
    replay = replay_screen(folder)
    assert replay["account_tag"] == tag
    assert [row["call_id"] for row in replay["items"] if row.get("call_id")] == [key, key]
    assert "old-reasoning" not in str(replay["items"])
    assert fakes.meta(folder)["model_calls"] == 2
    for remove in (False, True):
        if remove:
            (folder / "transcript.json").unlink()
        with contextlib.closing(stream.StreamingClient(folder)) as resumed:
            resumed.start()
            assert key in resumed.withheld
            assert resumed.items == expected
    assert len(server.requests) == 2


def test_resume_projection_preserves_grouped_prefix_and_empty_fallback(provider_call):
    prefix = [dict(type="function_call", call_id=k, name="mlld", arguments="{}") for k in ("a", "b")]
    rows = prefix + [dict(type="function_call_output", call_id="a", output="first")]

    def project(items, length, draft=None, rollback=None):
        return provider_call("resumeView", module="./session-view.mld", provider="openai-chat", items=items,
                             savedLen=length, draft=draft, rollback=rollback)

    repaired = project(rows, len(prefix))
    assert repaired["saved_len"] == 1 and len(repaired["items"][0]["tool_calls"]) == 2
    assert repaired["items"][1]["content"] == "first"
    changed = project(rows, len(rows), draft=[])
    assert changed["saved_len"] == 0 and changed["items"] == [] and changed["rollback"] == repaired["items"]
    assert project(rows, len(rows), draft=prefix, rollback=[])["rollback"] == []


@pytest.mark.parametrize("whole", [False, True])
def test_browser_branch_can_resume_in_console_before_first_send(shared_session, whole):
    from firmhand.control import Controller
    from firmhand.host.transfer import Confirmation

    server, folder = shared_session
    server.script.extend([[fakes.say("first answer")], [fakes.say("second answer")], [fakes.say("continued")]])
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("first question")[0] == "replied"
        assert web.submit("second question")[0] == "replied"
    controller = Controller(folder, Path.cwd())
    try:
        child = controller.branch(int(whole))
    finally:
        controller.closed = True
        controller.agent.close()
    assert sessions.has_history(child)
    source, saved = replay_screen(folder), replay_screen(child)
    assert saved["account_tag"] == source["account_tag"] and saved["account_tag"]
    assert saved["items"] == fakes.transcript(child)
    with contextlib.closing(stream.StreamingClient(child)) as web:
        web.start()
        web.cfg["api_base"] = server.url + "/other"
        with pytest.raises(Confirmation):
            web.destination.authorize(web, None)
    assert len(server.requests) == 2
    (child / "transcript.json").unlink()
    assert driver.main(["--resume", child.name, "-p", "follow up"]) == 0
    sent = str(server.requests[-1]["input"])
    assert sent.count("first answer") == 1 and sent.count("second answer") == int(whole)
    assert "continued" not in str(replay_screen(folder)["items"])


def policy_workspace(operation):
    Path("mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    Path("rules.mld").write_text("""policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [OP] }
}
export { @rules }
""".replace("OP", operation))


@pytest.mark.parametrize("first,second", [("web", "web"), ("web", "console"), ("console", "web")])
@pytest.mark.parametrize("operation", [".op:cmd", ".op:tool:w"])
def test_workspace_influence_survives_client_changes(shared_session, first, second, operation):
    server, folder = shared_session
    policy_workspace(operation)
    server.script = [[fakes.call("mlld", 1, source='const .untrusted @x = "orchid"\nshow @x')],
                     [fakes.say("First")], [fakes.call("mlld", 2, source="run cmd { touch unexpected }")],
                     [fakes.say("Second")]]
    for index, client in enumerate((first, second)):
        if client == "console":
            args = ["--resume", folder.name] if index else []
            assert driver.main([*args, "-p", "private question"]) == 0
            if not index:
                folder, = [path for path in folder.parent.iterdir() if path != folder and path.is_dir()]
        else:
            with contextlib.closing(stream.StreamingClient(folder)) as web:
                web.start()
                assert web.submit("private question")[0] == "replied"
        meta = fakes.meta(folder)
        if not index:
            key = meta["mlld_session"]
        assert meta["mlld_session"] == key and not meta["mlld_store"]
    assert not Path("unexpected").exists()
    outputs = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert outputs[0].startswith("orchid")
    assert (".influenced" if operation == ".op:cmd" else "project policy denied") in outputs[1]
    files = list(Path(".llm/tapes/firmhand").glob("*.tape.jsonl"))
    authors = [json.loads(f.read_text().splitlines()[0])["payload"]["host"].get("author") for f in files]
    assert authors.count("model") == (2 if operation == ".op:cmd" else 1)
    assert all("private question" not in path.read_text() for path in files)
    events = history_events(folder)
    links = [row["payload"]["data"] for row in events if row["type"] == "firmhand.policy"]
    assert [link["id"] for link in links] == ["call_mlld_1", "call_mlld_2"]
    assert len({link["key"] for link in links}) == len({link["run"] for link in links}) == 2
    batches = [row["payload"]["data"]["batch"] for row in events if row["type"] == "firmhand.batch"]
    assert len(set(batches)) == 2
    project = [json.loads(line) for path in files for line in path.read_text().splitlines()]
    for index, link in enumerate(links):
        assert set(link) == {"id", "session", "run", "key", "batch", "slot"}
        assert link["session"] == key and link["slot"] == 1
        assert link["batch"] == batches[index]
        assert any(row["type"] == "verdict" and row["session_id"] == link["run"] for row in project)
        # A preflight refusal has no script settlement; an admitted but denied command does.
        results = [row for row in project if row["payload"].get("tool_use_id") == link["key"]]
        assert len(results) == (0 if index and operation == ".op:tool:w" else 1)
        assert link["key"] not in json.dumps(server.requests)
        assert link["id"] not in json.dumps(project)


def test_stream_policy_link_write_failure_stops_batch(shared_session, monkeypatch):
    server, folder = shared_session
    policy_workspace(".op:cmd")
    server.script = [[fakes.call("mlld", n, source='output "effect" to unexpected') for n in (1, 2)]]
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        original = driver.History.record

        def interrupt(history, records):
            if any(row.get("type") == "firmhand.policy" for row in records):
                raise stream.HistoryError("policy link unavailable")
            return original(history, records)

        monkeypatch.setattr(driver.History, "record", interrupt)
        with pytest.raises(stream.HistoryError, match="policy link unavailable"):
            web.submit("first")
        assert not Path("unexpected").exists() and len(server.requests) == 1
        assert web.meta["tool_calls"] == 1


def test_missing_workspace_policy_history_stops_stream_batch(shared_session):
    server, folder = shared_session
    policy_workspace(".op:tool:w")
    server.script = [[fakes.call("mlld", 1, source="show 1")], [fakes.say("First")],
                     [fakes.call("mlld", n, source="run cmd { touch unexpected }") for n in (2, 3)],
                     [fakes.say("Unexpected")]]
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("first")[0] == "replied"
        shutil.rmtree(".llm/tapes/firmhand")
        with pytest.raises(driver.Stop, match="policy history"):
            web.submit("second")
    assert not Path("unexpected").exists() and len(server.requests) == 3
    assert web.meta["tool_calls"] == 2


@pytest.mark.parametrize("failure", ["author", "record"])
def test_workspace_protocol_failure_stops_before_next_slot(shared_session, monkeypatch, failure):
    server, folder = shared_session
    policy_workspace(".op:cmd")
    server.script = [[fakes.call("mlld", n, source=f"show {n}") for n in (1, 2)], [fakes.say("Unexpected")]]
    calls = []

    def fail_record(*args):
        raise RuntimeError("private diagnostic")

    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        original = web.process_script

        def process(live, cmd, timeout, write, **options):
            calls.append((cmd, options["host_session"]["author"]))
            if failure == "author":
                return dict(status="error", error=dict(code="INVALID_REQUEST"))
            return original(live, cmd, timeout, write, **options)

        monkeypatch.setattr(web, "process_script", process)
        monkeypatch.setattr(Project, "record", fail_record)
        message = "host_session.author" if failure == "author" else "policy history"
        with pytest.raises(driver.Stop, match=message):
            web.submit("first")
    assert calls == [("show 1", "model")] and len(server.requests) == 1


def test_web_migrates_existing_policy_influence(shared_session, monkeypatch):
    server, folder = shared_session
    policy_workspace(".op:cmd")
    server.script = [[fakes.call("mlld", 1, source='const .untrusted @x = "orchid"\nshow @x')],
                     [fakes.say("First")], [fakes.call("mlld", 2, source="run cmd { touch unexpected }")],
                     [fakes.say("Second")]]
    with contextlib.closing(stream.StreamingClient(folder)) as web, monkeypatch.context() as patch:
        web.start()
        patch.setattr(web, "_mlld_host", PrivatePolicyFixture._mlld_host.__get__(web), raising=False)
        patch.setattr(Project, "execute", PrivatePolicyFixture._run_mlld)
        assert web.submit("first")[0] == "replied"
    assert fakes.meta(folder)["mlld_store"]
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        assert web.submit("second")[0] == "replied"
    assert not fakes.meta(folder)["mlld_store"] and not Path("unexpected").exists()
    assert ".influenced" in str(server.requests[-1]["input"])


def test_stream_cancellation_releases_project_session(shared_session, monkeypatch):
    server, folder = shared_session
    policy_workspace(".op:cmd")
    script = 'show "ready"\nrun cmd { sleep 8 }\nrun cmd { touch unexpected }'
    server.script = [[fakes.call("mlld", 1, source=script),
                      fakes.call("mlld", 2, source="run cmd { touch unexpected }")],
                     [fakes.call("mlld", 3, source='show "resumed"')], [fakes.say("Done")]]
    with contextlib.closing(stream.StreamingClient(folder)) as web:
        web.start()
        original = web.process_script

        def process(live, cmd, timeout, write, **options):
            def stop(text):
                write(text)
                if "ready" in text:
                    web.cancel()
            return original(live, cmd, timeout, stop, **options)

        monkeypatch.setattr(web, "process_script", process)
        with pytest.raises(stream.agent.Cancelled):
            web.submit("run")
        assert web.meta["tool_calls"] == 1
        key = web.meta["mlld_session"]
        assert web.submit("continue") == ("replied", "Done")
        assert web.meta["mlld_session"] == key
    assert "resumed" in str(server.requests[-1]["input"]) and not Path("unexpected").exists()


def test_project_batch_lost_settlement_survives_replacement(shared_session, monkeypatch):
    server, folder = shared_session
    policy_workspace(".op:cmd")
    scripts = ['show "prefix"', 'append "once" to "witness"', 'output "unexpected" to suffix']
    server.script = [[fakes.call("mlld", n, source=s) for n, s in enumerate(scripts, 1)], [fakes.say("done")]]
    original = Project.record
    attempts = []

    def lose_settlement(project, key, result):
        attempts.append(key)
        if len(attempts) == 2:
            assert Path("witness").read_text().strip() == "once"
            raise RuntimeError("lost settlement")
        return original(project, key, result)

    with contextlib.closing(stream.StreamingClient(folder)) as web, monkeypatch.context() as patch:
        web.start()
        patch.setattr(Project, "record", lose_settlement)
        with pytest.raises(driver.Stop, match="policy history"):
            web.submit("start")
    assert len(server.requests) == 1 and len(attempts) == 2
    assert driver.main(["--resume", folder.name, "-p", "continue"]) == 0
    assert len(server.requests) == 2
    results = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert len(results) == 3 and results[0].startswith("prefix")
    assert "Outcome unknown" in results[1] and "Not started" in results[2]
    assert Path("witness").read_text().strip() == "once" and not Path("suffix").exists()
    events = history_events(folder)
    batch, = [e["payload"]["data"] for e in events if e["type"] == "firmhand.batch"]
    links = [e["payload"]["data"] for e in events if e["type"] == "firmhand.policy"]
    assert [link["key"] for link in links] == attempts
    assert [link["id"] for link in links] == batch["ids"][:2]
    assert [(link["batch"], link["slot"]) for link in links] == [(batch["batch"], i) for i in (1, 2)]
    assert batch["batch"] not in json.dumps(server.requests)
