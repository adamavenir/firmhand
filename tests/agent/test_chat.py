import json
import sys
from unittest.mock import Mock

import pytest

import fakes
from firmhand.host import driver as run
from .support import chat, history_events


@pytest.mark.parametrize("legacy", [False, True])
def test_three_prompts_one_driver_then_resume(launch, tmp_path, updates, monkeypatch, capsys, legacy):
    server, store = launch
    if legacy:
        monkeypatch.setattr(run, "supports_host_modules", lambda live: False)
    executions = []
    callbacks = []
    openings = []
    closing = []
    commits = []
    receipts = []
    facts = []
    answers = []
    request = run.mlldlive.LiveMlld.request

    def record(self, method, **params):
        req = request(self, method, **params)
        if method == "execute" and params.get("filepath", "").endswith("agent.mld"):
            executions.append(req.proc)
            if "hostModules" in params:
                assert params["hostModules"]["@firmhand/driver"]["open_batch"] == ["wire"]
                assert params["hostModules"]["@firmhand/driver"]["workspace"] == ["intent"]
                assert params["hostModules"]["@firmhand/driver"]["save_result"] == ["packet"]
                assert params["hostModules"]["@firmhand/driver"]["turn_facts"] == ["turn"]
                assert params["hostModules"]["@firmhand/driver"]["commit"] == ["plan"]
                callbacks.append(req.id)
        if method == "host:result":
            assert params["requestId"] == callbacks[-1] and params["labels"] == [".untrusted"]
            value = params["value"]
            if "opened" in value:
                openings.append(value["opened"])
            elif "call_id" in value:
                facts.append(value)
            elif "number" in value:
                receipts.append(value)
            elif "state" in value:
                assert set(value) == {"status", "state", "interrupted", "notices"}
                assert set(value["state"]) == {"pending", "edited", "fallback"}
                closing.append(value["status"]["turn"])
            else:
                commits.append(value["turn"])
        if method == "state:update" and params["path"] == "receipt":
            assert not callbacks
            value = params["value"]
            if "call_id" in value:
                facts.append(value)
            else:
                receipts.append(value)
        if method == "ask:answer":
            answers.append(params.get("text", params.get("chosen")))
        return req

    monkeypatch.setattr(run.mlldlive.LiveMlld, "request", record)
    monkeypatch.setattr(run.providers.Responses, "pair_calls", Mock(side_effect=AssertionError("Python repair")))
    monkeypatch.setitem(run.agent.DEFAULT_CONFIG, "max_turns", 2)
    server.script = [[fakes.call("mlld", 1, source='show "one"')], [fakes.say("First answer.")],
                     [fakes.call("mlld", 2, source='show "two"')], [fakes.say("Second answer.")],
                     [fakes.say("Third answer.")], [fakes.say("Resumed.")]]
    assert chat(monkeypatch, "First?\n\nSecond?\nThird?\n") == 0
    assert capsys.readouterr().out.splitlines() == ["First answer.", "Second answer.", "Third answer."]
    assert len(executions) == 1 and executions[0].poll() is not None
    store.access_token.assert_called_once()
    assert len(server.requests) == 5
    assert [u["turn"] for u in updates] == [1, 2, 3, 4]
    if callbacks:
        assert not legacy
        assert openings == commits == closing == [1, 2, 3, 4, 5]
        assert answers == ["Second?", "Third?", "1"]
    else:
        assert answers == ["1"] * 7 + ["Second?"] + ["1"] * 7 + ["Third?", "1", "1", "1"]
    assert [(r["turn"], r["number"]) for r in receipts] == [(1, 0), (1, 1), (3, 0), (3, 1)]
    assert [f["output"]["text"] for f in facts] == ["one\n", "two\n"]
    assert all("item" not in receipt for receipt in receipts)
    assert all(len(u["append"]) == 1 for u in updates)
    assert all("replace" not in u for u in updates)
    items = server.requests[-1]["input"]
    users = [i["content"][0]["text"] for i in items if i.get("role") == "user"]
    assert users[0].endswith("First?\n") and users[1:] == ["Second?", "Third?"]
    results = [i["output"].splitlines()[0] for i in items if i["type"] == "function_call_output"]
    assert results == ["one", "two"]
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    before = fakes.transcript(directory)
    assert fakes.meta(directory)["input_tokens"] == 5010
    (directory / "transcript.json").unlink()
    assert chat(monkeypatch, "Fourth?\n", "--resume", directory.name) == 0
    assert capsys.readouterr().out.strip() == "Resumed."
    assert len(executions) == 2 and len(server.requests) == 6
    assert fakes.transcript(directory)[:len(before)] == before
    assert server.requests[-1]["input"][-1]["content"][0]["text"] == "Fourth?"
    meta = fakes.meta(directory)
    assert meta["input_tokens"] == 6015 and meta["tool_calls"] == 2 and meta["turn"] == 6


def test_chat_refresh_budget_resets_after_answer(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    original = fakes.send_sse

    def send(handler, events):
        if len(server.requests) in (2, 4, 6, 7):
            return fakes.send_json(handler, 401, {})
        original(handler, events)

    monkeypatch.setattr(fakes, "send_sse", send)
    server.script = [[fakes.say("One")], [], [fakes.say("Two")], [], [fakes.say("Three")], [], []]
    assert chat(monkeypatch, "First\nSecond\nThird\nFourth\nNever\n") == 1
    out, err = capsys.readouterr()
    assert out.splitlines() == ["One", "Two", "Three"] and "firmhand login" in err
    assert len(server.requests) == 7 and store.access_token.call_count == 4
    for i in (1, 3, 5):
        assert server.requests[i] == server.requests[i + 1]
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["turn"] == 3 and fakes.meta(directory)["input_tokens"] == 3006


def test_chat_edits_while_waiting_apply_once(launch, tmp_path, monkeypatch, updates, capsys):
    server, _ = launch
    server.script = [[fakes.say("Forget me.")], [fakes.say("New context.")], [fakes.say("Done.")]]
    root = tmp_path / ".firmhand" / "sessions"
    read = run.read_prompt

    def edit(answer=None):
        if answer == "Forget me.":
            directory, = root.iterdir()
            (directory / "transcript.json").write_text('{"items": []}')
        return read(answer)

    monkeypatch.setattr(run, "read_prompt", edit)
    assert chat(monkeypatch, "One\nTwo\nThree\n") == 0
    assert [set(u) for u in updates] == [{"turn", "replace"}, {"turn", "append"}]
    assert len(server.requests[1]["input"]) == 1
    assert server.requests[1]["input"][0]["content"][0]["text"] == "Two"
    assert "Forget me." not in json.dumps(server.requests[2])
    directory, = root.iterdir()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--history", directory.name])
    assert run.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == fakes.transcript(directory)


def test_chat_stops_before_next_prompt_on_account_change(launch, tmp_path, monkeypatch, capsys):
    server, store = launch

    def switch(_):
        store.load.return_value = {"active": "another"}
        return [fakes.say("Done.")]

    server.script = [switch]
    assert chat(monkeypatch, "One\nDo not send.\n") == 1
    assert "login changed" in capsys.readouterr().err
    assert len(server.requests) == 1
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "Do not send." not in json.dumps(history_events(directory))
    assert "Do not send." not in json.dumps(fakes.transcript(directory))


def test_chat_eof_before_first_message(launch, tmp_path, monkeypatch):
    server, store = launch
    assert chat(monkeypatch, "  \n\n") == 0
    assert not (tmp_path / ".firmhand" / "sessions").exists()
    assert not server.requests
    store.access_token.assert_not_called()


def test_chat_text_cannot_select_a_menu_option(launch, monkeypatch, capsys):
    server, _ = launch
    server.script = [[fakes.say("Next.")]] * 3
    assert chat(monkeypatch, "Hello\n1\nEnd chat\n") == 0
    assert capsys.readouterr().out.splitlines() == ["Next."] * 3
    assert [r["input"][-1]["content"][0]["text"] for r in server.requests[1:]] == ["1", "End chat"]


@pytest.mark.parametrize("source", ["guard", "policy", "activation", "person"])
def test_chat_rejects_other_asks_before_reading_input(launch, tmp_path, source):
    _, store = launch
    worker = run.Driver(tmp_path / "session", store)
    worker.next_prompt = Mock(side_effect=AssertionError("prompted for unrelated input"))
    ask = {"source": source, "menu": "developer", "freeText": True,
           "question": [{"text": "Next message", "agentWritten": source == "person"}],
           "options": [{"id": "1", "label": "End chat", "agentWritten": False}]}
    with pytest.raises(run.Stop, match="Unexpected question"):
        worker.prompt_reply(ask, ("Answer.", {"turn": 1}))
    worker.next_prompt.assert_not_called()


def test_chat_shared_context_matches_live_and_replayed_users(launch, tmp_path, monkeypatch, updates):
    server, _ = launch
    server.script = [[fakes.say("First")], [fakes.say("Second")]]
    prompts = [run.Message("One", context_before=("start",)), run.Message("Two", context_before=("a", "b")), None]
    monkeypatch.setattr(run, "read_prompt", Mock(side_effect=prompts))
    monkeypatch.setattr(run.providers.Responses, "user", Mock(side_effect=AssertionError("Python built a user item")))
    assert chat(monkeypatch, "") == 0
    assert updates[0]["before"] == ["a", "b"] and "replace" not in updates[0]
    users = [item["content"][0]["text"] for item in server.requests[-1]["input"] if item.get("role") == "user"]
    assert users[0].endswith("start") and users[1:] == ["One\n", "a", "b", "Two"]
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert [e["payload"]["text"] for e in history_events(directory) if e["type"] == "message"] == users


def test_context_and_prompt_templates_match_host(launch, tmp_path, provider_call, agent_mlld):
    from firmhand.runtime import progress
    (tmp_path / "workspace" / "AGENTS.md").write_text("  Brief. 🎈\n  End.\n")
    for root, name, desc, disabled in [
        (".firmhand", "first", "user skill", ""), (".firmhand", "second", "second skill", ""),
        (".agents", "first", "overridden", "YeS"), (".agents", "third", "project skill", ""),
    ]:
        base = tmp_path / root if root == ".firmhand" else tmp_path / "workspace" / root
        path = base / "skills" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {name}\ndescription: {desc}\ndisable-model-invocation: {disabled}\n---\nBody")
    for trusted in (False, True):
        opts = dict(project=trusted, mcp_names=["test"])
        actual = run.native_context(agent_mlld, tmp_path / "workspace", **opts)
        assert actual == run.session.context_block(tmp_path / "workspace", **opts)
        assert ("user skill" in actual) != trusted and ("project skill" in actual) == trusted
        assert "overridden" not in actual and "Body" not in actual and "second skill" in actual
        assert ("Brief." in actual) == trusted
    prompt = dict(text="use {transcript_path} {image_part}", path="$&/tmp", image="input_image",
                  enabled=True, progress=progress.PROMPT)
    assert provider_call("instructions", module="./context.mld", prompt=prompt) == (
        "use $&/tmp input_image" + progress.PROMPT)
    result = dict(command="printf x", output="x", exit=7)
    assert provider_call("shellText", module="./context.mld", value=result) == (
        "I ran this command myself:\n$ printf x\nx\n[exit 7]")


def test_initial_context_composes_task_and_records(provider_call):
    facts = dict(environment="here", files=[], skills=[
        dict(name="private", description="test", path="x", model_invocation=False)])
    plan = provider_call("submission", module="./recording.mld", prefix=facts, state=dict(edited=False, pending=False),
                         messages=[dict(text="initial\n", before=[], images=[])], initial=True, restart=False,
                         followup=False)
    assert plan["task"] == "<context>\n<environment>\nhere\n</environment>\n</context>\n\ninitial\n"
    assert plan["records"][0]["text"] == plan["task"]
