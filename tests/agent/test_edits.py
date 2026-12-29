import contextlib
import json

import pytest

import fakes
from firmhand.host import driver as run
from .support import replay_screen


def test_edit_transitions_separate_live_acceptance_from_tape_snapshot(agent_mlld, tmp_path):
    with contextlib.closing(run.History(agent_mlld, tmp_path)) as history:
        def step(event, edited=False, pending=False, fallback=False, **facts):
            state = dict(edited=edited, pending=pending, fallback=fallback)
            return history.pure("edits.mld", "editTransition", event=event, state=state, facts=facts)

        merged = step("merge", between=False, transfer=False)
        assert merged == {"edited": True, "pending": False, "rollback": "capture"}
        assert step("checkpoint", edited=True, fallback=True) == {**merged, "rollback": "extend"}
        steering = step("submit", edited=True, fallback=True, followup=False)
        assert steering == {**merged, "rollback": "extend", "replace": False}
        followup = step("submit", edited=True, fallback=True, followup=True)
        assert followup == {**steering, "pending": True, "replace": True}
        accepted = step("accepted", edited=True, pending=True, fallback=True)
        assert accepted == {"edited": False, "pending": "keep", "rollback": "clear"}
        repaired = step("repair", edited=True, fallback=True)
        assert repaired == {"edited": False, "pending": True, "rollback": "clear"}
        assert step("submit", restart=True) == {**repaired, "replace": False}
        assert step("checkpoint", pending=True) == {"edited": False, "pending": False, "rollback": "keep"}


def test_host_keeps_rollback_local_and_rejects_transfer_plan(agent_mlld, tmp_path, monkeypatch):
    driver = run.Driver(tmp_path, None)
    with contextlib.closing(driver.host), contextlib.closing(run.History(agent_mlld, tmp_path)) as history:
        driver.history = history
        monkeypatch.setattr(history, "record", lambda records: None)
        pure = history.pure
        calls = []

        def check(module, function, **args):
            calls.append(function)
            assert "hidden fallback" not in json.dumps(args)
            assert all(type(v) is bool for v in args["state"].values())
            return pure(module, function, **args)

        monkeypatch.setattr(history, "pure", check)
        hidden = [{"role": "user", "content": "hidden fallback"}]
        driver.rollback = hidden[:]
        (tmp_path / "transcript.json").write_text('[]')
        driver.load_transcript_if_edited("between turns")
        assert driver.rollback == hidden and driver.replace_pending
        plan = history.submit([{"text": "new", "before": [], "images": []}], "", state=driver.edit_state(),
                              followup=True)
        assert driver.apply_edit(plan["edit"], plan["items"])
        assert driver.rollback == hidden + plan["items"]
        assert calls == ["mergeEdit", "submission"]
        accepted = pure("edits.mld", "editTransition", event="accepted", state={}, facts={})
        driver.apply_edit(history.validate_edit("accepted", accepted), ())
        assert driver.rollback is None and not driver.host.edited_pending and driver.replace_pending

        unsafe = {"edited": True, "pending": True, "rollback": "restore"}
        with pytest.raises(run.HistoryError, match="Cannot transfer"):
            driver.apply_edit(unsafe, (), saved=hidden, transfer=True)
        assert driver.rollback is None


def test_edit_analysis_matches_legacy_sizes_and_image_views(agent_mlld, tmp_path):
    text = {"role": "user", "content": "look 🐳"}
    old = {"type": "image", "source": {"data": "old"}}
    new = {"type": "input_image", "image_url": "data:image/png;base64,YQ=="}
    url = {"type": "image_url", "image_url": {"url": "new"}}
    before = [text, {"role": "user", "content": [old]}]
    swapped = [text, {"role": "user", "content": [new]}]
    label = {"role": "user", "type": "message", "content": [{"type": "text", "text": "look 🐳"}, new, new]}
    tail = [{"type": "function_call_output", "call_id": "late", "output": "unsaved"}]
    with contextlib.closing(run.History(agent_mlld, tmp_path)) as history:
        state = dict(edited=False, pending=False, fallback=False)
        for after in ([], before, swapped, [label, before[1]], [*before, {"role": "user", "content": [url]}],
                      [{"role": "user", "content": ["rewritten", new]}],
                      [*before, {"role": "user", "content": ["🐳" * 400, new]}],
                      [*before, {"role": "user", "content": ["🐳" * 401, new]}]):
            edited, plan = history.merge_edit(before, after, tail, 10000, "mid-turn", state=state, transfer=False)
            assert edited == after and plan["items"] == after + tail
            estimate, i0, i1 = run.agent.estimate_tokens(10000, before, after)
            assert (plan["estimate"], plan["images_before"], plan["images_after"]) == (estimate, i0, i1)
            viewed = [run.agent.image_size(value) for value in plan["viewed"]] if plan["viewed"] else None
            assert viewed == run.agent.viewed_images(before, after)
        _, plan = history.merge_edit(before, swapped, [], 0, "between turns", state=state, transfer=True)
        assert plan["edit"]["rollback"] == "clear"
        assert plan["estimate"] is None and plan["viewed"] is None


def test_repair_plan_pairs_each_group_in_dispatch_order(agent_mlld, tmp_path):
    def call(key):
        return {"type": "function_call", "call_id": key, "arguments": "{}"}

    items = [call("one"), call("two"), call("three"),
             {"type": "function_call_output", "call_id": "two", "output": "done"},
             {"type": "message", "role": "user", "content": "next"}, call("four")]
    def missing(key):
        return {"type": "function_call_output", "call_id": key, "output": run.agent.NO_RESULT}

    expected = [*items[:4], missing("one"), missing("three"), *items[4:], missing("four")]
    with contextlib.closing(run.History(agent_mlld, tmp_path)) as history:
        assert history.pair_calls(items, run.agent.NO_RESULT) == 3
        assert items == expected
        assert history.pair_calls(items, run.agent.NO_RESULT) == 0
        assert items == expected


def test_repair_keeps_consecutive_batches_and_interleaved_assistant_output(agent_mlld, tmp_path):
    call = {"type": "function_call", "call_id": "same"}
    done = {"type": "function_call_output", "call_id": "same", "output": "done"}
    comment = {"type": "message", "role": "assistant", "content": "working"}
    items = [call, comment, done, call, call, done, done, call]
    expected = [*items, {**done, "output": run.agent.NO_RESULT}]
    with contextlib.closing(run.History(agent_mlld, tmp_path)) as history:
        assert history.pair_calls(items, run.agent.NO_RESULT) == 1
        assert items == expected
        assert history.pair_calls(items, run.agent.NO_RESULT) == 0


def test_resume_repairs_edited_call_before_new_prompt(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say("First")], [fakes.say("Second")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    call = {"type": "function_call", "call_id": "missing", "name": "mlld", "arguments": "{}"}
    (directory / "transcript.json").write_text(json.dumps([call]))
    assert run.main(["--resume", directory.name, "-p", "Continue"]) == 0
    first, result, prompt = server.requests[-1]["input"]
    assert first == call and prompt["role"] == "user"
    assert result == {"type": "function_call_output", "call_id": "missing", "output": run.agent.NO_RESULT}
    assert replay_screen(directory)["items"] == fakes.transcript(directory)
