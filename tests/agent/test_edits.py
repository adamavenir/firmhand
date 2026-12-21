import contextlib
import json

import fakes
from firmhand.host import driver as run
from .support import replay_screen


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
        for after in ([], before, swapped, [label, before[1]], [*before, {"role": "user", "content": [url]}],
                      [{"role": "user", "content": ["rewritten", new]}],
                      [*before, {"role": "user", "content": ["🐳" * 400, new]}],
                      [*before, {"role": "user", "content": ["🐳" * 401, new]}]):
            edited, plan = history.merge_edit(before, after, tail, 10000, "mid-turn")
            assert edited == after and plan["items"] == after + tail
            estimate, i0, i1 = run.agent.estimate_tokens(10000, before, after)
            assert (plan["estimate"], plan["images_before"], plan["images_after"]) == (estimate, i0, i1)
            viewed = [run.agent.image_size(value) for value in plan["viewed"]] if plan["viewed"] else None
            assert viewed == run.agent.viewed_images(before, after)
        _, plan = history.merge_edit(before, swapped, [], 0, "between turns")
        assert plan["estimate"] is None and plan["viewed"] is None


def test_repair_plan_pairs_each_group_in_dispatch_order(agent_mlld, tmp_path):
    def call(key):
        return {"type": "function_call", "call_id": key, "arguments": "{}"}

    items = [call("one"), call("two"), call("three"),
             {"type": "function_call_output", "call_id": "two", "output": "done"},
             {"type": "message", "role": "user", "content": "next"}, call("four")]
    expected = list(items)
    assert run.providers.Responses().pair_calls(expected, run.agent.NO_RESULT) == 3
    with contextlib.closing(run.History(agent_mlld, tmp_path)) as history:
        assert history.pair_calls(items, run.agent.NO_RESULT) == 3
        assert items == expected
        assert history.pair_calls(items, run.agent.NO_RESULT) == 0
        assert items == expected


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
