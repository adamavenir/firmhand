import copy
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from firmhand.host import driver as run

EXAMPLE = Path(__file__).parents[2] / "examples/firmhandshake"
IDS = {"invitation": "i1", "connection": "c1", "revision": 1}


def terms(expires=30, alice=(3, 3, 2), bob=(3, 3, 2)):
    names = ("send", "receive", "replies")
    return {"expires": expires, "grants": {"alice": dict(zip(names, alice)), "bob": dict(zip(names, bob))}}


def offer(**changes):
    return {"version": 1, **IDS, "from": "alice", "to": "bob", "purpose": "Compare", "terms": terms(), **changes}


def message(id="m1", to="bob", **changes):
    return {"connection": "c1", "revision": 1, "id": id, "to": to, "kind": "message", "text": "hello", **changes}


@pytest.fixture
def example(tmp_path, monkeypatch, agent_mlld):
    # mlld may write run state beside a script, so it never runs inside the checkout.
    root = tmp_path / "firmhandshake"
    shutil.copytree(EXAMPLE, root)
    monkeypatch.setenv("HOME", str(tmp_path))
    return root


@pytest.fixture
def call(example, agent_mlld):
    command = [agent_mlld, "serve", "live", "--stdio"]
    live = run.mlldlive.LiveMlld(command, str(example), dict(os.environ), os.devnull)

    def invoke(function, **args):
        before = copy.deepcopy(args.get("state"))
        frame = live.request("call", module="./handshake.mld", function=function, args=args, noEffects=True).wait(10)
        assert "error" not in frame, frame.get("error")
        value = frame["result"]["value"]
        if value["effect"]["kind"] == "refused":
            assert value["state"] == before and value["effect"]["wake"] is None
        return value["state"], value["effect"]

    try:
        yield invoke
    finally:
        live.close()


@pytest.fixture
def connect(call):
    def activate(agreed=None, revision=1):
        agreed = agreed or terms()
        answer = {**IDS, "revision": revision, "terms": agreed}
        state, effect = call("invite", sender="alice", offer=offer(revision=revision), now=0)
        assert effect == {"kind": "invited", "wake": None}
        state, effect = call("accept", state=state, sender="bob", answer=answer, now=1)
        assert effect == {"kind": "accepted", "wake": None}
        state, effect = call("confirm", state=state, sender="alice", answer=answer, now=2)
        assert effect == {"kind": "activated", "wake": None}
        return state

    return activate


def reason(result):
    assert result[1]["kind"] == "refused", result[1]
    return result[1]["reason"]


def test_demo_runs_a_bounded_exchange(example, agent_mlld):
    done = subprocess.run([agent_mlld, "demo.mld"], cwd=example, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout)
    assert [e["kind"] for e in result["setup"]] == ["invited", "accepted", "activated"]
    assert all(e["wake"] is None for e in result["setup"])
    assert [(e["to"], e["wake"]) for e in result["exchange"]] == [
        ("bob", "bob"), ("alice", "alice"), ("bob", "bob"), ("alice", None)]
    assert result["used"] == {"alice": {"send": 2, "receive": 2, "replies": 1},
                              "bob": {"send": 2, "receive": 2, "replies": 2}}
    assert [e["kind"] for e in result["ending"]] == ["closed", "refused"]


def test_only_mutual_consent_to_the_current_revision_activates(call):
    first, _ = call("invite", sender="alice", offer=offer(), now=0)
    assert reason(call("deliver", state=first, sender="alice", message=message(), now=1)) == "not active"
    state, _ = call("revise", state=first, sender="alice", offer=offer(revision=2), now=1)
    good = {**IDS, "revision": 2, "terms": terms(20)}

    def accept(sender="bob", now=2, **changes):
        return call("accept", state=state, sender=sender, answer={**good, **changes}, now=now)

    assert reason(accept(revision=1)) == "stale revision"
    assert reason(accept(revision=3)) == "stale revision"
    assert reason(accept(connection="c2")) == "wrong connection"
    assert reason(accept(sender="alice")) == "wrong sender"
    assert reason(accept(sender="mallory")) == "wrong sender"
    assert reason(accept(terms=terms(bob=(4, 3, 2)))) == "wider terms"
    assert reason(accept(terms=terms(31))) == "wider terms"
    assert reason(accept(terms={**terms(), "tools": True})) == "invalid terms"
    assert reason(accept(now=20)) == "expired"
    state, _ = accept()
    assert reason(accept()) == "not pending"
    assert reason(call("deliver", state=state, sender="bob", message=message(to="alice"), now=3)) == "not active"

    def confirm(sender="alice", **changes):
        return call("confirm", state=state, sender=sender, answer={**good, **changes}, now=3)

    assert reason(confirm(sender="bob")) == "wrong sender"
    assert reason(confirm(revision=1)) == "stale revision"
    assert reason(confirm(terms=terms())) == "mismatched terms"
    assert confirm()[1]["kind"] == "activated"


def test_messages_stay_on_the_agreed_connection(call, connect):
    state = connect(revision=2)

    def send(sender="alice", now=3, **changes):
        return call("deliver", state=state, sender=sender, message=message(**{"revision": 2, **changes}), now=now)

    assert reason(send(revision=1)) == "stale revision"
    assert reason(send(revision=3)) == "stale revision"
    assert reason(send(connection="c2")) == "wrong connection"
    assert reason(send(to="carol")) == "wrong recipient"
    assert reason(send(to="alice")) == "wrong recipient"
    assert reason(send(sender="carol")) == "wrong sender"
    assert reason(send(forward="carol")) == "invalid message"
    assert reason(send(kind="control")) == "invalid message"
    assert reason(send(now=30)) == "expired"
    state, effect = send()
    assert effect["wake"] == "bob"
    assert effect["message"] == {"from": "alice", "id": "m1", "text": "hello"}
    assert reason(send()) == "duplicate"
    assert reason(send(text="changed")) == "conflicting id"


def test_direction_needs_both_sides_and_receive_only_never_wakes(call, connect):
    state = connect(terms(alice=(2, 0, 0), bob=(3, 3, 2)))
    state, effect = call("deliver", state=state, sender="alice", message=message(), now=3)
    assert effect["kind"] == "delivered" and effect["wake"] is None
    refused = call("deliver", state=state, sender="bob", message=message(to="alice"), now=3)
    assert reason(refused) == "direction not granted"


def test_message_and_reply_budgets_are_separate(call, connect):
    state = connect(terms(alice=(2, 3, 0), bob=(3, 3, 1)))
    state, effect = call("deliver", state=state, sender="alice", message=message("m1"), now=3)
    assert effect["wake"] == "bob"
    state, effect = call("deliver", state=state, sender="alice", message=message("m2"), now=3)
    assert effect["wake"] is None
    assert reason(call("deliver", state=state, sender="alice", message=message("m3"), now=3)) == "budget exhausted"

    def reply(id, to_id):
        return call("deliver", state=state, sender="bob", now=4,
                    message=message(id, "alice", kind="reply", reply_to=to_id))

    assert reason(reply("r2", "m2")) == "no reply turn"
    state, effect = reply("r1", "m1")
    assert effect["kind"] == "delivered" and effect["wake"] is None
    assert reason(reply("r3", "m1")) == "no reply turn"


@pytest.mark.parametrize("sender", ["alice", "bob"])
def test_either_side_can_stop_and_late_events_stay_refused(call, connect, sender):
    state = connect()
    state, _ = call("deliver", state=state, sender="alice", message=message(), now=3)
    assert reason(call("stop", state=state, sender="carol")) == "wrong sender"
    state, effect = call("stop", state=state, sender=sender)
    assert effect == {"kind": "closed", "by": sender, "wake": None}
    late = message("r1", "alice", kind="reply", reply_to="m1")
    assert reason(call("deliver", state=state, sender="bob", message=late, now=4)) == "not active"
    answer = {**IDS, "terms": terms()}
    assert reason(call("accept", state=state, sender="bob", answer=answer, now=4)) == "not pending"
    assert reason(call("confirm", state=state, sender="alice", answer=answer, now=4)) == "not accepted"
