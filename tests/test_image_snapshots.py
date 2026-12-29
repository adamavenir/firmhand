"""An explicit local image is a snapshot of what was seen, not a live link to a changing file."""
from __future__ import annotations

import base64
import json

import pytest

from fake_providers import FakeChat
from fakes import FakeResponses, make_session, say, transcript
from firmhand import session
from firmhand.runtime import providers
from firmhand.host.stream import StreamingClient as Agent
from test_anthropic_images import PNG


def picture(url):
    return {"type": "image_url", "image_url": {"url": url, "detail": "low"}}


def add(h, *parts):
    path = h / "transcript.json"
    items = transcript(h) if path.exists() else []
    items.append({"role": "user", "content": [{"type": "text", "text": "inspect"}, *parts]})
    path.write_text(json.dumps({"items": items}))


def sent_images(body):
    return [p["image_url"] for m in body["messages"] if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"]


def test_snapshot_is_stable_across_edits_restarts_and_same_name_reuse(tmp_path):
    srv = FakeChat([{"content": "ok"}] * 3)
    try:
        h = make_session(tmp_path, srv.url, provider="openai-chat", auth="none")
        path = tmp_path / "work" / "screen shot.png"
        path.write_bytes(PNG)
        a = Agent(h)
        a.start()
        a.before_submit()
        add(h, picture(path.as_uri()), picture(path.name))
        assert a.submit("inspect")[0] == "replied"
        first = sent_images(srv.requests[0])
        assert len(first) == 2 and first[0] == first[1]
        assert first[0] == {"url": "data:image/png;base64," + base64.b64encode(PNG).decode(), "detail": "low"}
        assert len(list((h / "image-blobs").iterdir())) == 1
        assert "base64" not in (h / "transcript.json").read_text()
        path.write_bytes(PNG + b"second")
        add(h, picture(str(path)))
        assert a.submit("compare")[0] == "replied"
        both = sent_images(srv.requests[1])
        assert both[:2] == first and both[2] != first[0]
        path.unlink()
        assert Agent(h).run() == 0
        assert sent_images(srv.requests[2]) == both
    finally:
        srv.close()


def test_missing_or_invalid_image_does_not_remove_valid_neighbors(tmp_path):
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, auth="none")
        work = tmp_path / "work"
        (work / "a.png").write_bytes(PNG)
        (work / "b.png").write_text("not an image")
        agent = Agent(h)
        agent.start()
        agent.before_submit()
        agent.items = [agent.provider.user([{"type": "input_image", "image_url": url} for url in
                       ("a.png", "./b.png", "file:///nonexistent/image.png", "https://example.test/ok.png")])]
        agent.save_transcript()
        agent.save_meta()
        assert Agent(h).run() == 0
        parts = srv.requests[0]["input"][0]["content"]
        assert parts[0]["image_url"].startswith("data:image/png;base64,")
        assert [p["type"] for p in parts] == ["input_image", "input_text", "input_text", "input_image"]
        assert parts[3]["image_url"] == "https://example.test/ok.png"
    finally:
        srv.close()


def test_fork_masks_a_replaced_protected_result_before_saving_the_copy(tmp_path):
    folder = session.create(tmp_path, interactive=True, overrides={"provider": providers.CHAT})
    parent = Agent(folder)
    parent.start()
    parent.withheld.add("private")
    parent.items = [{"role": "tool", "tool_call_id": "private", "content": "[withheld: secret]"}]
    parent.save_transcript()
    parent.save_meta()
    branch = session.fork(folder, items=[dict(parent.items[0], content="replacement")])
    assert transcript(branch) == parent.items
    assert "replacement" not in (branch / ".state" / "transcript.last_good.json").read_text()


def test_fork_and_provider_switch_replay_the_same_snapshot(tmp_path):
    from firmhand.copilot_bridge import history
    from firmhand.runtime import imagefiles

    d = session.create(tmp_path, interactive=True, overrides={"provider": providers.CHAT})
    path = tmp_path / "plot.png"
    path.write_bytes(PNG)
    a = Agent(d)
    a.start()
    a.items = [{"role": "user", "content": [picture(path.as_uri())]}]
    a.save_transcript()
    a.save_meta()
    path.unlink()
    branch = session.fork(d)
    other = Agent(branch)
    other.start()
    for target in (providers.RESPONSES, providers.ANTHROPIC, providers.CHAT, providers.COPILOT):
        other.switch_api("demo", target)
        wire = imagefiles.outgoing(other, target)
        assert base64.b64encode(PNG).decode() in json.dumps(wire)
        assert "base64" not in (branch / "transcript.json").read_text()
        if target == providers.COPILOT:
            blob = history(wire)[0]["data"]["attachments"][0]
            assert base64.b64decode(blob["data"]) == PNG


@pytest.mark.parametrize("bad", ["file://other-host/shot.png", "file:///etc/shot.png", "firmhand-image:invalid"])
def test_only_explicit_local_user_attachments_are_read(tmp_path, bad):
    srv = FakeChat([{"content": "ok"}])
    try:
        h = make_session(tmp_path, srv.url, provider="openai-chat", auth="none")
        add(h, picture(bad), {"type": "text", "text": "file:///tmp/text.png"})
        a = Agent(h)
        a.start()
        a.before_submit()
        a.save_meta()
        assert a.run() == 0
        sent = srv.requests[0]["messages"][1]["content"]
        assert sent[1]["type"] == "text" and "image not sent" in sent[1]["text"]
        assert sent[2]["text"] == "file:///tmp/text.png"
        assert not (h / "image-blobs").exists()
    finally:
        srv.close()


def test_oversize_and_damaged_snapshots_are_not_sent(tmp_path):
    srv = FakeChat([{"content": "ok"}] * 2)
    try:
        h = make_session(tmp_path, srv.url, provider="openai-chat", auth="none", image_max_bytes=len(PNG))
        work = tmp_path / "work"
        (work / "small.png").write_bytes(PNG)
        (work / "large.png").write_bytes(PNG + b"oversize")
        a = Agent(h)
        a.start()
        a.before_submit()
        add(h, picture("small.png"), picture("large.png"))
        assert a.submit("inspect")[0] == "replied"
        assert len(sent_images(srv.requests[0])) == 1
        next((h / "image-blobs").iterdir()).write_bytes(PNG + b"changed")
        assert a.submit("next")[0] == "replied"
        assert not sent_images(srv.requests[1])
    finally:
        srv.close()


def test_legacy_history_resolves_localhost_uri_before_first_request(tmp_path):
    srv = FakeChat([{"content": "ok"}])
    try:
        h = make_session(tmp_path, srv.url, provider="openai-chat", auth="none")
        path = tmp_path / "work" / "plot #1.png"
        path.write_bytes(PNG)
        add(h, picture(path.as_uri().replace("file:///", "FILE://localhost/")))
        a = Agent(h)
        a.start()
        a.before_submit()
        a.save_meta()
        assert Agent(h).run() == 0
        assert sent_images(srv.requests[0])[0]["url"].endswith(base64.b64encode(PNG).decode())
        assert "firmhand-image:" in json.dumps(transcript(h))
    finally:
        srv.close()
