import json
from pathlib import Path

import pytest

from firmhand.host import todos


def test_resume_branch_with_two_audiences_and_local_evidence(tmp_path):
    def run(text):
        return todos.execute(tmp_path, text)

    assert "No workspace todos" in run("")
    assert not (tmp_path / ".firmhand-work").exists()
    run("add graph Graphlinks")
    run("add graph/lib Test local links")
    run("add lib/emoji Resolve Café")
    run("paused lib Resume after review")
    run("active emoji Compare decomposed and composed titles")
    run("link emoji fray:hub/#tk-abc123")
    run("link emoji https://github.com/example/demo/issues/1")
    run("link emoji fray:hub/#tk-abc123")
    run("cite emoji src/section.rs")
    run("rename emoji Test Café")
    assert "1 active" in run("") and "Compare decomposed" in run("")
    assert "Back to: graph → lib" in run("lib/emoji")
    assert "Resume after review" in run("lib")
    assert "Test Café" in run("find #tk-abc123") and "Test Café" in run("find CAFÉ")
    row = json.loads(run("--json emoji"))["emoji"]
    assert row["trackers"] == ["fray:hub/#tk-abc123", "https://github.com/example/demo/issues/1"]
    assert row["evidence"] == ["src/section.rs"]
    run("unlink emoji fray:hub/#tk-abc123")
    assert "github.com" in run("emoji") and "fray:" not in run("emoji")
    run("uncite emoji src/section.rs")
    assert "Evidence" not in run("emoji")
    with pytest.raises(ValueError, match="children"):
        run("done lib")
    run("done emoji")
    run("done lib")
    with pytest.raises(ValueError, match="reopen"):
        run("open emoji")
    assert "Test Café" in run("done")
    assert "No workspace todos" in todos.execute(tmp_path / "other", "")


def test_no_clobber_on_invalid_changes_overlapping_edit_or_corruption(tmp_path):
    path = tmp_path / ".firmhand-work" / "todos.json"
    todos.execute(tmp_path, "add test Test")
    before = path.read_bytes()
    for bad in ("add test Duplicate", "add ghost/child Missing", "note test Oops\nnext", "link test", "done absent"):
        with pytest.raises(ValueError):
            todos.execute(tmp_path, bad)
        assert path.read_bytes() == before
    draft = path.with_suffix(".new")
    draft.write_text("other writer")
    with pytest.raises(ValueError, match="in progress"):
        todos.execute(tmp_path, "done test")
    assert draft.read_text() == "other writer" and path.read_bytes() == before
    draft.unlink()
    for invalid in ('{"test":{"title":"loop","status":"open","parent":"test"}}', '{"unfinished":'):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            todos.execute(tmp_path, "add another Another")
        assert path.read_text() == invalid and not draft.exists()


def test_todo_cli_and_tui_share_state_without_a_turn(launch, tmp_path, capsys):
    server, _ = launch
    assert todos.command(["add", "one", "First action"]) == 0
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from firmhand.host.terminal import Terminal
    from repl_driver import wait_until

    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          Terminal(list) as screen):
        def submit(text, expected):
            keys.send_text(text + "\r")
            wait_until(lambda: any(expected in screen.log.plain(i) for i in range(len(screen.log.lines))),
                       timeout=3, what=expected)

        submit("/todo one", "First action")
        screen.busy = True
        submit("/todo blocked one Waiting for a build", "Waiting for a build")
        submit("/todo open missing", "Unknown todo ID")
        assert screen.messages.empty() and not screen.queued
        assert not screen.editor.buffer.history.get_strings()
        screen.busy = False
    assert not server.requests
    assert not list((tmp_path / ".firmhand" / "sessions").glob("*"))
    assert "blocked" in todos.execute(Path.cwd(), "one")
    capsys.readouterr()
    assert todos.command(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["one"]["note"] == "Waiting for a build"


def test_watch_changes_stick_until_ack_and_errors_do_not_replace_a_reading(tmp_path, monkeypatch):
    from firmhand.host import todowatch

    monkeypatch.chdir(tmp_path)
    Path("deploy.mld").write_text("show 1")
    todos.execute(tmp_path, "add site Website")
    todos.execute(tmp_path, "blocked site Review release")
    cmd = ["watch", "site", "deploy", "deploy.mld", "--target", "demo"]
    samples = iter([b'{"revision":"v1","summary":"waiting"}',
                    b'{"revision":"v1","summary":"waiting"}',
                    b'{"revision":"v2","summary":"released"}'])
    monkeypatch.setattr(todowatch, "probe", lambda *_: next(samples))
    sleeps = []
    monkeypatch.setattr(todowatch.time, "sleep", sleeps.append)
    assert todos.command(cmd + ["--count", "5", "--every", "30"]) == 0
    assert sleeps == [30, 30]   # stop on first change
    assert "released" in todos.execute(tmp_path, "changes")
    assert "site" in todos.execute(tmp_path, "blocked")
    assert todos.command(cmd + ["--sample", '{"revision":"v2","summary":"released"}']) == 0
    assert "released" in todos.execute(tmp_path, "changes")
    assert todos.command(cmd + ["--sample", "not a status"]) == 1
    assert "last good: reported: released" in todos.execute(tmp_path, "changes")
    assert todos.command(cmd + ["--sample", '{"revision":"v2","summary":"ok"}']) == 0
    assert "changed" in todos.execute(tmp_path, "site")
    todos.execute(tmp_path, "ack site deploy")
    assert "No watch alerts" in todos.execute(tmp_path, "changes")
    assert todos.command(cmd[:-1] + ["other"]) == 1
    assert todos.command(["watch", "site", "ci", "deploy.mld", "--sample",
                          '{"revision":"abc","summary":"checks pending"}']) == 0
    assert set(todos.load(tmp_path / todos.FILE)["site"]["watches"]) == {"deploy", "ci"}
    todos.execute(tmp_path, "unwatch site deploy")
    assert "checks pending" in todos.execute(tmp_path, "site")


def test_detached_watch_cannot_reappear_after_a_late_read(tmp_path, monkeypatch):
    from firmhand.host import todowatch

    monkeypatch.chdir(tmp_path)
    Path("status.mld").write_text("show 1")
    todos.execute(tmp_path, "add example Test")
    cmd = ["watch", "example", "deploy", "status.mld"]
    assert todos.command(cmd + ["--sample", '{"revision":"v1","summary":"waiting"}']) == 0

    def detach(*_):
        todos.execute(tmp_path, "unwatch example deploy")
        return b'{"revision":"v2","summary":"stale"}'

    monkeypatch.setattr(todowatch, "probe", detach)
    assert todos.command(cmd) == 1
    assert not todos.load(tmp_path / todos.FILE)["example"]["watches"]


def test_deploy_probe_on_real_mlld_uses_only_a_local_file(tmp_path, monkeypatch, agent_mlld):
    import shutil

    examples = Path(__file__).resolve().parents[2] / "examples" / "todo"
    shutil.copy(examples / "deploy.mld", tmp_path)
    monkeypatch.setenv("FIRMHAND_MLLD_BIN", agent_mlld)
    monkeypatch.chdir(tmp_path)
    todos.execute(tmp_path, "add site Website")
    cmd = ["watch", "site", "deploy", "deploy.mld", "--target", "deploy.json"]
    for phase in ("running", "failed"):
        Path("deploy.json").write_text(json.dumps({"revision": "r1", "state": phase}))
        assert todos.command(cmd) == 0
    assert "Deploy r1 · failed" in todos.execute(tmp_path, "changes")
    assert "open" in todos.execute(tmp_path, "site")


def test_gardening_compares_local_evidence_not_poll_times_or_external_status(tmp_path):
    def run(text):
        return todos.execute(tmp_path, text)

    def stamp():
        return todos.garden_stamp(json.loads(run("--json"))["site"])

    run("add site Publish website")
    assert "No tracked" in run("garden")
    run("link site opgate:proposal")
    run("link site fray:thread")
    first = stamp()
    assert first in run("garden") and "fray:thread" in run("garden")
    run(f"garden site {first} No update needed")
    assert "No tracked" in run("garden") and "No update needed" in run("site")
    run("cite site receipt-2")
    with pytest.raises(ValueError, match="changed"):
        run(f"garden site {first} stale")
    run("done site")
    assert "receipt-2" in run("garden") and "done" in run("garden")
    run(f"garden site {stamp()} Reviewed proposal v4")
    assert "No tracked" in run("garden")
    reading = {"script": "deploy.mld", "target": "site", "revision": "R1", "checked": "now", "summary": "ok"}
    todos.update(tmp_path / todos.FILE, lambda rows: rows["site"].update(watches={"deploy": reading}))
    assert "R1" not in run("garden") and "ok" in run("garden")
    run(f"garden site {stamp()} No edits")
    todos.update(tmp_path / todos.FILE, lambda rows: rows["site"]["watches"]["deploy"].update(checked="later"))
    assert "No tracked" in run("garden")
    todos.update(tmp_path / todos.FILE, lambda rows: rows["site"]["watches"]["deploy"].update(revision="R2"))
    assert "Publish website" in run("garden")
