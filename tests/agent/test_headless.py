import io
import json
import sys

import pytest

import fakes
from firmhand.host import driver, headless


def test_machine_resume(launch, capsys, monkeypatch, tmp_path):
    server, _ = launch
    server.script = [[fakes.call("mlld", 1, source='show "private-result"', description="private-title")],
                     [fakes.say("answer\ncontinued")], [fakes.say("resumed")]]
    monkeypatch.setattr(sys, "stdin", io.StringIO("private question\nsecond line"))
    assert driver.main(["--json", "--stdin"], default_tui=True) == 0
    output = capsys.readouterr()
    wire = output.out
    assert "private" not in wire + output.err
    rows = list(map(json.loads, wire.splitlines()))
    assert [r["event"] for r in rows] == ["session.started", "context", "tool.started", "tool.completed",
                                         "context", "turn.completed"]
    sid = rows[0]["id"]
    assert rows[2]["id"] == rows[3]["id"] and rows[2]["tool"] == "mlld"
    assert rows[-1]["calls"] == 2 and rows[-1]["result"] == "answer\ncontinued"
    assert driver.main(["--json", "--resume", sid, "-p", "continue"]) == 0
    resumed = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert resumed[0]["id"] == sid and resumed[-1]["id"] == sid
    assert resumed[-1]["calls"] == 1 and resumed[-1]["result"] == "resumed"
    assert "private question" in str(server.requests[-1])
    path = driver.session_directory(sid) / "replies.jsonl"
    assert not path.stat().st_mode & 0o077
    assert "private" not in path.read_text()
    assert list(map(json.loads, path.read_text().splitlines())) == [
        {k: v for k, v in r.items() if k != "event"} for r in (rows[-1], resumed[-1])]


def test_machine_requires_task(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(" "))
    for mode in ("--chat", "--stdin", "--tui", "--sessions"):
        with pytest.raises(SystemExit, match="2"):
            driver.main(["--json", mode])


def test_machine_failed_turn_has_no_receipt(launch, capsys, monkeypatch):
    monkeypatch.setattr(driver.Driver, "run_driver", lambda self: ("error", "private diagnostic"))
    assert driver.main(["--json", "-p", "test"]) == 1
    output = capsys.readouterr()
    wire = output.out
    assert "private diagnostic" not in wire + output.err
    start, failed = map(json.loads, wire.splitlines())
    assert failed["event"] == "turn.failed" and failed["calls"] == 0
    assert not (driver.session.sessions_dir() / start["id"] / "replies.jsonl").exists()


@pytest.mark.parametrize("empty", [False, True])
def test_machine_export_failure_reports_usage_once(launch, capsys, monkeypatch, empty):
    def finish_once(self):
        self.host.meta["model_calls"] = 1
        self.host.meta["output_tokens"] = 17
        return "done", "" if empty else "private answer"

    def full(self, receipt):
        assert not empty
        raise OSError("private disk failure")

    monkeypatch.setattr(driver.Driver, "run_driver", finish_once)
    monkeypatch.setattr(headless.JsonHost, "append_receipt", full)
    with pytest.raises(OSError, match="inspect the session"):
        driver.main(["--json", "-p", "test"])
    output = capsys.readouterr()
    assert "private" not in output.out + output.err
    start, failed = map(json.loads, output.out.splitlines())
    assert failed["event"] == "turn.failed" and failed["status"] == "persistence_error"
    assert failed["id"] == start["id"] and failed["usage"]["output"] == 17


def test_machine_fork_isolated(launch, capsys, tmp_path):
    server, store = launch
    (tmp_path / "mlld-config.json").write_text("{}")
    server.script = [[fakes.say("original result")], [fakes.say("branch result")]]
    assert driver.main(["--json", "-p", "start"]) == 0
    first = json.loads(capsys.readouterr().out.splitlines()[-1])
    parent = driver.session_directory(first["id"])

    def snapshot():
        files = [parent / "replies.jsonl", *(parent / ".llm/tapes/history").glob("*.tape.jsonl")]
        assert len(files) > 1
        return {f: f.read_bytes() for f in files}

    before = snapshot()
    assert driver.main(["--fork", parent.name]) == 0
    child = driver.session_directory(capsys.readouterr().out.strip())
    receipt = child / "replies.jsonl"
    assert not receipt.exists()
    args = ["--json", "--resume", child.name, "-p", "continue"]
    store.load.return_value = {"active": "other"}
    with pytest.raises(driver.Stop, match="--allow-account-change"):
        driver.main(args)
    assert not capsys.readouterr().out and not receipt.exists() and len(server.requests) == 1
    store.load.return_value = {"active": "original"}
    assert driver.main(args) == 0
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert last["id"] == child.name != parent.name
    assert last["calls"] == 1 and last["usage"] == dict(first["usage"], input=101)
    assert json.loads(receipt.read_text())["result"] == "branch result"
    assert snapshot() == before and not (tmp_path / ".llm/tapes/history").exists()


def test_machine_refuses_torn_receipt(tmp_path):
    path = tmp_path / "replies.jsonl"
    before = b'{"id": "previous"}\n{"id":'
    path.write_bytes(before)
    host = headless.JsonHost(tmp_path)
    with pytest.raises(OSError, match="Incomplete prior receipt"):
        host.append_receipt({"id": "next"})
    assert path.read_bytes() == before
