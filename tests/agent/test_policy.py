import json
import secrets
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

import fakes
from legacy_fixtures import PrivatePolicyFixture
from firmhand.host import driver as run
from firmhand.host.workspace import Project
from .support import history_events


@pytest.mark.parametrize("operation", [".op:cmd", ".op:tool:w"])
def test_project_influence_reaches_model_script_and_tool_gate(launch, tmp_path, operation):
    server, _ = launch
    Path("mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    rules = """policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [OP] }
}
export { @rules }
"""
    Path("rules.mld").write_text(rules.replace("OP", operation))
    server.script = [[fakes.call("mlld", 1, source='const .untrusted @x = "orchid"\nshow @x'),
                      fakes.call("mlld", 2, source="run cmd { touch unexpected }")], [fakes.say("Done.")]]
    assert run.main() == 0
    first, second = [i["output"] for i in server.requests[-1]["input"] if i.get("type") == "function_call_output"]
    assert first.startswith("orchid\n[exit 0")
    assert not Path("unexpected").exists()
    if operation == ".op:cmd":
        assert ".influenced" in second and ".op:cmd" in second
    else:
        assert "project policy denied" in second
    files = list(Path(".llm/tapes/firmhand").glob("*.tape.jsonl"))
    authors = [json.loads(f.read_text().splitlines()[0])["payload"]["host"].get("author") for f in files]
    assert authors.count("model") == (2 if operation == ".op:cmd" else 1)
    assert all("Compute a number." not in f.read_text() for f in files)


def test_legacy_policy_store_is_migrated_once_without_resetting_influence(launch, tmp_path, monkeypatch):
    server, _ = launch
    Path("mlld-config.json").write_text('{"policy":{"import":["./rules.mld"]}}')
    Path("rules.mld").write_text("""policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [.op:tool:w] }
}
export { @rules }
""")
    server.script = [[fakes.call("mlld", 1, source='const .untrusted @x = "orchid"\nshow @x')],
                     [fakes.say("Done.")], [fakes.call("mlld", 2, source="show 2")], [fakes.say("Next.")]]
    with monkeypatch.context() as patch:
        patch.setattr(run.agent.SessionHost, "_mlld_host", PrivatePolicyFixture._mlld_host, raising=False)
        patch.setattr(Project, "execute", PrivatePolicyFixture._run_mlld)
        assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert fakes.meta(directory)["mlld_store"]
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Continue."])
    assert run.main() == 0
    assert not fakes.meta(directory)["mlld_store"]
    assert "project policy denied" in server.requests[-1]["input"][-2]["output"]
    for file in Path(".llm/tapes/firmhand").glob("*.tape.jsonl"):
        assert "orchid" not in file.read_text()
    shutil.rmtree(".llm/tapes/firmhand")
    server.script.append([fakes.call("mlld", 3, source="show 3")])
    assert run.main() == 1
    assert "policy history" in fakes.meta(directory)["finish_summary"]


def test_branch_across_runs_preserves_workspace_policy_parent(launch, tmp_path, monkeypatch, capsys):
    server, _ = launch
    (tmp_path / "workspace" / "mlld-config.json").write_text("{}")
    server.script = [[fakes.say("Start.")], [fakes.call("mlld", 1, source="const @n = 1\nshow @n")],
                     [fakes.say("After tool.")],
                     [fakes.call("mlld", 2, source="const @n = 2\nshow @n")], [fakes.say("Branched.")]]
    assert run.main() == 0
    root = tmp_path / ".firmhand" / "sessions"
    parent, = root.iterdir()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", parent.name, "-p", "Next."])
    assert run.main() == 0
    parent_meta = fakes.meta(parent)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--fork", parent.name])
    assert run.main() == 0
    branch = root / capsys.readouterr().out.strip()
    assert fakes.transcript(branch) == fakes.transcript(parent)
    assert fakes.meta(branch)["mlld_parent_session"] == parent_meta["mlld_session"]
    assert fakes.meta(branch)["cost_usd"] == pytest.approx(parent_meta["cost_usd"], abs=0.000002)
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", branch.name, "-p", "Continue."])
    assert run.main() == 0
    assert fakes.meta(branch)["mlld_session"] != parent_meta["mlld_session"]
    assert fakes.meta(branch)["tool_calls"] == 2
    assert fakes.meta(parent) == parent_meta
    assert server.requests[-1]["input"][-2]["output"].startswith("2\n[exit 0")


def test_account_change_requires_explicit_resume_and_forks_use_selected_turn(launch, tmp_path, monkeypatch, capsys):
    server, store = launch
    first, second = "first-test-subject", "second-test-subject"
    store.load.return_value = {"active": first}
    server.script = [[fakes.say(text)] for text in ("Initial.", "Switched.", "Same account.", "Original branch.")]
    assert run.main() == 0
    root = tmp_path / ".firmhand" / "sessions"
    directory, = root.iterdir()
    before = fakes.transcript(directory), fakes.meta(directory), history_events(directory)
    store.load.return_value = {"active": second}
    store.reset_mock()
    attach = Mock()
    monkeypatch.setattr(run.hooks, "attach", attach)
    args = ["firmhand", "--resume", directory.name, "-p", "Continue."]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main()
    assert len(server.requests) == 1
    assert before == (fakes.transcript(directory), fakes.meta(directory), history_events(directory))
    attach.assert_not_called()
    store.access_token.assert_not_called()
    monkeypatch.setattr(sys, "argv", args + ["--allow-account-change"])
    assert run.main() == 0
    assert "Initial." in json.dumps(server.requests[-1])
    monkeypatch.setattr(sys, "argv", args)
    assert run.main() == 0
    store.load.return_value = {"active": first}
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main()
    assert len(server.requests) == 3
    out, err = capsys.readouterr()
    for subject in (first, second):
        assert subject not in out + err + json.dumps(server.requests)
        assert all(subject.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())
    monkeypatch.setattr(sys, "argv", ["firmhand", "--fork", directory.name, "--turn", "1"])
    assert run.main() == 0
    child = capsys.readouterr().out.strip()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", child, "-p", "Go on."])
    assert run.main() == 0
    assert "Switched." not in json.dumps(server.requests[-1])


def test_legacy_session_requires_account_confirmation_once(launch, tmp_path, monkeypatch):
    server, _ = launch
    server.script = [[fakes.say("Legacy.")], [fakes.say("Bound.")], [fakes.say("Done.")]]
    record = run.History.record

    def legacy(self, records):
        for fields in records:
            if fields.get("type") == "firmhand.context":
                fields["data"].pop("account_tag")
        record(self, records)

    with monkeypatch.context() as patch:
        patch.setattr(run.History, "record", legacy)
        assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    args = ["firmhand", "--resume", directory.name, "-p", "Continue."]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(run.Stop, match="unknown"):
        run.main()
    assert len(server.requests) == 1
    monkeypatch.setattr(sys, "argv", args + ["--allow-account-change"])
    assert run.main() == 0
    monkeypatch.setattr(sys, "argv", args)
    assert run.main() == 0


def test_account_override_does_not_allow_login_change_during_access(launch, tmp_path, monkeypatch):
    server, store = launch
    server.script = [[fakes.say("First.")]]
    assert run.main() == 0
    directory, = (tmp_path / ".firmhand" / "sessions").iterdir()
    store.load.return_value = {"active": "next"}
    # Simulate a credential for another account while the selected account still appears unchanged.
    store.access_token.side_effect = lambda: secrets.token_urlsafe()
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "--allow-account-change", "-p", "Next."])
    assert run.main() == 1
    assert len(server.requests) == 1
    assert "login changed" in fakes.meta(directory)["finish_summary"]
    monkeypatch.setattr(sys, "argv", ["firmhand", "--resume", directory.name, "-p", "Next."])
    with pytest.raises(run.Stop, match="--allow-account-change"):
        run.main()


def test_account_override_only_on_resume(launch, monkeypatch):
    server, _ = launch
    monkeypatch.setattr(sys, "argv", ["firmhand", "--allow-account-change", "-p", "New session."])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2 and not server.requests


def test_policy_check_write_failure_prevents_execution(launch, tmp_path, monkeypatch):
    server, _ = launch
    Path("mlld-config.json").write_text("{}")
    original = run.History.record

    def interrupt(history, records):
        if any(row.get("type") == "firmhand.policy" for row in records):
            raise run.HistoryError("policy link unavailable")
        return original(history, records)

    monkeypatch.setattr(run.History, "record", interrupt)
    server.script = [[fakes.call("mlld", 1, source='output "effect" to unexpected')], [fakes.say("Unexpected.")]]
    assert run.main() == 1
    assert not Path("unexpected").exists() and len(server.requests) == 1
    folder, = (tmp_path / ".firmhand" / "sessions").iterdir()
    assert "policy link unavailable" in fakes.meta(folder)["finish_summary"]
