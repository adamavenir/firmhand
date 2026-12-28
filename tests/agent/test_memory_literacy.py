"""Run the example as printed, outside the checkout. No provider or bundled skill installation."""

import json
import shutil
import subprocess
from pathlib import Path

from firmhand import usercommands
from firmhand.host.sessions import native_context


SKILL = Path(__file__).parents[2] / "examples" / "memory-literacy" / "SKILL.md"


def test_memory_literacy_is_opt_in(tmp_path, isolated_home):
    target = tmp_path / ".agents" / "skills" / SKILL.parent.name / SKILL.name
    target.parent.mkdir(parents=True)
    shutil.copyfile(SKILL, target)
    request = "/memory-literacy Reconcile the retests"
    assert usercommands.expand(tmp_path, request, project=False) is None
    expanded = usercommands.expand(tmp_path, request)
    assert str(target) in expanded
    assert expanded.endswith("Reconcile the retests")


def test_installed_skill_is_discoverable_without_loading_the_body(tmp_path, isolated_home, agent_mlld):
    work = tmp_path / "workspace"
    work.mkdir()
    for base, trusted in [(work / ".agents", True), (isolated_home, False)]:
        target = base / "skills" / SKILL.parent.name / SKILL.name
        target.parent.mkdir(parents=True)
        shutil.copyfile(SKILL, target)
        context = native_context(agent_mlld, work, project=trusted, mcp_names=[])
        assert "memory-literacy: Reconstruct project decisions" in context
        assert str(target) in context
        assert "# Memory literacy" not in context
        assert str(target) in usercommands.expand(work, "/memory-literacy", project=trusted)


def run_example(root, binary, number):
    query = SKILL.read_text(encoding="utf-8").split("```mlld\n")[number].split("```")[0]
    (root / "read.mld").write_text(query, encoding="utf-8")
    result = subprocess.run([binary, "read.mld"], cwd=root, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return result.stdout.rstrip("\n")


def run_query(root, binary, files):
    notes = root / "notes"
    notes.mkdir()
    for name, text in files.items():
        (notes / name).write_text(text, encoding="utf-8")
    return run_example(root, binary, 2)


def test_bounded_reader_keeps_drift_outside_the_selected_group(tmp_path, agent_mlld, isolated_home):
    reader = """exe @walk(topic) = [
  => [{ id: "contract", status: "same" }, { id: "correction", status: "changed" }]
]
exe @fetch(id) = [
  let @unit = "x"
  let @body = @id == "contract" ? "terms" : @unit.repeat(15000)
  => { file: @id, status: "same", body: @body }
]
export { @walk, @fetch }
"""
    (tmp_path / "index.mld").write_text(reader, encoding="utf-8")
    result = run_example(tmp_path, agent_mlld, 1)
    assert result.startswith("correction\n\ncontract | same | terms\n\ntrial | same | xxx")
    assert len(result) == 14000


def test_query_preserves_attribution_and_excludes_unmatched_lines(tmp_path, agent_mlld, isolated_home):
    result = run_query(tmp_path, agent_mlld, {
        "a.md": "irrelevant\nBLOCKED\nRetest: partial\n",
        "b.md": "not relevant\n",
    })
    assert "a.md | 2 | 23 | BLOCKED\nRetest: partial" in result
    assert "b.md | 0 | 0 |" in result
    assert "relevant" not in result


def test_query_limits_the_whole_page_and_each_excerpt(tmp_path, agent_mlld, isolated_home):
    text = "blocked" + "x" * 2000 + "end of long line"
    result = run_query(tmp_path, agent_mlld, {f"note-{n}.md": text for n in range(12)})
    assert len(result) == 12000
    assert f" | 1 | {len(text)} | blocked" in result
    assert "end of long line" not in result


def test_new_reader_checks_the_saved_section_without_repinning(tmp_path, agent_mlld, isolated_home):
    example = SKILL.with_name("README.md").read_text(encoding="utf-8")
    report = tmp_path / "report.md"
    report.write_text(example.split("```markdown\n")[1].split("```")[0], encoding="utf-8")
    (tmp_path / "mlld-config.json").write_text("{}", encoding="utf-8")
    for name, block in zip(("save", "check"), example.split("```mlld\n")[1:]):
        (tmp_path / f"{name}.mld").write_text(block.split("```")[0], encoding="utf-8")

    def run(name):
        result = subprocess.run([agent_mlld, f"{name}.mld"], cwd=tmp_path, text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        return result.stdout

    run("save")
    stored = (tmp_path / "handoff.json").read_bytes()
    assert json.loads(stored)["evidence"]["target"] == "report.md:#Staging>Retry"
    report.write_text("# Intro\nOther project news.\n\n" + report.read_text(encoding="utf-8"), encoding="utf-8")
    assert json.loads(run("check")) == {"key": "sync-2", "status": "same"}
    with report.open("a", encoding="utf-8") as file:
        file.write("\nBuild 19 passed the duplicate check.\n")
    assert json.loads(run("check")) == {"key": "sync-2", "status": "changed"}
    assert (tmp_path / "handoff.json").read_bytes() == stored
