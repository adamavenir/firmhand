"""Host capabilities for the mlld agent."""
import contextlib
import shutil
import tempfile
from contextvars import ContextVar
from pathlib import Path

# Resolve from the trusted host, never from the workspace. Wheels carry the project as package data.
_package = Path(__file__).resolve().parents[1]
AGENT_DIR = _package / "agent"
if not AGENT_DIR.is_dir() and _package.parent.name == "src":
    AGENT_DIR = _package.parent.parent / "agent"


_project = ContextVar("firmhand_agent", default=AGENT_DIR)


def project():
    return _project.get()


@contextlib.contextmanager
def copy_project(root):
    # Only copy the executable resources shipped in the wheel, not tapes or other project-local data.
    with tempfile.TemporaryDirectory(prefix="firmhand-agent-") as tmp:
        path = Path(tmp).resolve()
        resources = ("mlld-config.json", "catalog.json", "model-metadata.json", "prompt.md", "progress.md")
        modules = [*root.glob("*.mld"), *root.glob("app/*.mld"), *root.glob("providers/*.mld")]
        for source in [*modules, *(root / f for f in resources)]:
            target = path / source.relative_to(root)
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
        yield path


@contextlib.contextmanager
def pinned_project(root):
    # mlld can reload modules between RPCs. Match the lifetime of the already imported Python host,
    # including fresh interpreters after a login refresh, model change, or failed turn.
    with copy_project(root) as snapshot:
        token = _project.set(snapshot)
        try:
            yield
        finally:
            _project.reset(token)
