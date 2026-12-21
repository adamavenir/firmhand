"""Host capabilities for the mlld agent."""
from pathlib import Path

# Resolve from the trusted host, never from the workspace. Wheels carry the project as package data.
_package = Path(__file__).resolve().parents[1]
AGENT_DIR = _package / "agent"
if not AGENT_DIR.is_dir() and _package.parent.name == "src":
    AGENT_DIR = _package.parent.parent / "agent"
