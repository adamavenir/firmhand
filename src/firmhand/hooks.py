"""Human-side lifecycle hooks, configured only in ~/.firmhand/config.json (never from a repository).

Hooks let the person wire notifications, audit logs or policy checks without changing the model's tools or prompt:

    {"hooks": {
        "pre_bash":  [{"command": "~/.firmhand/hooks/check.sh", "timeout_s": 10}],
        "post_bash": ["~/.firmhand/hooks/log.sh"],
        "post_turn": ["~/.firmhand/hooks/notify.sh"]
    }}

Each hook receives a JSON event object on stdin. A non-zero exit from `pre_bash` blocks the command and returns its
stderr (or stdout) to the model as the refusal reason. The separate opt-in mlld_ask handler answers one review;
other hooks are observational and never fail a turn.
Firmhand waits for the hook command itself; processes it starts in the background keep running after it exits.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from firmhand import session

EVENTS = ("on_session_start", "pre_bash", "post_bash", "post_turn")
DEFAULT_TIMEOUT_S = 15.0
MAX_TIMEOUT_S = 120.0


def configured(event: str) -> list[dict[str, Any]]:
    """Hook specs for *event* from user config.json: [{"command": str, "timeout_s": float}, ...]."""
    raw = session.load_settings().get("hooks")
    if not isinstance(raw, dict):
        return []
    entries = raw.get(event)
    if isinstance(entries, (str, dict)):
        entries = [entries]
    if not isinstance(entries, list):
        return []
    out: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, str) and item.strip():
            out.append({"command": item.strip(), "timeout_s": DEFAULT_TIMEOUT_S})
        elif isinstance(item, dict) and isinstance(item.get("command"), str) and item["command"].strip():
            raw_t = item.get("timeout_s", DEFAULT_TIMEOUT_S)
            try:
                t = max(1.0, min(float(raw_t), MAX_TIMEOUT_S))
            except (TypeError, ValueError):
                t = DEFAULT_TIMEOUT_S
            out.append({"command": item["command"].strip(), "timeout_s": t})
    return out


def _hook_reason(stderr: Any, stdout: Any) -> str:
    """The refusal reason from a non-zero hook: stderr if it has anything, else stdout (at most 64 KiB each)."""
    for stream in (stderr, stdout):
        try:
            stream.seek(0)
            text = stream.read(64 * 1024).decode("utf-8", "replace").strip()
        except OSError:
            text = ""
        if text:
            return text[:1000]
    return ""


def run_event(event: str, payload: dict[str, Any], cwd: Path | None = None, *, blocking: bool = False) -> str | None:
    """Run all configured hooks for *event*. When *blocking* is True, the first non-zero exit returns its reason."""
    specs = configured(event)
    if not specs:
        return None
    body = (json.dumps({"event": event, **payload}, ensure_ascii=False) + "\n").encode("utf-8")
    for spec in specs:
        # Files, not pipes: run() waits for EOF on captured pipes, which a background process the hook started
        # keeps open long after the hook itself exited, so the hook would be waited on until its timeout.
        try:
            with tempfile.TemporaryFile() as stdin, \
                    tempfile.TemporaryFile() as stdout, \
                    tempfile.TemporaryFile() as stderr:
                stdin.write(body)
                stdin.seek(0)
                done = subprocess.run(
                    spec["command"], shell=True, stdin=stdin, stdout=stdout, stderr=stderr,
                    timeout=spec["timeout_s"], cwd=str(cwd) if cwd and cwd.is_dir() else None,
                )
                reason = _hook_reason(stderr, stdout) if blocking and done.returncode != 0 else ""
        except subprocess.TimeoutExpired:
            if blocking:
                return f"hook timed out after {spec['timeout_s']:g}s"
            continue
        except OSError as exc:
            if blocking:
                return f"hook could not run ({exc})"
            continue
        if blocking and done.returncode != 0:
            return reason or f"hook exited with status {done.returncode}"
    return None


def _review_handler(sid: str, cwd: Path) -> Callable[..., bool] | None:
    # One explicit, user-owned executable, not a chain of shell hooks whose exit 0 means allow.
    hooks = session.load_settings().get("hooks")
    spec = hooks.get("mlld_ask") if isinstance(hooks, dict) else None
    if not isinstance(spec, dict) or not isinstance(spec.get("command"), str):
        return None
    command = Path(spec["command"])
    timeout = spec.get("timeout_s", 120)
    if not command.is_absolute() or type(timeout) is not int or not 1 <= timeout <= 86400:
        return None

    def review(ask: dict[str, Any], stopped: Callable[[], bool], deadline: float) -> bool:
        deadline = min(deadline, time.monotonic() + timeout)
        nonce = uuid.uuid4().hex
        event = {"event": "mlld_ask", "session": sid, "cwd": str(cwd), "review": nonce, "ask": ask}
        try:
            with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout:
                stdin.write((json.dumps(event) + "\n").encode())
                stdin.seek(0)
                # No project-relative executable or shell expansion, and no diagnostic stream to the model.
                proc = subprocess.Popen([str(command)], cwd=command.parent, start_new_session=True,
                                        stdin=stdin, stdout=stdout, stderr=subprocess.DEVNULL)
                try:
                    while not stopped() and time.monotonic() < deadline:
                        try:
                            status = proc.wait(timeout=0.05)
                        except subprocess.TimeoutExpired:
                            continue
                        if status or stopped() or time.monotonic() >= deadline:
                            return False
                        stdout.seek(0)
                        data = stdout.read(4097)
                        if len(data) > 4096:
                            return False
                        # Preserve duplicate keys: contradictory decisions must not be resolved by JSON key order.
                        pairs = json.loads(data, object_pairs_hook=list)
                        return pairs in ([("review", nonce), ("chosen", "1")], [("chosen", "1"), ("review", nonce)])
                finally:
                    if proc.poll() is None:
                        try:
                            if os.name == "posix":
                                os.killpg(proc.pid, signal.SIGKILL)
                            else:
                                proc.kill()
                        except ProcessLookupError:
                            pass
                        proc.wait()
        except (OSError, ValueError, RecursionError):
            pass
        return False

    return review


def attach(agent: Any, session_dir: Path, cwd: Path) -> None:
    """Wire user hooks onto *agent* without making runtime/ depend on hooks.py."""
    sid = session_dir.name

    def pre_bash(command: str) -> str | None:
        return run_event("pre_bash", {"session": sid, "cwd": str(cwd), "command": command}, cwd=cwd, blocking=True)

    def post_bash(command: str, exit_code: int, duration_s: float) -> None:
        run_event("post_bash", {"session": sid, "cwd": str(cwd), "command": command, "exit_code": exit_code,
                                "duration_s": round(duration_s, 3)}, cwd=cwd, blocking=False)

    agent.mlld_ask_hook = _review_handler(sid, cwd)
    agent.pre_bash_hook = pre_bash
    agent.post_bash_hook = post_bash
    run_event("on_session_start", {"session": sid, "cwd": str(cwd)}, cwd=cwd, blocking=False)
