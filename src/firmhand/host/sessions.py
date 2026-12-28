"""Storage, context and session facts shared by every Python presentation host."""
import contextlib
import json
import re

from firmhand import session
from firmhand.runtime import agent, auth, providers

from . import project
from .connection import Stop
from .history import History, HistoryError

SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")


def has_history(directory):
    # The legacy clients use the same session IDs but have no mlld conversation tape.
    return (directory / ".llm" / "tapes" / "history").is_dir()


def conversation(binary, directory):
    # Native forks copy the prefix byte-for-byte, including its original host session key.
    info = agent.read_json(directory / "session.json", {})
    key = info.get("history_session", directory.name)
    if not isinstance(key, str) or not SESSION_ID.fullmatch(key):
        raise Stop("Invalid history session key")
    return contextlib.closing(History(binary, directory, session=key))


def resume(history, meta, *, error=HistoryError, provider=None, raw=None, **options):
    # Send file facts, not editable rows or credentials, to the verified replay process.
    keys = ("draft_turn", "draft_prefix", "transcript_edit_pending", "transcript_view", "transcript_sha")
    working = {key: meta.get(key) for key in keys}
    working.update(provider=provider, current=agent.sha(raw) if raw is not None else None)
    saved = history.replay(recover=True, working=working, **options)
    if saved["turn"] != meta.get("turn"):
        raise error("Session metadata and the last completed turn disagree. Inspect the session with --history.")
    history.withheld.update(saved["withheld"])
    return saved


def pending_prefix(saved, meta, read):
    length = saved["window"]["draft"]
    if length is None:
        return None
    try:
        raw = read()
    except OSError:
        raise HistoryError("Cannot load pending transcript.") from None
    if raw is not None and agent.sha(raw) != meta.get("transcript_sha"):
        return None  # A newer edit goes through the normal loader.
    try:
        data = json.loads(raw) if raw else None
    except ValueError:
        raise HistoryError("Cannot load pending transcript.") from None
    rows = data.get("items") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise HistoryError("Invalid pending transcript.")
    if type(length) is not int or not 0 <= length <= len(rows):
        raise HistoryError("Invalid pending transcript boundary.")
    return rows[:length]


def discover_context(planner, cwd, *, project, mcp_names=None):
    cwd = cwd.resolve()
    repo = session.git_root(cwd)
    home = auth.home().resolve()
    plan = planner.pure("discovery.mld", "sources", cwd=str(cwd), home=str(home), repo=str(repo or ""),
                        trusted=project, system=session.system_facts(), mcp=session.mcp_facts(mcp_names))
    excerpts = list(session.context_excerpts(plan["sources"], repo or cwd, home))
    return planner.pure("discovery.mld", "firstContext", facts=plan["facts"], excerpts=excerpts)


def native_context(binary, cwd, **options):
    with contextlib.closing(History(binary, project())) as planner:
        return discover_context(planner, cwd, **options)


def status_facts(host, copilot=None):
    if copilot is None:
        copilot = host.cfg.get("provider") == providers.COPILOT
    m = host.meta
    window, estimate = host.cfg.get("context_window"), host.context_est
    return dict(turn=m["turn"], used=m["last_context_tokens"], input=m["input_tokens"],
                cached=m["cached_tokens"], output=m["output_tokens"], cost=m["cost_usd"],
                known=m.get("cost_known", True), window=int(window) if window else None,
                copilot=copilot, estimate=estimate, minutes=(agent.now() - m["t0"]) / 60)
