"""Explicit workspace notes. Never follow links, schedule work or inject a task into a conversation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys


FILE = Path(".firmhand-work/todos.json")
STATES = ("open", "active", "paused", "blocked", "done")
LINKS = {"link": "trackers", "unlink": "trackers", "cite": "evidence", "uncite": "evidence"}
HELP = """Workspace todos · local only
/todo                         overview and active work
/todo ID | all | STATUS       inspect an item and children, or list by status
/todo find TEXT               search titles, notes and references
/todo add [PARENT/]ID TITLE   create with a stable key, e.g. add hooks/browser Follow a run
/todo STATUS ID [NOTE]        open · active · paused · blocked · done
/todo note ID TEXT            replace the resume note
/todo rename ID TITLE         change title, not ID
/todo link ID TARGET          shared tracker, e.g. a Fray task or GitHub issue (unlink to remove)
/todo cite ID TARGET          supporting evidence (uncite to remove)
/todo changes                 changed or failed watches
/todo garden                  tracked items needing a proposal or progress check
/todo garden ID STAMP NOTE    record local review, e.g. no update needed; never posts
/todo ack ID NAME             acknowledge a change (unwatch to detach)
CLI: firmhand todo watch ID NAME FILE.mld [--target REF] [--count 5 --every 60]
/todo --json [ID]             machine-readable list; links are never opened"""
KEY = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
RESERVED = {*STATES, *LINKS, "all", "find", "garden", "watch", "changes", "ack", "unwatch",
            "add", "note", "rename", "help"}


def valid_key(key):
    return isinstance(key, str) and KEY.fullmatch(key) and key not in RESERVED


def valid_text(value):
    return isinstance(value, str) and 0 < len(value) <= 2048 and value.isprintable()


def validate(items):
    if not isinstance(items, dict):
        raise ValueError("Expected a todo list keyed by ID.")
    for key, row in items.items():
        if not (valid_key(key) and isinstance(row, dict) and valid_text(row.get("title"))
                and row.get("status") in STATES and ("note" not in row or valid_text(row["note"]))
                and ("parent" not in row or valid_key(row["parent"]))):
            raise ValueError("Invalid todo entry. Check the workspace file.")
        for field in ("trackers", "evidence"):
            values = row.get(field, [])
            if not isinstance(values, list) or not all(map(valid_text, values)):
                raise ValueError("Invalid todo links.")
        if "garden" in row:
            g = row["garden"]
            if not isinstance(g, dict) or not valid_text(g.get("stamp")) or not valid_text(g.get("note")):
                raise ValueError("Invalid local review.")
        watches = row.get("watches", {})
        if not isinstance(watches, dict):
            raise ValueError("Invalid todo watches.")
        for name, w in watches.items():
            if not (valid_key(name) and isinstance(w, dict) and valid_text(w.get("script"))
                    and (w.get("target") == "" or valid_text(w.get("target"))) and valid_text(w.get("checked"))
                    and ("summary" not in w or (valid_text(w["summary"]) and valid_text(w.get("revision"))))):
                raise ValueError("Invalid todo watch.")
    visited = set()
    for key in items:
        seen = set()
        while key not in visited and (parent := items[key].get("parent")):
            seen.add(key)
            if parent in seen or parent not in items:
                raise ValueError("Missing or circular todo parent.")
            if items[parent]["status"] == "done" and items[key]["status"] != "done":
                raise ValueError(f"Finish children first, or reopen {parent} before adding work.")
            key = parent
        visited.update(seen)


def load(path):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Workspace todo paths cannot be symbolic links.")
    if not path.exists():
        return {}
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("Expected a workspace todo file of at most 2 MB.")
    items = json.loads(path.read_text(encoding="utf-8"))
    validate(items)
    return items


def require(items, key):
    if key not in items:
        raise ValueError("Unknown todo ID. Use /todo all.")
    return items[key]


def change(items, action, arg):
    key, _, text = arg.partition(" ")
    text = text.strip()
    if not valid_text(key) or (not text and action not in STATES) or (text and not valid_text(text)):
        raise ValueError("Use /todo help for syntax. Text must be a single line of at most 2048 characters.")
    if action == "add":
        if key.startswith("/"):
            raise ValueError("Expected a parent ID before the slash.")
        parent, _, key = key.rpartition("/")
        if not valid_key(key) or key in items:
            raise ValueError("Choose an unused ID: 1–48 lowercase letters, digits, - or _; no command names.")
        if parent:
            require(items, parent)
        items[key] = {"title": text, "status": "open"}
        if parent:
            items[key]["parent"] = parent
    else:
        row = require(items, key)
        if action == "garden":
            stamp, _, note = text.partition(" ")
            if not note.strip():
                raise ValueError("Use /todo garden ID STAMP NOTE.")
            if not row.get("trackers") or stamp != garden_stamp(row):
                raise ValueError("Task changed or not tracked. Check /todo garden again.")
            row["garden"] = {"stamp": stamp, "note": note.strip()}
        elif action in ("ack", "unwatch"):
            watches = row.get("watches", {})
            if text not in watches:
                raise ValueError("No such watch on this item.")
            if action == "ack":
                watches[text]["changed"] = False
            else:
                del watches[text]
        elif action in LINKS:
            targets = row.setdefault(LINKS[action], [])
            if action.startswith("un"):
                if text not in targets:
                    raise ValueError("That reference is not attached to this item.")
                targets.remove(text)
            elif text not in targets:
                targets.append(text)
        elif action in STATES:
            row["status"] = action
            if text:
                row["note"] = text
        else:
            row["title" if action == "rename" else "note"] = text
    return key


def update(path, apply):
    # Exclusive creation serializes editors across terminals. Readers see only whole snapshots.
    if path.parent.is_symlink():
        raise ValueError("Workspace todo directory cannot be a symbolic link.")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    draft = path.with_suffix(".new")
    try:
        writer = draft.open("x", encoding="utf-8")
    except FileExistsError:
        raise ValueError("Todo write in progress. Retry, or inspect an interrupted todos.new.") from None
    try:
        with writer:
            items = load(path)
            key = apply(items)
            validate(items)
            json.dump(items, writer, indent=2, ensure_ascii=False)
            writer.write("\n")
            writer.flush()
            os.fsync(writer.fileno())
        if draft.stat().st_size > 2_000_000:
            raise ValueError("Workspace todo file would exceed 2 MB.")
        os.replace(draft, path)
    except BaseException:
        draft.unlink(missing_ok=True)
        raise
    return items, key


def attention(row):
    return any(w.get("changed") or w.get("failed") for w in row.get("watches", {}).values())


def describe(items, key, *, detail=False):
    row = items[key]
    parent = row.get("parent")
    name = f"{parent}/{key}" if parent else key
    line = f"{row['status']:7}  {name} · {row['title']}"
    if attention(row):
        line += " · check watch"
    elif row.get("watches") and not detail:
        line += " · watches: " + ", ".join(row["watches"])
    if detail:
        if row.get("garden"):
            line += "\n  Last local review: " + row["garden"]["note"]
        if needs_gardening(row):
            line += f"\n  Review trackers: /todo garden {key} {garden_stamp(row)} NOTE"
        for name, w in row.get("watches", {}).items():
            status = "failed" if w.get("failed") else "changed" if w.get("changed") else "checked"
            reading = w.get("summary", "no reading")
            if w.get("supplied"):
                reading = "reported: " + reading
            if w.get("failed") and "summary" in w:
                reading = "last good: " + reading
            line += f"\n  {name} · {status} {w['checked']} · {reading}\n    {w['script']} {w['target']}"
        if row.get("note"):
            line += "\n  " + row["note"]
        for field, label in (("trackers", "Tracks"), ("evidence", "Evidence")):
            for target in row.get(field, []):
                line += f"\n  {label}: {target}"
    return line


def garden_stamp(row):
    # A local comparison only, not evidence of a remote update. Poll times and acknowledgements aren't changes.
    fields = {k: row.get(k) for k in ("title", "status", "note", "trackers", "evidence")}
    fields["readings"] = {k: [w.get(n) for n in ("script", "target", "revision")]
                          for k, w in row.get("watches", {}).items() if w.get("revision")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:12]


def needs_gardening(row):
    return row.get("trackers") and row.get("garden", {}).get("stamp") != garden_stamp(row)


def render(items, query):
    if not items and not query:
        return "No workspace todos. /todo add ID TITLE · /todo help"
    if query == "garden":
        return "\n".join(describe(items, k, detail=True) for k, row in items.items()
                         if needs_gardening(row)) or "No tracked items need a local review."
    if query == "changes":
        return "\n".join(describe(items, k, detail=True) for k in items if attention(items[k])) or "No watch alerts."
    if query in STATES or query == "all":
        lines = [describe(items, k) for k, r in items.items() if query == "all" or r["status"] == query]
        return "\n".join(lines) or "No matching workspace todos."
    if query:
        require(items, query)
        lines = [describe(items, query, detail=True)]
        node = items[query]
        parents = []
        while parent := node.get("parent"):
            parents.append(parent)
            node = items[parent]
        if parents:
            lines.insert(0, "Back to: " + " → ".join(reversed(parents)))
        lines.extend(describe(items, k) for k, r in items.items() if r.get("parent") == query)
        return "\n".join(lines)
    counts = [f"{sum(r['status'] == state for r in items.values())} {state}" for state in STATES]
    lines = ["Workspace todos · " + " · ".join(counts)]
    alerts = [key for key, row in items.items() if attention(row)]
    if alerts:
        lines.append("/todo changes · " + ", ".join(alerts))
    pending = sum(1 for row in items.values() if needs_gardening(row))
    if pending:
        lines.append(f"/todo garden · {pending} tracked items to review")
    remaining = {}
    for row in items.values():
        if parent := row.get("parent"):
            remaining[parent] = remaining.get(parent, 0) + int(row["status"] != "done")
    for key, row in items.items():
        if not row.get("parent") and row["status"] != "done":
            count = f" ({remaining[key]} remaining)" if key in remaining else ""
            lines.append(describe(items, key) + count)
    for key, row in items.items():
        if row["status"] == "active" and row.get("parent"):
            lines.append(describe(items, key) + ("\n  " + row["note"] if row.get("note") else ""))
    return "\n".join(lines + ["/todo ID · /todo blocked · /todo all · /todo help"])


def execute(cwd, text):
    path = Path(cwd) / FILE
    if text.strip() and not text.strip().isprintable():
        raise ValueError("Use a single line for a todo command.")
    action, _, arg = text.strip().partition(" ")
    arg = arg.strip()
    if action in ("help", "--help", "-h"):
        return HELP
    if action == "watch":
        return "Start a trusted script explicitly: firmhand todo watch ID NAME FILE.mld --target REF"
    if (action in LINKS or action in ("add", "rename", "note", "ack", "unwatch")
            or (arg and (action == "garden" or action in STATES))):
        items, key = update(path, lambda rows: change(rows, action, arg))
        return describe(items, key, detail=True)
    items = load(path)
    if action == "find" and arg:
        matches = [describe(items, k) for k in items if arg.casefold() in describe(items, k, detail=True).casefold()]
        return "\n".join(matches) or "No matching workspace todos."
    if action == "--json":
        return json.dumps({arg: require(items, arg)} if arg else items, ensure_ascii=False)
    if "/" in action:
        parent, _, action = action.rpartition("/")
        if require(items, action).get("parent") != parent:
            raise ValueError("That item belongs to a different parent.")
    if arg:
        raise ValueError("Use /todo help for local commands.")
    return render(items, action)


def command(argv):
    try:
        if argv and argv[0] == "watch":
            from . import todowatch
            return todowatch.command(argv[1:])
        print(execute(Path.cwd(), " ".join(argv)))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RecursionError) as exc:
        print(f"Cannot read or update workspace todos: {exc}", file=sys.stderr)
        return 1
    return 0
