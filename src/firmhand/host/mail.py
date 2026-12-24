"""A local, same-account exchange log. It is not the user transcript or an identity provider."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import unicodedata

from firmhand import session
from firmhand.runtime import auth


class MailError(ValueError):
    pass


def address(sid):
    from .driver import SESSION_ID
    if not SESSION_ID.fullmatch(sid):
        raise MailError("Expected an exact local session ID.")
    path = session.sessions_dir() / sid
    if path.is_symlink() or not path.is_dir() or not (path / "session.json").is_file():
        raise MailError("Unknown local session.")
    return sid


def _last_message(journal):
    """Both hosts journal visible messages. Never load a whole transcript or display tool output here."""
    with journal.open("rb") as stream:
        start = max(0, stream.seek(0, os.SEEK_END) - 256 * 1024)
        stream.seek(start)
        lines = stream.read(256 * 1024).splitlines()
    for line in reversed(lines[1:] if start else lines):
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue  # the last record may still be in flight
        if not isinstance(row, dict) or row.get("kind") not in ("user", "assistant"):
            continue
        text = row.get("text")
        if isinstance(text, str) and text.strip():
            return text.rsplit("</context>", 1)[-1].strip()[:512]
        if row.get("images"):
            return "[Image]"
    return ""


def recent_peers(sid, limit=20):
    """Local addresses across workspaces, ordered by last activity, not session creation."""
    from .driver import SESSION_ID
    candidates = []
    for directory in session.sessions_dir().iterdir():
        if directory.name == sid or not SESSION_ID.fullmatch(directory.name) or directory.is_symlink():
            continue
        info = directory / "session.json"
        journal = directory / "log" / "journal.jsonl"
        if info.is_symlink() or not info.is_file() or journal.parent.is_symlink() or journal.is_symlink():
            continue
        with contextlib.suppress(OSError):
            timestamp = (journal if journal.is_file() else info).stat().st_mtime
            candidates.append((timestamp, directory))
    rows = []
    for timestamp, directory in sorted(candidates, reverse=True):
        try:
            data = json.loads((directory / "session.json").read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("id", directory.name) != directory.name:
                continue
            cwd, title = data.get("cwd"), data.get("title")
            journal = directory / "log" / "journal.jsonl"
            text = _last_message(journal) if journal.is_file() else ""
        except (OSError, ValueError, RecursionError):
            continue
        rows.append((directory.name, timestamp, cwd if isinstance(cwd, str) else "",
                     title if isinstance(title, str) else "", text))
        if len(rows) >= limit:
            break
    return rows


def current():
    path = os.environ.get("FIRMHAND_SESSION")
    if not path:
        return "local"
    if Path(path).parent.resolve() != session.sessions_dir().resolve():
        raise MailError("The active session belongs to a different Firmhand home.")
    return address(Path(path).name)


def number(value):
    if not re.fullmatch(r"[1-9][0-9]{0,17}", str(value)):
        raise MailError("Expected a message number.")
    return int(value)


@contextlib.contextmanager
def mailbox():
    file = auth.home() / "local-mail.sqlite3"
    if file.is_symlink():
        raise MailError("Invalid mailbox path.")
    with contextlib.closing(sqlite3.connect(file, timeout=0.5, isolation_level=None)) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS mail (
            id INTEGER PRIMARY KEY AUTOINCREMENT, sender TEXT NOT NULL, recipient TEXT NOT NULL,
            text TEXT NOT NULL, reply_to INTEGER, sent TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        db.execute("CREATE INDEX IF NOT EXISTS incoming ON mail(recipient, id)")
        db.execute("CREATE INDEX IF NOT EXISTS outgoing ON mail(sender, id)")
        yield db


def read(db, sid, key):
    row = db.execute("SELECT * FROM mail WHERE id=? AND recipient=?", (number(key), sid)).fetchone()
    if not row:
        raise MailError("No such incoming message here.")
    return dict(row)


def check_text(text):
    if "#k=" in text and "&t=" in text:
        raise MailError("Keep private WWWave links out of chat.")
    if not text.strip() or len(text.encode()) > 8192:
        raise MailError("Send 1–8192 bytes of text.")
    if any(c != "\n" and unicodedata.category(c) in ("Cc", "Cf") for c in text):
        raise MailError("Message contains control characters.")


def post(db, sid, destination, text, *, reply=False):
    check_text(text)
    parent = read(db, sid, destination) if reply else None
    peer = parent["sender"] if parent else address(destination)
    if parent and peer != "local" and not peer.startswith("wave:"):
        address(peer)
    if peer == sid:
        raise MailError("Choose another session.")
    row = db.execute("INSERT INTO mail(sender,recipient,text,reply_to) VALUES(?,?,?,?)",
                     (sid, peer, text, parent["id"] if parent else None))
    return row.lastrowid


def page(db, sid, after=None, limit=10):
    if after is None:
        rows = db.execute("SELECT * FROM mail WHERE sender=? OR recipient=? ORDER BY id DESC LIMIT ?",
                          (sid, sid, limit)).fetchall()[::-1]
    else:
        rows = db.execute("SELECT * FROM mail WHERE (sender=? OR recipient=?) AND id>? ORDER BY id LIMIT ?",
                          (sid, sid, after, limit))
    return [dict(row) for row in rows]


def watch(sid, closed, deliver):
    # Read-only after setup. No thread writes to the model queue, editor or a session's tape.
    try:
        with mailbox() as db:
            after = None
            version = None
            while not closed.is_set():
                current_version = db.execute("PRAGMA data_version").fetchone()[0]
                if version != current_version:
                    rows = page(db, sid, after)
                    if rows:
                        after = rows[-1]["id"]
                        deliver(rows)
                    else:
                        after = after or 0
                    if len(rows) < 10:
                        version = current_version
                closed.wait(0.4)
    except (OSError, MailError, sqlite3.Error):
        deliver(None)


def reply(db, sid, key, text):
    key = post(db, sid, key, text, reply=True)
    recipient = db.execute("SELECT recipient FROM mail WHERE id=?", (key,)).fetchone()[0]
    status = "draft: owner review required" if recipient.startswith("wave:") else "queued"
    return {"id": key, "sender": sid, "status": status}


def commit_reply(directory, writes, result, write):
    # The slot is model-authored data, not a trusted sender, destination or network authorization.
    candidates = [w for w in writes if w.get("path") == "firmhandReply"]
    if not candidates:
        return
    from firmhand.runtime import mlldlive
    try:
        if (result.get("status") != "ok" or result.get("denials") or result.get("command_failures")
                or mlldlive._secret(result.get("security") or {}) or len(candidates) != 1):
            raise MailError("Need one reply in a successful, non-confidential script.")
        item = candidates[0]
        security = item.get("security")
        if (item.get("operation") != "set" or not isinstance(security, dict)
                or not all(isinstance(security.get(k), list) for k in ("labels", "taint"))
                or mlldlive._secret(security)):
            raise MailError("Missing classification or confidential reply.")
        packet = item.get("value")
        if (not isinstance(packet, dict) or set(packet) != {"id", "body"}
                or not isinstance(packet["body"], str) or type(packet["id"]) not in (str, int)):
            raise MailError("Invalid reply.")
        if directory.parent.resolve() != session.sessions_dir().resolve():
            raise MailError("Not a local chat.")
        sid = address(directory.name)
        with mailbox() as db:
            receipt = reply(db, sid, packet["id"], packet["body"])
    except (MailError, OSError, sqlite3.Error, UnicodeError):
        result["status"] = "error"
        result["error"] = {"code": "MAIL_REFUSED", "message": "Reply refused; check inbox before retrying."}
        return
    write("\nLocal mail: " + json.dumps(receipt) + "\n")


def command(argv):
    parser = argparse.ArgumentParser(prog="firmhand " + argv[0])
    if argv[0] == "inbox":
        parser.add_argument("id", nargs="?", help="show only this incoming message")
        parser.add_argument("--after", type=int, help="start after this message number")
        parser.add_argument("--wait", type=int, choices=range(0, 121), metavar="SECONDS", default=0)
    else:
        parser.add_argument("target", help="local session ID for send; incoming message number for reply")
        parser.add_argument("text", help="message or - for stdin")
    args = parser.parse_args(argv[1:])
    try:
        sid = current()
        with mailbox() as db:
            if argv[0] != "inbox":
                text = sys.stdin.read(8193) if args.text == "-" else args.text
                if argv[0] == "reply":
                    result = reply(db, sid, args.target, text)
                else:
                    result = {"id": post(db, sid, args.target, text), "sender": sid, "status": "queued"}
            elif args.id:
                result = read(db, sid, args.id)
            else:
                deadline = time.monotonic() + args.wait
                while True:
                    result = page(db, sid, args.after)
                    if result or time.monotonic() >= deadline:
                        break
                    time.sleep(0.2)
        print(json.dumps(result))
        return 0
    except (OSError, sqlite3.Error, MailError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
