"""Local session addresses and mailbox storage shared by the two terminal hosts."""
from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import unicodedata

from firmhand import session
from firmhand.runtime import auth

SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")


class MailError(ValueError):
    pass


def address(sid):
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


def number(value):
    if not re.fullmatch(r"[1-9][0-9]{0,17}", str(value)):
        raise MailError("Expected a message number.")
    return int(value)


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
