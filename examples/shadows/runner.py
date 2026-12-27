"""Single-writer local checkpoint host for project.mld. No implicit provider calls."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile


MODEL = "opus"
ROLES = ("task", "decision", "memory")


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def save(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(encode(value) + b"\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def invoke(command, root, data=b"", timeout=60):
    with subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            stdout, _ = proc.communicate(data, timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(f"{Path(command[0]).name} failed ({proc.returncode}); no cursor advance")
        return stdout


def project(root, cli, role):
    # Use the reviewed local program, never executable text supplied by an event.
    script = root / "project.mld"
    if script.read_bytes() != Path(__file__).with_name("project.mld").read_bytes():
        raise ValueError("Install the matching project.mld in the dedicated local feed first")
    result = json.loads(invoke([cli, "project.mld", "--role", role], root))
    if result["role"] != role or not isinstance(result["rows"], list):
        raise ValueError("Unexpected projection")
    seen = set()
    for row in result["rows"]:
        at = row["at"]
        if (at["tape"] != "shadow-feed" or not at["event"] or not at["run"]
                or at["string"] != at["run"] + "/" + at["event"] or at["string"] in seen
                or not isinstance(row["text"], str)):
            raise ValueError("Invalid or duplicate checkpoint")
        seen.add(at["string"])
    return result


def opus(policy, packet):
    command = ["claude", "-p", "--model", MODEL, "--no-session-persistence", "--tools", "",
               "--disable-slash-commands", "--strict-mcp-config", "--system-prompt", policy,
               "--setting-sources", "", "--output-format", "json"]
    with tempfile.TemporaryDirectory() as cwd:
        answer = json.loads(invoke(command, cwd, encode(packet), timeout=150))
    if answer.get("is_error") or answer.get("subtype") != "success":
        raise RuntimeError("No successful model result")
    return answer["result"]


def step(home, role, load, worker=None, approve=None, retry=None, defer=None):
    if role not in ROLES:
        raise ValueError("Invalid role")
    folder = home / role
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "session.json"
        state = json.loads(path.read_bytes()) if path.exists() else {"history": []}
        past = state["history"]
        pending = state.get("pending")
        if retry and (not pending or retry != pending["id"]):
            raise ValueError("No matching unknown outcome")
        if pending and worker and not retry:
            raise RuntimeError("Outcome unknown; inspect preview and use --opus ID --retry ID only if safe")
        view = load()
        rows = view["rows"]
        last = past[-1] if past else None
        start = last["count"] if last else 0
        if last and (len(rows) < start or digest(rows[:start]) != last["prefix"]):
            raise ValueError("Processed history changed; inspect source rather than skipping evidence")
        if pending:
            policy, packet = pending["policy"], pending["packet"]
            if packet["events"] != rows[start:start + len(packet["events"])]:
                raise ValueError("Pending evidence changed; inspect before recovery")
        else:
            feedback = folder / "feedback.txt"
            note = feedback.read_text().strip() if feedback.exists() else ""
            if past and digest(note) == past[-1]["feedback"]:
                note = ""
            if start == len(rows) and not (last and note):
                return {"role": role, "status": "caught up"}
            policy = view["policy"]
            packet = {"events": rows[start:start + 16], "previous": last["draft"] if last else None,
                      "feedback": note}
            for i, event in enumerate(packet["events"]):
                if not event["text"].strip():
                    packet["events"] = packet["events"][:max(1, i)]
                    break
            while len(encode(packet)) > 48000 and len(packet["events"]) > 1:
                packet["events"].pop()
        batch = packet["events"]
        ticket = digest([role, MODEL, len(past), policy, packet])
        if pending and ticket != pending["id"]:
            raise ValueError("Pending packet changed")
        blocked = len(encode(packet)) > 48000 or any(not row["text"].strip() for row in batch)
        if not worker and not defer:
            status = "unknown" if pending else "blocked" if blocked else "preview"
            return {"role": role, "status": status, "id": ticket, "model": MODEL,
                    "policy": policy, "packet": packet}
        if defer and (worker or retry or not (pending or blocked)):
            raise ValueError("Only blocked or uncertain batches may be deferred")
        if (defer or approve) != ticket:
            raise ValueError("Preview is stale; review current input first")
        if defer:
            draft = packet["previous"]
            status = "deferred"
        else:
            if blocked:
                raise ValueError("Blank or oversized input: inspect preview before deferring")
            # No automatic retry: a timeout could still be a billable inference.
            state["pending"] = {"id": ticket, "model": MODEL, "policy": policy, "packet": packet}
            save(path, state)
            draft = worker(policy, packet)
            if not isinstance(draft, str) or not draft.strip():
                raise ValueError("Missing result")
            if len(draft.encode()) > 12000:
                save(folder / f"oversized-{ticket}.json", {"draft": draft})
                raise ValueError("Oversized result saved separately; inspect before deferring")
            status = "draft"
        stop = start + len(batch)
        feedback_id = digest(packet["feedback"]) if packet["feedback"] or not last else last["feedback"]
        past.append({"id": ticket, "count": stop, "cursor": rows[stop - 1]["at"], "feedback": feedback_id,
                     "status": status, "model": MODEL, "addresses": [r["at"] for r in batch],
                     "prefix": digest(rows[:stop]), "draft": draft})
        state.pop("pending", None)
        # Cursor and draft are one commit; no outbound publication step exists.
        save(path, state)
        return {"role": role, "status": status, "id": ticket, "count": stop, "remaining": len(rows) - stop,
                "outbox": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--mlld", default="mlld")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--opus", metavar="PREVIEW_ID", help="run one reviewed batch (paid)")
    mode.add_argument("--defer", metavar="ID", help="record a blocked or uncertain batch as unresolved")
    parser.add_argument("--retry", metavar="UNKNOWN_ID", help="explicitly repeat a possibly billed attempt")

    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    result = step(root / "outbox", args.role, lambda: project(root, args.mlld, args.role),
                  opus if args.opus else None, args.opus, args.retry, args.defer)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
