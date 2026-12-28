"""Foreground mlld probes. Only the caller's explicit arguments can select code or a target."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from firmhand import inputs
from . import todos


def probe(script, target):
    argv = [os.environ.get("FIRMHAND_MLLD_BIN") or "mlld", str(script)]
    if target:
        argv.extend(["--target", target])
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          start_new_session=True) as proc:
        try:
            out, _ = proc.communicate(timeout=30)
        except BaseException:
            inputs.stop_shell(proc)
            raise
        if proc.returncode:
            raise ValueError("Probe failed.")
    return out


def reading(out):
    if len(out) > 8192:
        raise ValueError("Excessive probe output.")
    data = json.loads(out)
    if not (isinstance(data, dict) and todos.valid_text(data.get("revision"))
            and todos.valid_text(data.get("summary")) and len(data["summary"]) <= 240):
        raise ValueError("Expected a revision and a short summary.")
    return data["revision"], data["summary"]


def command(argv):
    parser = argparse.ArgumentParser(prog="firmhand todo watch", description=__doc__)
    parser.add_argument("id")
    parser.add_argument("name")
    parser.add_argument("script", help="workspace .mld file to run, not a stored command")
    parser.add_argument("--target", default="", help="public identifier passed as --target")
    parser.add_argument("--every", type=int, default=60, help="seconds between checks (default 60)")
    parser.add_argument("--count", type=int, default=1, help="max checks (1–60); stop early on change or error")
    parser.add_argument("--sample", help="record JSON from an already running probe instead of launching mlld")
    args = parser.parse_args(argv)
    if args.sample is not None and args.count != 1:
        raise ValueError("Supply one reading at a time.")
    if not 1 <= args.count <= 60 or not 1 <= args.every <= 3600:
        raise ValueError("Use 1–60 checks, 1–3600 seconds apart.")
    if not todos.valid_key(args.name) or (args.target and not todos.valid_text(args.target)):
        raise ValueError("Use a short watch ID and a single-line target.")
    if args.target.startswith("-"):
        raise ValueError("A target cannot be a CLI flag.")
    cwd = Path.cwd()
    script = Path(args.script).resolve(strict=True)
    if not (script.is_relative_to(cwd) and script.is_file() and script.suffix == ".mld"):
        raise ValueError("Choose a workspace .mld file.")
    path = cwd / todos.FILE
    binding = {"script": str(script.relative_to(cwd)), "target": args.target}
    previous = todos.require(todos.load(path), args.id).get("watches", {}).get(args.name)
    if previous and any(previous[k] != v for k, v in binding.items()):
        raise ValueError("Use another watch name or unwatch the old source first.")

    def record(items):
        watches = todos.require(items, args.id).setdefault("watches", {})
        if watches.get(args.name) != previous:
            raise ValueError("Watch changed elsewhere. Discarded stale reading.")
        watches[args.name] = current
        return args.id

    for index in range(args.count):
        if index:
            time.sleep(args.every)
            if todos.require(todos.load(path), args.id).get("watches", {}).get(args.name) != previous:
                raise ValueError("Watch changed elsewhere. Stopped.")
        current = dict(previous or binding)
        try:
            revision, summary = reading(args.sample if args.sample is not None else probe(script, args.target))
        except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired):
            current["failed"] = True
            status = "check failed; no new reading"
        else:
            old = current.get("revision")
            changed = old is not None and old != revision
            status = "baseline" if old is None else ("changed" if changed else "unchanged")
            current.update(revision=revision, summary=summary, changed=changed or current.get("changed", False),
                           supplied=args.sample is not None, failed=False)
        current["checked"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        todos.update(path, record)
        previous = current
        info = "" if current["failed"] else " · " + current["summary"]
        print(f"{args.id}/{args.name} · {status}{info}", flush=True)
        if current["failed"]:
            return 1
        if status == "changed":
            break
    return 0
