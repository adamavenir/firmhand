"""Observe live descendants of the workspace mlld process for the terminal's activity line."""
import os
import re
import subprocess
import sys
import threading
from collections import Counter

PS = "/bin/ps"
INTERVAL = 2.0
AGENTS = {"agy", "aider", "amp", "claude", "codex", "copilot", "cursor-agent", "firmhand", "gemini", "goose",
          "opencode", "pi"}
# These usually only start something else. An idle shell says nothing useful, so it is never shown by itself.
SHELLS = {"bash", "dash", "env", "fish", "ksh", "login", "mlld", "mlld-cli", "nohup", "setsid", "sh", "sudo",
          "time", "timeout",
          "xargs", "zsh"}
RUNTIMES = re.compile(r"(?:node|bun|bunx|deno|npm|npx|pnpm|yarn|uv|uvx|ruby|python[0-9.]*)", re.IGNORECASE)


def safe_name(comm):
    # macOS reports a rewritten process title here, which can include arguments. Keep only an unambiguous name.
    comm = comm.strip()
    words = comm.split()
    if not words or (comm.startswith("/") and len(words) > 1):
        return "other"
    name = words[0].rsplit("/", 1)[-1].lstrip("-").rstrip(":")
    return name if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,23}", name) else "other"


def parse(text):
    table = {}
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4 or not parts[0].isdecimal() or not parts[1].isdecimal():
            continue
        # Unreaped children can stay in ps long after exit, sometimes with their original name.
        if parts[2].startswith(("Z", "X")):
            continue
        table[int(parts[0])] = (int(parts[1]), safe_name(parts[3]))
    return table


def observe(table, root, parent):
    """Return sorted (is_agent, name) pairs, one per job rather than one per process."""
    # A recycled pid would belong to someone else.
    if table.get(root, (None,))[0] != parent:
        return []
    children = {}
    for pid, (ppid, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    order, seen, stack = [], {root}, [root]
    while stack:
        pid = stack.pop()
        order.append(pid)
        if pid != root and table[pid][1] in AGENTS and table[pid][1] != "firmhand":
            continue  # An agent's own tools and helpers are part of that agent.
        fresh = [child for child in children.get(pid, ()) if child not in seen]
        seen.update(fresh)
        stack.extend(fresh)
    jobs = {}
    for pid in reversed(order):
        name = table[pid][1]
        below = [job for child in children.get(pid, ()) for job in jobs.get(child, ())]
        if pid == root:
            return sorted(below)
        if name == "firmhand" and any(agent for agent, _ in below):
            # A converse wrapper is not an additional participant. No argv inspection needed.
            jobs[pid] = [job for job in below if job[0]]
        elif name in AGENTS:
            jobs[pid] = [(True, name)]
        elif any(agent for agent, _ in below) or name in SHELLS or (below and RUNTIMES.fullmatch(name)):
            jobs[pid] = below
        else:
            jobs[pid] = [(False, name)]
    return []


def label(jobs):
    parts = []
    for kind, singular, plural in ((True, "agent", "agents"), (False, "process", "processes")):
        names = Counter(name for agent, name in jobs if agent is kind)
        if names:
            total = sum(names.values())
            shown = sorted(names.items(), key=lambda row: (-row[1], row[0]))
            text = ", ".join(name + (f" ×{n}" if n > 1 else "") for name, n in shown[:3])
            if len(shown) > 3:
                text += f", +{sum(n for _, n in shown[3:])} more"
            parts.append(f"{total} {singular if total == 1 else plural}: {text}")
    return " · ".join(parts)


def snapshot():
    # Names only: arguments and environments can hold prompts and credentials.
    result = subprocess.run([PS, "-axo", "pid=,ppid=,stat=,comm="], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=1, check=True, env={"LC_ALL": "C"})
    return parse(result.stdout.decode("utf-8", "replace"))


class Monitor:
    def __init__(self, closed, changed):
        self.closed, self.changed = closed, changed
        self.pid = lambda: None
        self.text = ""

    def start(self):
        if sys.platform.startswith(("darwin", "linux")) and os.path.exists(PS):
            threading.Thread(target=self._run, name="activity", daemon=True).start()

    def poll(self):
        text = ""
        try:
            pid = self.pid()
            if pid:
                text = label(observe(snapshot(), pid, os.getpid()))
        except (OSError, subprocess.SubprocessError):
            pass  # An old observation must not stand in for a failed one.
        if text != self.text:
            self.text = text
            self.changed()

    def _run(self):
        while not self.closed.wait(INTERVAL):
            self.poll()


def workspace_pid(host):
    live = getattr(host, "_live", None)
    proc = live.proc if live else None
    return proc.pid if proc and proc.returncode is None else None
