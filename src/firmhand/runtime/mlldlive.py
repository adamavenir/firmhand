"""A long-running `mlld serve live --stdio` process that runs the model's scripts one request at a time."""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from typing import Any, Callable

STREAMED = ("both", "stdout", "stderr")
CANCEL_GRACE_S = 5.0


class LiveMlld:
    def __init__(self, argv: list[str], cwd: str, env: dict[str, str], stderr_path: str) -> None:
        self.argv, self.cwd, self.env, self.stderr_path = argv, cwd, env, stderr_path
        self.proc: subprocess.Popen | None = None
        self._frames: queue.Queue = queue.Queue()
        self._next_id = 0
        self._done = threading.Event()

    def ensure(self) -> subprocess.Popen:
        if self.proc is not None and self.proc.poll() is None:
            return self.proc
        self._frames = queue.Queue()
        self._done = threading.Event()
        with open(self.stderr_path, "ab") as err:
            self.proc = subprocess.Popen(self.argv, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=err, start_new_session=True, env=self.env)
        threading.Thread(target=_read_frames, args=(self.proc, self._frames, self._done), daemon=True).start()
        return self.proc

    def kill(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=15)
        except Exception:  # noqa: BLE001
            self.proc = proc
            self.kill()

    def run(self, script: str, file_path: str, timeout_s: float, write: Callable[[str], None],
            on_wait: Callable[[threading.Event, float], None] | None = None) -> dict[str, Any]:
        """Run *script* as if it were the file *file_path*, passing its output to *write* as it streams.

        Returns {"status": "ok" | "error" | "timeout" | "gone", "security": ..., "error": ...}."""
        # The agent registered this process for cancellation under its lock. Never restart it mid-call.
        proc = self.proc if self.proc is not None else self.ensure()
        self._done.clear()
        self._next_id += 1
        rid = self._next_id
        self._send(proc, {"method": "process", "id": rid, "params": {"script": script, "filePath": file_path}})
        deadline = time.monotonic() + timeout_s
        cancelled_at: float | None = None
        while True:
            now = time.monotonic()
            if cancelled_at is None and now >= deadline:
                cancelled_at = now
                self._send(proc, {"method": "cancel", "id": rid})
            elif cancelled_at is not None and now - cancelled_at >= CANCEL_GRACE_S:
                self.kill()
                return {"status": "timeout"}
            elif on_wait and cancelled_at is None and not self._done.is_set():
                on_wait(self._done, deadline)
            try:
                frame = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                self.proc = None
                return {"status": "timeout" if cancelled_at is not None else "gone"}
            event = frame.get("event")
            if isinstance(event, dict):
                if event.get("requestId") == rid:
                    _write_event(event, write)
                continue
            if frame.get("id") != rid:
                continue
            if "error" in frame:
                return {"status": "timeout" if cancelled_at is not None else "error", "error": frame["error"]}
            result = frame.get("result") or {}
            return {"status": "ok", "security": result.get("output_security")}

    @staticmethod
    def _send(proc: subprocess.Popen, frame: dict[str, Any]) -> None:
        try:
            proc.stdin.write((json.dumps(frame) + "\n").encode("utf-8"))
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass                               # the reader sees EOF and reports the server gone


def _read_frames(proc: subprocess.Popen, frames: queue.Queue, done: threading.Event) -> None:
    for line in proc.stdout:
        try:
            frame = json.loads(line)
            # The server outlives each request. A stalled cache refresh needs the reply, not process exit.
            if isinstance(frame, dict) and "id" in frame and "event" not in frame:
                done.set()
            frames.put(frame)
        except ValueError:
            frames.put({"event": {"type": "raw", "text": line.decode("utf-8", errors="replace")}})
    done.set()
    frames.put(None)


def _write_event(event: dict[str, Any], write: Callable[[str], None]) -> None:
    kind = event.get("type")
    if kind == "effect":
        effect = event.get("effect") or {}
        if effect.get("type") in STREAMED:
            write(str(effect.get("content") or ""))
    elif kind == "guard_denial":
        denial = event.get("guard_denial") or {}
        write(f"mlld: denied ({denial.get('code')}): {denial.get('reason')}\n")
