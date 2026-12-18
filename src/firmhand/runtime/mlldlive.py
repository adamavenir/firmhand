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
        output = _Output(write)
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
                return output.finish("timeout")
            elif on_wait and cancelled_at is None and not self._done.is_set():
                on_wait(self._done, deadline)
            try:
                frame = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                self.proc = None
                return output.finish("timeout" if cancelled_at is not None else "gone")
            event = frame.get("event")
            if isinstance(event, dict):
                if event.get("requestId") == rid:
                    output.event(event)
                continue
            if frame.get("id") != rid:
                continue
            if "error" in frame:
                return output.finish("timeout" if cancelled_at is not None else "error", error=frame["error"])
            return output.finish("ok", result=frame.get("result"))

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


def _secret(security: dict[str, Any]) -> bool:
    return bool(security.get("secret")) or any(
        label == ".secret" or label.startswith(".secret:")
        for key in ("labels", "taint") for label in security.get(key) or []
    )


class _Output:
    def __init__(self, write: Callable[[str], None]) -> None:
        self.write = write
        self.security: dict[str, Any] = {}
        self.denials: list[dict[str, Any]] = []

    def _merge(self, security: dict[str, Any]) -> None:
        labels = self.security.setdefault("labels", [])
        for label in security.get("labels") or []:
            if label not in labels:
                labels.append(label)
        for flag in ("secret", "influenced", "untrusted"):
            if security.get(flag) or security.get("trust") == flag or f".{flag}" in (security.get("taint") or []):
                self.security[flag] = True
        if _secret(security):
            self.security["secret"] = True

    def _denial(self, denial: dict[str, Any]) -> None:
        # Never copy the arguments into the journal, even if the guard returned them.
        fields = {k: denial[k] for k in ("code", "operation", "guard", "rule", "labels") if k in denial}
        if fields not in self.denials:
            self.denials.append(fields)
            reason = "[REDACTED]" if _secret(denial) else denial.get("reason")
            self.write(f"mlld: denied ({denial.get('code')}): {reason}\n")

    def event(self, event: dict[str, Any]) -> None:
        if event.get("type") == "guard_denial":
            self._denial(event.get("guard_denial") or {})
        elif event.get("type") == "effect":
            effect = event.get("effect") or {}
            if effect.get("type") in STREAMED:
                # The final summary can omit stderr, and failed runs have no summary at all.
                security = effect.get("security") or {}
                self._merge(security)
                self.write("[REDACTED]\n" if _secret(security) else str(effect.get("content") or ""))

    def finish(self, status: str, result: dict[str, Any] | None = None,
               error: dict[str, Any] | None = None) -> dict[str, Any]:
        if result:
            self._merge(result.get("output_security") or {})
            for denial in result.get("denials") or []:
                self._denial(denial)
        if error and error.get("denial"):
            self._denial(error["denial"])
            error = None
        elif error and (_secret(error.get("security") or {}) or self.security.get("secret")):
            error = {"code": error.get("code"), "message": "[REDACTED]"}
        return {"status": status, "security": self.security, "denials": self.denials, "error": error}
