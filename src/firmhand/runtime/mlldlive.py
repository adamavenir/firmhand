"""A long-running `mlld serve live --stdio` process with request-scoped event delivery and cancellation."""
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


class Request:
    def __init__(self, server: LiveMlld, proc: subprocess.Popen, rid: int, method: str) -> None:
        self.server, self.proc, self.id, self.method = server, proc, rid, method
        self.frames: queue.Queue = queue.Queue()
        self.done = threading.Event()
        self.cancelled_at: float | None = None

    def cancel(self) -> None:
        with self.server.writer:
            if self.done.is_set() or self.cancelled_at is not None:
                return
            self.cancelled_at = time.monotonic()
            if self.method in ("process", "execute"):
                _send(self.proc, {"method": "cancel", "id": self.id})

    def wait(self, timeout_s: float, event: Callable[[dict[str, Any]], None] | None = None,
             on_wait: Callable[[threading.Event, float], None] | None = None) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                now = time.monotonic()
                if not self.done.is_set():
                    if now >= deadline:
                        self.cancel()
                    if self.cancelled_at is not None:
                        if now - self.cancelled_at >= CANCEL_GRACE_S:
                            self.server.kill(self.proc)
                            raise TimeoutError("mlld did not stop")
                    elif on_wait:
                        on_wait(self.done, deadline)
                try:
                    frame = self.frames.get(timeout=0.05)
                except queue.Empty:
                    continue
                if frame is not None and "event" in frame:
                    if event:
                        event(frame["event"])
                    continue
                if self.cancelled_at is not None:
                    raise TimeoutError("mlld request cancelled")
                if frame is None:
                    raise ConnectionError("mlld server exited")
                return frame
        except BaseException:
            # Ctrl-C or a failed output sink must not leave a script modifying the workdir.
            if not self.done.is_set() and self.cancelled_at is None:
                self.cancel()
                if not self.done.wait(CANCEL_GRACE_S):
                    self.server.kill(self.proc)
            raise

    def run(self, timeout_s: float, write: Callable[[str], None],
            on_wait: Callable[[threading.Event, float], None] | None = None) -> dict[str, Any]:
        output = _Output(write)
        try:
            frame = self.wait(timeout_s, output.event, on_wait)
        except TimeoutError:
            return output.finish("timeout")
        except ConnectionError:
            return output.finish("gone")
        if "error" in frame:
            return output.finish("error", error=frame["error"])
        return output.finish("ok", result=frame.get("result"))


class LiveMlld:
    def __init__(self, argv: list[str], cwd: str, env: dict[str, str], stderr_path: str) -> None:
        self.argv, self.cwd, self.env, self.stderr_path = argv, cwd, env, stderr_path
        self.proc: subprocess.Popen | None = None
        self.writer = threading.Lock()
        self._lock = threading.Lock()
        self._pending: dict[int, Request] = {}
        self._next_id = 0

    def request(self, method: str, **params: Any) -> Request:
        # Serialize writes, not reads: a large request must not block draining the stdout pipe.
        with self.writer:
            with self._lock:
                if self.proc is None or self.proc.poll() is not None:
                    with open(self.stderr_path, "ab") as err:
                        self.proc = subprocess.Popen(self.argv, cwd=self.cwd, stdin=subprocess.PIPE,
                                                     stdout=subprocess.PIPE, stderr=err, start_new_session=True,
                                                     env=self.env)
                    threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
                self._next_id += 1
                req = Request(self, self.proc, self._next_id, method)
                self._pending[req.id] = req
            _send(req.proc, {"method": method, "id": req.id, "params": params})
            return req

    def _read(self, proc: subprocess.Popen) -> None:
        try:
            for line in proc.stdout:
                try:
                    frame = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(frame, dict):
                    continue
                event = frame.get("event")
                rid = event.get("requestId") if isinstance(event, dict) else frame.get("id")
                if not isinstance(rid, int):
                    continue
                with self._lock:
                    req = self._pending.get(rid)
                    if req is None or req.proc is not proc:
                        continue
                    if event is None:
                        del self._pending[rid]
                        req.done.set()
                    req.frames.put(frame)
        finally:
            with self._lock:
                if self.proc is proc:
                    self.proc = None
                for rid, req in list(self._pending.items()):
                    if req.proc is proc:
                        del self._pending[rid]
                        req.done.set()
                        req.frames.put(None)
            proc.stdout.close()
            proc.wait()

    def kill(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()

    def close(self) -> None:
        with self.writer:
            proc = self.proc
            if proc is None:
                return
            try:
                proc.stdin.close()
                proc.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.kill(proc)


def _send(proc: subprocess.Popen, frame: dict[str, Any]) -> None:
    try:
        proc.stdin.write((json.dumps(frame) + "\n").encode("utf-8"))
        proc.stdin.flush()
    except (OSError, ValueError):
        pass  # The reader delivers EOF to all pending requests, including this one.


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
