"""A long-running `mlld serve live --stdio` process with request-scoped event delivery and cancellation."""
from __future__ import annotations

import base64
import json
import os
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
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
            on_wait: Callable[[threading.Event, float], None] | None = None,
            collect_writes: list | None = None) -> dict[str, Any]:
        output = _Output(write)
        try:
            frame = self.wait(timeout_s, output.event, on_wait)
        except TimeoutError:
            return output.finish("timeout")
        except ConnectionError:
            return output.finish("gone")
        if "error" in frame:
            return output.finish("error", error=frame["error"])
        if collect_writes is not None:
            collect_writes.extend((frame.get("result") or {}).get("stateWrites") or [])
        return output.finish("ok", result=frame.get("result"))


class LiveMlld:
    def __init__(self, argv: list[str], cwd: str, env: dict[str, str], stderr_path: str) -> None:
        self.argv, self.cwd, self.env, self.stderr_path = argv, cwd, env, stderr_path
        self.proc: subprocess.Popen | None = None
        self.writer = threading.Lock()
        self._lock = threading.Lock()
        self._pending: dict[int, Request] = {}
        self._next_id = 0
        self._host: HostSession | None = None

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

    def host_session(self, session: str, parent: str | None, store: TapeStore) -> HostSession:
        # Handles belong to one connection. Reopen the durable session after a crash or forced stop.
        if self._host and self._host.session != session:
            self.end_turn()
        if self._host is None or self._host.proc is not self.proc or self._host.proc.poll() is not None:
            self._host = HostSession(self, session, parent, store)
        return self._host

    def end_turn(self) -> None:
        host, self._host = self._host, None
        if host is not None and host.proc is self.proc and host.proc.poll() is None:
            try:
                host.close()
            except (RuntimeError, OSError):
                # Never leave a session lock behind if the close was refused or timed out.
                self.kill(host.proc)

    def close(self) -> None:
        self.end_turn()
        with self.writer:
            proc = self.proc
            if proc is None:
                return
            try:
                proc.stdin.close()
                proc.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.kill(proc)


class TapeStore:
    """Keep the live protocol's deltas together under Firmhand's session lock, not the checkout's lifetime."""

    def __init__(self, path: Path, required: bool) -> None:
        self.path = path
        self.required = required

    def load(self) -> dict[str, Any]:
        if not self.required:
            return {}
        files: dict[str, bytearray] = {}
        payloads: dict[str, str] = {}
        try:
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    delta = json.loads(line)["stored"]
                    # Runs grow by byte suffixes. Content-addressed payloads are whole, even when sent twice.
                    for run, data in delta["files"].items():
                        files.setdefault(run, bytearray()).extend(base64.b64decode(data, validate=True))
                    payloads.update(delta["payloads"])
            if not files or not all(files.values()):
                raise ValueError
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise RuntimeError("Missing or invalid Firmhand mlld history; restore the session tape") from exc
        return {"files": {k: base64.b64encode(v).decode() for k, v in files.items()}, "payloads": payloads}

    def append(self, result: dict[str, Any]) -> None:
        delta = result.get("stored")
        if not isinstance(delta, dict) or not all(isinstance(delta.get(k), dict) for k in ("files", "payloads")):
            raise RuntimeError("mlld did not return host tape data; check live server compatibility")
        if not self.required and not delta["files"]:
            raise RuntimeError("mlld returned an empty initial tape")
        fields = ("stored", "sealed", "sealReason", "continued", "restartReason")
        row = {k: result[k] for k in fields if k in result}
        # Never silently recreate a missing tape mid-turn.
        with self.path.open("r+b" if self.required else "xb") as f:
            f.seek(0, os.SEEK_END)
            f.write((json.dumps(row) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        self.required = True

    def migrate(self, live: LiveMlld, session: str) -> None:
        # Older sessions kept their tape in the project. Only import runs mlld verified for this session.
        req = live.request("tape:verify", name="firmhand", host="firmhand", session=session, basePath=live.cwd)
        prior = HostSession._result(req)
        if not prior.get("verified") or not prior.get("files"):
            raise RuntimeError("Cannot verify previous mlld history; restore the project's Firmhand tape")
        files = {r["runId"]: base64.b64encode(Path(r["path"]).read_bytes()).decode() for r in prior["files"]}
        self.append({"stored": {"files": files, "payloads": {}}})


class HostSession:
    """One host tape while Firmhand owns the session lock; only labels cross the result boundary."""

    TOOL = "harness:firmhand/mlld"

    def __init__(self, live: LiveMlld, session: str, parent: str | None, store: TapeStore) -> None:
        self.store = store
        self.live, self.session, self.parent = live, session, parent
        extra = {"forkedFrom": parent} if parent else {}
        req = live.request("tape:open", name="firmhand", host="firmhand", session=session,
                           basePath=live.cwd, lockWaitMs=0, store=store.load(), **extra)
        self.proc = req.proc
        try:
            self.tape = self._persist(req)["tape"]
        except BaseException:
            # An interrupted open can still acquire the project lock after the caller has left.
            live.kill(self.proc)
            raise

    @staticmethod
    def _result(req: Request) -> dict[str, Any]:
        frame = req.wait(15)
        if "error" in frame:
            code = frame["error"].get("code", "unknown")
            raise RuntimeError(f"mlld {req.method} failed ({code})")
        if not isinstance(frame.get("result"), dict):
            raise RuntimeError(f"mlld {req.method} returned no result")
        return frame["result"]

    def _persist(self, req: Request) -> dict[str, Any]:
        result = self._result(req)
        try:
            self.store.append(result)
        except BaseException:
            # No further calls may use a handle whose bytes diverged from our durable copy.
            self.live.kill(req.proc)
            raise
        return result

    def check(self, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        # One arbitrary script can write. Never infer read-only behavior by parsing model-supplied text.
        call_id = uuid.uuid4().hex
        req = self.live.request("check", tape=self.tape, tool=self.TOOL, toolUseId=call_id,
                                args=args, labels=[".op:tool:w"])
        return call_id, self._persist(req)

    def record(self, call_id: str, result: dict[str, Any]) -> None:
        security = result["security"]
        labels = list(security.get("labels") or [])
        for flag in ("secret", "untrusted", "influenced"):
            if security.get(flag) and f".{flag}" not in labels:
                labels.append(f".{flag}")
        # Never put the output, raw arguments, or a runtime error body on a project tape.
        fields: dict[str, Any] = {}
        if result["status"] != "ok":
            fields = {"outcome": "failed", "error": result["status"]}
        elif not security.get("secret"):
            fields = {"value": "[output withheld by Firmhand]"}
        self._persist(self.live.request("tape:record", tape=self.tape, kind="tool_result", tool=self.TOOL,
                                        toolUseId=call_id, labels=labels, **fields))

    def close(self) -> None:
        self._persist(self.live.request("tape:close", tape=self.tape))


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
        self.command_failures: list[int] = []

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
                text = "[REDACTED]\n" if _secret(security) else str(effect.get("content") or "")
                # mlld 2.2 emits one diagnostic effect per unhandled failure, not a structured exit code.
                # Never infer script status from these warnings or scan the combined output for them.
                if effect["type"] == "stderr" and not security.get("labels") and not security.get("sources"):
                    match = re.match(r"mlld: command failed \(exit ([1-9][0-9]{0,2})\): ", text)
                    if match and text.endswith("  (run continues; the failing output is captured as the value)\n"):
                        self.command_failures.append(int(match[1]))
                self.write(text)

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
        return {"status": status, "security": self.security, "denials": self.denials, "error": error,
                "command_failures": self.command_failures}
