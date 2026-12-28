"""One-turn JSON Lines output. The editable transcript and session journal are private, not export APIs."""
import json
import os
import time

from firmhand.runtime import agent


def emit(event, **data):
    print(json.dumps(dict(event=event, **data), ensure_ascii=True), flush=True)


class JsonHost(agent.SessionHost):
    def ready(self):
        self.log_to_stderr = False
        self.baseline = {key: self.meta.get(key, 0) for key in (
            "model_calls", "input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens")}
        self.observer = self.display
        emit("session.started", id=self.h.name, model=self.cfg["model"], window=self.cfg.get("context_window") or 0)

    def display(self, kind, data):
        if kind == "script":
            emit("tool.started", id=str(data["id"]), tool="mlld")
        elif kind == "outcome":
            emit("tool.completed", id=str(data["id"]), failed=bool(data["failed"]))
        elif kind == "usage":
            emit("context", used=data["last_context_tokens"], window=self.cfg.get("context_window") or 0,
                 model=self.cfg["model"])

    def finish(self, status, summary):
        def delta(field):
            return self.meta.get(field, 0) - self.baseline.get(field, 0)

        read, write = delta("cached_tokens"), delta("cache_write_tokens")
        usage = dict(input=max(0, delta("input_tokens") - read - write), output=delta("output_tokens"),
                     cache_read=read, cache_write=write)
        turn = dict(id=self.h.name, model=self.cfg["model"], calls=delta("model_calls"), usage=usage)
        try:
            super().finish(status, summary)
            if status != "done":
                emit("turn.failed", status=status, **turn)
                return
            if not summary or turn["calls"] < 1 or min(usage.values()) < 0:
                raise OSError("Invalid turn receipt")
            receipt = dict(**turn, result=summary, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            self.append_receipt(receipt)
        except OSError:
            # A model call or script may already have completed. Do not suggest resubmitting the task.
            emit("turn.failed", status="persistence_error", **turn)
            raise OSError("Cannot save reply; inspect the session before continuing.") from None
        emit("turn.completed", **receipt)

    def append_receipt(self, receipt):
        # Append under the session lock. Consumers may ingest only these explicitly exported turns.
        flags = os.O_CREAT | os.O_APPEND | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(self.h / "replies.jsonl", flags, 0o600), "a+b") as out:
            if out.seek(0, os.SEEK_END):
                out.seek(-1, os.SEEK_END)
                if out.read(1) != b"\n":
                    raise OSError("Incomplete prior receipt")
            out.write(json.dumps(receipt, ensure_ascii=True).encode("ascii") + b"\n")
            out.flush()
            os.fsync(out.fileno())
