"""Host side of the private conversation tape, separate from workspace policy checks."""
from __future__ import annotations

import contextlib
import json
import os

from firmhand.runtime import mlldlive


class HistoryError(Exception):
    pass


class History:
    def __init__(self, binary, directory, *, session=None):
        self.directory = directory
        self.session = session or directory.name
        self.live = mlldlive.LiveMlld([binary, "serve", "live", "--stdio"], str(directory),
                                      {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"]}, os.devnull)
        self.tape = None
        self.withheld = set()
        self.pending = None

    def request(self, method, **params):
        try:
            frame = self.live.request(method, **params).wait(30)
        except OSError:
            raise HistoryError(f"Session history unavailable ({method})") from None
        if "error" in frame:
            # RPC errors can quote the record that was refused.
            raise HistoryError(f"Cannot access session history ({method})")
        return frame["result"]

    def open(self, text=None):
        result = self.request("tape:open", name="history", host="firmhand", session=self.session,
                              basePath=str(self.directory), lockWaitMs=0)
        self.tape = result["tape"]
        if text is not None:
            self.user(text)

    def user(self, text):
        self.record(kind="user", conversation="main", text=text)

    def close(self):
        try:
            if self.tape:
                self.request("tape:close", tape=self.tape)
        finally:
            self.live.close()

    @contextlib.contextmanager
    def atomic(self):
        if self.pending is not None:
            raise HistoryError("Nested history writes")
        self.pending = []
        try:
            yield
            self.request("tape:record", tape=self.tape, records=self.pending)
        finally:
            self.pending = None

    def record(self, **fields):
        if self.pending is not None:
            self.pending.append(fields)
        else:
            self.request("tape:record", tape=self.tape, **fields)

    def assistant(self, batch, model):
        reply = batch["reply"]
        ids = [call["result"]["call_id"] for call in batch["calls"]]
        self.record(kind="assistant", conversation="main", model=reply.get("model") or model,
                    message=json.dumps(reply["output"], ensure_ascii=False), toolUseIds=ids, stopReason=reply["status"])

    def call(self, call):
        self.record(kind="tool_call", tool=mlldlive.HostSession.TOOL, toolUseId=call["result"]["call_id"],
                    args=call.get("args", {}))

    def result(self, item, failed, security):
        key = item["call_id"]
        labels = list(security.get("labels") or [])
        for flag in ("secret", "influenced", "untrusted"):
            if security.get(flag) and f".{flag}" not in labels:
                labels.append(f".{flag}")
        if ".secret" in labels:
            self.withheld.add(key)
            fields = {}
        elif failed:
            fields = {"outcome": "failed", "error": item["output"]}
        else:
            fields = {"value": item["output"]}
        self.record(kind="tool_result", tool=mlldlive.HostSession.TOOL, toolUseId=key, labels=labels, **fields)

    def checkpoint(self, batch, notes, replacement, account_tag, *, pending=False):
        data = {"turn": batch["turn"], "usage": batch["usage"], "notes": notes, "account_tag": account_tag}
        if replacement is not None:
            # A snapshot must not put previously withheld results back onto the tape.
            data["replace"] = [
                {**item, "output": "[withheld: secret]"}
                if item.get("type") == "function_call_output" and item.get("call_id") in self.withheld else item
                for item in replacement
            ]
        if pending:
            data["ids"] = [call["result"]["call_id"] for call in batch["calls"]]
            data["output_count"] = len(batch["reply"]["output"])
        self.record(kind="event", type="firmhand.batch" if pending else "firmhand.context", data=data)

    def replay(self, script, turn, *, branch=None, recover=False, timeline=False):
        checked = self.request("tape:verify", name="history", host="firmhand", session=self.session,
                               basePath=str(self.directory))
        if not checked.get("verified") or not checked.get("files"):
            raise HistoryError("Missing or invalid session tape")
        # Only the packaged script is executable. The virtual path resolves the tape within this session.
        result = self.request("process", script=script, filePath=str(self.directory / "history.mld"),
                              payload={"session": self.session, "turn": turn, "branch": branch,
                                       "recover": recover, "timeline": timeline},
                              tape=False)
        data = json.loads(result["output"])
        if data.get("status") == "missing":
            raise HistoryError("No matching completed turn in this session")
        return data
