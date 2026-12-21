"""Host side of the private conversation tape, separate from workspace policy checks."""
from __future__ import annotations

import json
import os
from pathlib import Path

from firmhand.runtime import mlldlive


RECORDING = Path(__file__).resolve().with_name("recording.mld")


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
        self.write("userRecord", text=text)

    def close(self):
        try:
            if self.tape:
                self.request("tape:close", tape=self.tape)
        finally:
            self.live.close()

    def write(self, function, **args):
        # Never resolve executable code relative to the session directory. The same pure module serves every turn.
        response = self.request("call", module=str(RECORDING), function=function, args=args, noEffects=True)
        records = response.get("value")
        if not isinstance(records, list) or not records:
            raise HistoryError("Missing conversation records")
        self.record(records)

    def record(self, records):
        self.request("tape:record", tape=self.tape, records=records)

    def call(self, call):
        self.write("callRecord", call=call)

    def result(self, item, failed, security):
        key = item["call_id"]
        labels = list(security.get("labels") or [])
        for flag in ("secret", "influenced", "untrusted"):
            if security.get(flag) and f".{flag}" not in labels:
                labels.append(f".{flag}")
        if key in self.withheld and ".secret" not in labels:
            labels.append(".secret")
        if ".secret" in labels:
            self.withheld.add(key)
        # Withhold before the module call, not just before the tape write.
        self.write("resultRecord", id=key, labels=labels, failed=failed,
                   output=None if key in self.withheld else item["output"])

    def checkpoint(self, batch, notes, replacement, account_tag, *, pending=False, model=None):
        if replacement is not None:
            replacement = [
                {**item, "output": "[withheld: secret]"}
                if item.get("type") == "function_call_output" and item.get("call_id") in self.withheld else item
                for item in replacement
            ]
        self.write("checkpoint", batch=batch, model=model, notes=notes, replacement=replacement,
                   account=account_tag, pending=pending)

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
