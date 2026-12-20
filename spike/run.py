"""Run a single subscription-backed agent.mld session with Firmhand's existing local adapters."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

from spike_history import History, HistoryError
from firmhand import hooks, session
from firmhand.runtime import agent, auth, imagefiles, mlldlive, providers


class Stop(Exception):
    pass


class Spike(agent.Agent):
    def __init__(self, directory, store, *, followup=None, pins=None):
        super().__init__(directory)
        self.store = store
        self.followup = followup
        self.pins = pins or {}
        self.previous = None
        self.replace_pending = False
        self.withheld = set()

    def load_state(self):
        if self.followup is None:
            return super().load_state()
        # Agent.start holds the session lock here. Check the tape before writing or running any tools.
        info = agent.read_json(self.h / "session.json", {})
        if info.get("cwd") != str(Path.cwd()):
            raise Stop("Resume from the original working directory.")
        meta = agent.read_json(self.state_dir / "meta.json", {})
        if not meta or not re.fullmatch("[0-9a-f]{32}", str(meta.get("session_id"))):
            raise Stop("Missing or invalid session metadata.")
        with contextlib.closing(History(self.pins["mlld_bin"], self.h)) as history:
            restored = history.replay((HERE / "history.mld").read_text(encoding="utf-8"), None)
        if restored["turn"] != meta.get("turn"):
            raise Stop("Session metadata and the last completed turn disagree. Inspect the session with --history.")
        self.items = restored["items"]
        self.previous = {"turn": restored["turn"], "totals": restored["totals"]}
        self.withheld.update(restored["withheld"])
        self.replace_pending = restored["interrupted"]
        self.meta.update(meta)
        self.meta.update(restored["totals"])
        self.meta.update(status="running", finish_summary=None)
        self.transcript_sha = meta.get("transcript_sha", "")
        self.saved_len = len(self.items)
        self.load_transcript_if_edited(when="between turns")
        if self.edited_pending:
            self.replace_pending = True
            for item in self.items:
                if item.get("type") == "function_call_output" and item.get("call_id") in self.withheld:
                    item["output"] = "[withheld: secret]"
        return True

    def load_config(self):
        super().load_config()
        if self.followup is not None:
            # Never let a saved config redirect the credentialed driver or change the workspace sandbox.
            self.cfg.update(self.pins, workdir=str(Path.cwd()))

    def _run_mlld(self, *args, **kwargs):
        result = super()._run_mlld(*args, **kwargs)
        self.tool_security = result.get("security") or {}
        self.tool_failed = result["status"] != "ok"
        return result

    def tool(self, number, call):
        self.history.call(call)
        self.tool_security = {}
        self.tool_failed = "error" in call
        self.meta["tool_calls"] += 1
        if "error" in call:
            result = call["error"]
        else:
            args = call["args"]
            print(args.get("description") or "Run mlld script", file=sys.stderr)
            result = self.tool_mlld(args, number)
        item = {**call["result"], "output": result}
        self.history.result(item, self.tool_failed, self.tool_security)
        return item

    def record_usage(self, reply, usage):
        self.meta.update(usage["totals"])
        self.context_est = None
        cost = usage["cost"]
        if cost is None:
            self.meta["cost_known"] = False
        else:
            self.meta["cost_usd"] = round(self.meta["cost_usd"] + cost, 6)
        latency = float(reply.get("_latency_s") or 0)
        self.meta["model_latency_s"] = round(self.meta["model_latency_s"] + latency, 1)
        self.journal("model_call", request=self._req, model=reply.get("model"), request_model=str(self.cfg["model"]),
                     status=reply["status"], **usage["tokens"], cost_usd=round(cost, 6) if cost is not None else None,
                     latency_s=round(latency, 1), incomplete=reply.get("incomplete_details"))

    def accept(self, batch):
        turn = self.meta["turn"] = batch["turn"]
        self.edited_pending = False
        reply = batch["reply"]
        self.record_usage(reply, batch["usage"])
        if reply.get("refusal") is not None:
            raise Stop(self.handle_refusal(reply))
        self.history.assistant(batch, self.cfg["model"])
        if batch["answer"]:
            self.journal("assistant", text=batch["answer"])
        self.items.extend(reply["output"])
        host_start = len(self.items)
        if reply["status"] == "incomplete":
            detail = json.dumps(reply.get("incomplete_details"))
            self.notes.append(f"[harness] the model response was cut off: {detail}")
        for number, call in enumerate(batch["calls"], 1):
            self.items.append(self.tool(number, call))
        self.load_transcript_if_edited(when="mid-turn")
        notes_start = len(self.items)
        self.flush_notes()
        if not batch["empty"]:
            self.append_note(self.status_line())
        self.save_transcript()
        self.save_meta()
        # User messages can include image paths that save_transcript freezes into snapshots.
        replace = self.edited_pending or any(item.get("role") == "user" for item in reply["output"])
        snapshot = self.items if replace or self.replace_pending else None
        self.history.checkpoint(batch, self.items[notes_start:], snapshot)
        self.replace_pending = False
        if not batch["more"]:
            return None
        if replace:
            return {"turn": turn, "replace": self.transcript()}
        return {"turn": turn, "append": self.items[host_start:]}

    def settings(self):
        cfg = self.cfg
        rates = self._rates(0)
        return {
            "previous": self.previous,
            "rates": rates,
            "long_above": int(rates.get("long_above") or agent.LONG_CONTEXT_ABOVE),
            "model": cfg["model"],
            "accounts": cfg.get("accounts"),
            "prompt": self.prompt,
            "user": self.user,
            "session": self.meta["session_id"],
            "limit": cfg["max_turns"],
            "parallel_tool_calls": bool(cfg.get("parallel_tool_calls", True)),
            "prompt_cache_key": bool(cfg.get("prompt_cache_key", True)),
            "reasoning_effort": cfg.get("reasoning_effort"),
            "reasoning_summary": cfg.get("reasoning_summary"),
            "service_tier": cfg.get("service_tier"),
        }

    def transcript(self):
        return imagefiles.outgoing(self, self.provider.name)

    def drive(self, live, checkpoint):
        def receive(frame):
            if frame["type"] != "state:write":
                return
            if frame["write"]["path"] != "batch":
                raise Stop("Unexpected state write from agent.mld")
            ack = self.accept(frame["write"]["value"])
            if ack is not None:
                updated = live.request("state:update", requestId=req.id, path="ack", value=ack).wait(10)
                if "error" in updated:
                    raise Stop("Cannot deliver tool results to agent.mld")

        payload = {**self.settings(), "items": self.transcript(), "checkpoint": checkpoint}
        req = live.request("execute", filepath=str(Path(live.cwd) / "agent.mld"), payload=payload,
                           state={"ack": {"turn": 0}}, tape=False)
        frame = req.wait(3600, receive)
        if "error" in frame:
            # Never echo a raw provider error or a full interpreter frame.
            raise Stop(f"mlld run failed ({frame['error'].get('code', 'unknown')})")
        return json.loads(frame["result"]["output"])

    @staticmethod
    def answer(result):
        if result["status"] == "empty":
            raise Stop("The model returned no text or tool calls in 3 consecutive responses; no final answer received")
        if result["status"] == "usage_limit":
            raise Stop(f"ChatGPT subscription usage limit reached. Manage usage: {auth.USAGE_URL}")
        if result["status"] == "context_full":
            raise Stop("The conversation no longer fits the context window.")
        if result["status"] == "rate_limit":
            raise Stop("ChatGPT rate limit reached. Try again later.")
        if result.get("http") == 401:
            raise Stop("ChatGPT rejected the login. Run `firmhand login` in the original installation.")
        if result.get("http"):
            raise Stop(f"ChatGPT request failed (HTTP {result['http']})")
        if result["status"] == "interrupted":
            raise Stop("ChatGPT stream ended before a complete response arrived.")
        if result["status"] != "done" or not result["answer"].strip():
            raise Stop(f"No final reply ({result['status']})")
        return result["answer"]

    def run_turn(self, interactive=False):
        try:
            with contextlib.closing(History(self.cfg["mlld_bin"], self.h)) as self.history:
                if self.followup is None:
                    self.history.open(self.items[0]["content"][0]["text"])
                else:
                    self.history.withheld.update(self.withheld)
                    self.history.open(self.followup)
                    self.items.append(self.provider.user([{"type": "input_text", "text": self.followup}]))
                    self.journal("user", text=self.followup)
                    self.save_transcript()
                    self.save_meta()
                return self.run_driver()
        except HistoryError as exc:
            return "error", str(exc)

    def run_driver(self):
        # Never add the credential to os.environ, the workspace process or the RPC.
        self.meta["auth"] = "chatgpt"
        account = self.store.load().get("active")
        argv = [self.cfg["mlld_bin"], "serve", "live", "--stdio"]
        checkpoint = None
        try:
            while True:
                if checkpoint is None:
                    access = self.store.access_token()
                else:
                    if self.store.load().get("active") != account or not self.store.has_login():
                        raise Stop("ChatGPT login changed during the session; stopped before retrying.")
                    access = self.store.access_token(force_refresh=True)
                if self.store.load().get("active") != account:
                    raise Stop("ChatGPT login changed during the session; stopped before sending.")
                env = {"HOME": str(Path.home()), "PATH": os.environ["PATH"], "FIRMHAND_NEXT_ACCESS": access}
                with contextlib.closing(mlldlive.LiveMlld(argv, str(HERE), env, os.devnull)) as live:
                    result = self.drive(live, checkpoint)
                if result["status"] != "refresh" or checkpoint is not None:
                    return "done", self.answer(result)
                checkpoint = result["checkpoint"]
        except auth.AuthError:
            return "error", "Could not refresh ChatGPT login. Check the connection or run `firmhand login`."
        except Stop as exc:
            return "error", str(exc)


SESSION_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")


def session_directory(name):
    if not SESSION_ID.fullmatch(name):
        raise Stop("Unknown session ID")
    directory = Path.home() / ".firmhand-next" / "sessions" / name
    if directory.is_symlink() or not directory.is_dir():
        raise Stop("Unknown session ID")
    return directory


def list_sessions(binary):
    root = Path.home() / ".firmhand-next" / "sessions"
    if not root.is_dir():
        return []
    candidates = []
    for directory in root.iterdir():
        if directory.is_symlink() or not SESSION_ID.fullmatch(directory.name):
            continue
        meta = directory / ".state" / "meta.json"
        with contextlib.suppress(OSError):
            candidates.append((meta.stat().st_mtime_ns, directory.name))
    if not candidates:
        return []
    ids = [name for _, name in sorted(candidates, reverse=True)]
    with contextlib.closing(History(binary, root)) as reader:
        script = (HERE / "sessions.mld").read_text(encoding="utf-8")
        result = reader.request("process", script=script, filePath=str(root / "sessions.mld"),
                                payload={"ids": ids, "cwd": str(Path.cwd())}, tape=False)
        return json.loads(result["output"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-p", metavar="TASK")
    mode.add_argument("--check", action="store_true", help="check login and mlld availability offline")
    mode.add_argument("--sessions", action="store_true", help="list local sessions for this workspace offline")
    mode.add_argument("--history", metavar="SESSION", help="reconstruct working context from the local tape")
    parser.add_argument("--resume", metavar="SESSION", help="continue a session with a new -p message")
    parser.add_argument("--turn", type=int, help="completed turn to reconstruct (default: latest)")
    args = parser.parse_args()
    if args.resume is not None and not (args.p and args.p.strip()):
        parser.error("--resume requires a non-empty -p message")
    if args.turn is not None and (not args.history or args.turn < 1):
        parser.error("--turn requires --history and a positive turn number")
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise Stop("mlld is not installed")
    if args.sessions:
        print(json.dumps(list_sessions(binary), indent=2))
        return 0
    if args.history is not None:
        directory = session_directory(args.history)
        with contextlib.closing(History(binary, directory)) as history:
            script = (HERE / "history.mld").read_text(encoding="utf-8")
            data = history.replay(script, args.turn)
            print(json.dumps({"turn": data["turn"], "items": data["items"]}, ensure_ascii=False, indent=2))
        return 0
    # OAuth refresh tokens rotate. Both versions must use the same lock and the same atomic credential file.
    store = auth.Store()
    if not store.has_login():
        raise Stop("No ChatGPT subscription login. Run `firmhand login` in the original installation.")
    if args.check:
        print("ChatGPT subscription login found; mlld available (offline check).")
        return 0
    os.environ["FIRMHAND_HOME"] = str(Path.home() / ".firmhand-next")
    cwd = Path.cwd()
    overrides = {"auth": "chatgpt", "provider": providers.RESPONSES, "api_base": auth.RESOURCE,
                 "mlld_bin": str(Path(binary).absolute()), "max_turns": 20, "mlld_box": "on",
                 "shell_environment_policy": {"inherit": "core"}}
    if args.resume is not None:
        directory = session_directory(args.resume)
        worker = Spike(directory, store, followup=args.p.strip(), pins=overrides)
    else:
        directory = session.create(cwd, interactive=False, overrides=overrides)
        context = session.context_block(cwd, project=session.trust(cwd) is True)
        (directory / "task.md").write_text(context + args.p.strip() + "\n", encoding="utf-8")
        worker = Spike(directory, store)
    print(f"Session: {directory.name}", file=sys.stderr)
    hooks.attach(worker, directory, cwd)
    rc = worker.run()
    print(worker.meta["finish_summary"], file=sys.stderr if rc else sys.stdout)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Stop, HistoryError, agent.SessionBusy, auth.AuthError, OSError) as error:
        sys.exit(str(error))
