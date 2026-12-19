"""Run a single subscription-backed agent.mld session with Firmhand's existing local adapters."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from firmhand import hooks, session
from firmhand.runtime import agent, auth, imagefiles, mlldlive, providers


class Stop(Exception):
    pass


class Spike(agent.Agent):
    def __init__(self, directory, store):
        super().__init__(directory)
        self.store = store
        self.answer = ""
        self.tool_number = 0

    def tool(self, call):
        self.tool_number += 1
        self.meta["tool_calls"] += 1
        name = call.get("name")
        try:
            args = json.loads(call.get("arguments") or "{}")
        except (TypeError, ValueError):
            result = f"{name}: arguments are not valid JSON"
        else:
            result = agent.invalid_arguments(name, args)
            if name != agent.TOOL:
                result = f"unknown tool {name}"
            if result is None:
                print(args.get("description") or "Run mlld script", file=sys.stderr)
                result = self.tool_mlld(args, self.tool_number)
        self.items.append(self.provider.tool_result(call["call_id"], result))

    def accept(self, event):
        if event["type"] == "response":
            self.meta["turn"] = event["turn"]
            self.edited_pending = False
            reply = event["reply"]
            self.account(reply)
            refusal = self.handle_refusal(reply)
            if refusal:
                raise Stop(refusal)
            items, _, self.answer = self.provider.digest(reply)
            self.items.extend(items)
            self.tool_number = 0
            if reply["status"] == "incomplete":
                detail = json.dumps(reply.get("incomplete_details"))
                self.notes.append(f"[harness] the model response was cut off: {detail}")
        elif event["type"] == "tool":
            self.tool(event["call"])
        elif event["type"] == "commit":
            self.load_transcript_if_edited(when="mid-turn")
            self.flush_notes()
            self.append_note(self.status_line())
            self.save_transcript()
            self.save_meta()
        else:
            raise Stop("Unexpected event from agent.mld")

    def settings(self):
        cfg = self.cfg
        return {
            "model": providers.deployment(cfg["model"], cfg.get("accounts")),
            "prompt": self.prompt,
            "user": self.user,
            "session": str(uuid.UUID(self.meta["session_id"])),
            "limit": cfg["max_turns"],
            "parallel_tool_calls": bool(cfg.get("parallel_tool_calls", True)),
            "prompt_cache_key": bool(cfg.get("prompt_cache_key", True)),
            "reasoning_effort": cfg.get("reasoning_effort"),
            "reasoning_summary": cfg.get("reasoning_summary"),
            "service_tier": cfg.get("service_tier"),
        }

    def transcript(self):
        return imagefiles.outgoing(self, self.provider.name)

    def drive(self, live):
        def receive(frame):
            if frame["type"] != "state:write":
                return
            event = frame["write"]["value"]
            self.accept(event)
            if event["type"] == "commit" and event["more"]:
                ack = {"turn": event["turn"], "items": self.transcript()}
                updated = live.request("state:update", requestId=req.id, path="ack", value=ack).wait(10)
                if "error" in updated:
                    raise Stop("Cannot deliver tool results to agent.mld")

        payload = {**self.settings(), "items": self.transcript()}
        req = live.request("execute", filepath=str(Path(live.cwd) / "agent.mld"), payload=payload,
                           state={"ack": {"turn": 0}}, tape=False)
        frame = req.wait(3600, receive)
        if "error" in frame:
            # Never echo a raw provider error or a full interpreter frame.
            raise Stop(f"mlld run failed ({frame['error'].get('code', 'unknown')})")
        result = json.loads(frame["result"]["output"])
        if result["status"] == "http_error":
            raise Stop(f"ChatGPT request failed (HTTP {result['code']})")
        if result["status"] != "done" or not self.answer.strip():
            raise Stop(f"No final reply ({result['status']})")
        return self.answer

    def run_turn(self, interactive=False):
        # This process runs packaged code only. Never add its credential to os.environ, the tool process or the RPC.
        env = {"HOME": str(Path.home()), "PATH": os.environ["PATH"], "FIRMHAND_NEXT_ACCESS": self.store.access_token()}
        self.meta["auth"] = "chatgpt"
        live = mlldlive.LiveMlld([self.cfg["mlld_bin"], "serve", "live", "--stdio"], str(HERE), env, os.devnull)
        with contextlib.closing(live):
            try:
                return "done", self.drive(live)
            except Stop as exc:
                return "error", str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-p", metavar="TASK")
    mode.add_argument("--check", action="store_true", help="check login and mlld availability offline")
    args = parser.parse_args()
    # OAuth refresh tokens rotate. Both versions must use the same lock and the same atomic credential file.
    store = auth.Store()
    if not store.has_login():
        raise Stop("No ChatGPT subscription login. Run `firmhand login` in the original installation.")
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise Stop("mlld is not installed")
    if args.check:
        print("ChatGPT subscription login found; mlld available (offline check).")
        return 0
    os.environ["FIRMHAND_HOME"] = str(Path.home() / ".firmhand-next")
    cwd = Path.cwd()
    overrides = {"auth": "chatgpt", "provider": providers.RESPONSES, "api_base": auth.RESOURCE,
                 "mlld_bin": str(Path(binary).absolute()), "max_turns": 20, "mlld_box": "on",
                 "shell_environment_policy": {"inherit": "core"}}
    directory = session.create(cwd, interactive=False, overrides=overrides)
    context = session.context_block(cwd, project=session.trust(cwd) is True)
    (directory / "task.md").write_text(context + args.p.strip() + "\n", encoding="utf-8")
    worker = Spike(directory, store)
    hooks.attach(worker, directory, cwd)
    rc = worker.run()
    print(worker.meta["finish_summary"], file=sys.stderr if rc else sys.stdout)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Stop, auth.AuthError, OSError) as error:
        sys.exit(str(error))
