"""Run a single subscription-backed agent.mld session with Firmhand's existing local adapters."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import select
import shutil
import signal
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__:
    from .spike_history import History, HistoryError
    from .spike_workspace import Project
else:
    # Keep the isolated, dependency-free launcher for headless use from a checkout.
    sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
    from spike_history import History, HistoryError
    from spike_workspace import Project
from firmhand import hooks, session
from firmhand.runtime import agent, auth, imagefiles, mlldlive, providers


class Stop(Exception):
    pass


class EndChat(Exception):
    """Left a resumed session without sending a message."""


class Spike(agent.Agent):
    def __init__(self, directory, store, *, followup=None, pins=None, allow_account_change=False):
        super().__init__(directory)
        self.store = store
        self.allow_account_change = allow_account_change
        self.next_prompt = None
        self.resume_prompt = None
        self.steering = read_steering
        self.followup = followup
        self.pins = pins or {}
        self.previous = None
        self.replace_pending = False
        self.withheld = set()

    def start(self):
        self.account = self.store.load().get("active")
        if not isinstance(self.account, str) or not self.account:
            raise Stop("Cannot identify the active ChatGPT account. Run `firmhand login`.")
        resumed = super().start()
        hooks.attach(self, self.h, Path.cwd())
        self.observe("session", model=self.cfg["model"], turn=self.meta["turn"],
                     effort=self.cfg.get("reasoning_effort"), window=self.cfg.get("context_window"))
        return resumed

    def account_tag(self, history):
        # Native forks keep the tape key. Unrelated sessions should not carry a shared account identifier.
        return agent.sha(f"firmhand:chatgpt:{history.session}:{self.account}".encode())

    def load_state(self):
        if self.followup is None and not self.resume_prompt:
            return super().load_state()
        # Agent.start holds the session lock here. Check the tape before writing or running any tools.
        info = agent.read_json(self.h / "session.json", {})
        if info.get("cwd") != str(Path.cwd()):
            raise Stop("Resume from the original working directory.")
        meta = agent.read_json(self.state_dir / "meta.json", {})
        if not meta or not re.fullmatch("[0-9a-f]{32}", str(meta.get("session_id"))):
            raise Stop("Missing or invalid session metadata.")
        with conversation(self.pins["mlld_bin"], self.h) as history:
            script = (HERE / "history.mld").read_text(encoding="utf-8")
            restored = history.replay(script, None, recover=True, timeline=bool(self.resume_prompt))
            if not self.allow_account_change and restored.get("account_tag") != self.account_tag(history):
                reason = ("The ChatGPT account has changed" if restored.get("account_tag") else
                          "The previous ChatGPT account is unknown")
                raise Stop(f"{reason}. Use --allow-account-change to send this context to the active account.")
            if restored["turn"] != meta.get("turn"):
                raise Stop("Session metadata and the last completed turn disagree. Inspect the session with --history.")
            recovery = restored.get("recovery")
            if self.resume_prompt:
                # Hold the session lock while browsing. Do not open a new tape or repair a batch until submission.
                self.observe("session", model=self.cfg["model"], turn=restored["turn"],
                             effort=self.cfg.get("reasoning_effort"), window=self.cfg.get("context_window"))
                self.show_context(restored["items"], meta, recovery["tail_count"] if recovery else 0)
                self.followup = self.resume_prompt(restored)
                if self.followup is None:
                    raise EndChat
                self.check_login()
            if recovery:
                # Checkpoint the recovered context before a new prompt can add events to this batch.
                history.withheld.update(restored["withheld"])
                history.open()
                history.checkpoint(recovery, [], restored["items"], restored["account_tag"])
                meta["tool_calls"] = recovery["tool_calls"]
                self.notice("Recovered an unfinished batch. Check for running scripts and file changes.")
        self.items = restored["items"]
        self.previous = {"turn": restored["turn"], "totals": restored["totals"]}
        self.withheld.update(restored["withheld"])
        self.replace_pending = restored["interrupted"]
        self.meta.update(meta)
        self.meta.update(restored["totals"])
        self.meta.update(status="running", finish_summary=None)
        self.transcript_sha = meta.get("transcript_sha", "")
        self.saved_len = len(self.items) - (recovery["tail_count"] if recovery else 0)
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

    def _run_mlld(self, live, args, cmd, timeout, write):
        try:
            project = Project.for_tool(self, live)
            if not project:
                result = super()._run_mlld(live, args, cmd, timeout, write)
            else:
                result = self.run_in_project(project, args, cmd, timeout, write)
        except (OSError, RuntimeError, ValueError) as exc:
            raise Stop("Cannot verify or update workspace policy history; check mlld and the project tape.") from exc
        self.tool_security = result.get("security") or {}
        self.tool_failed = result["status"] != "ok"
        return result

    def run_in_project(self, project, args, cmd, timeout, write):
        self._check_cancel()
        with project.opened(self.meta.get("mlld_parent_session")):
            self.meta.update(mlld_session=project.key["session"], mlld_store=False)
            self.save_meta()
            key, check = project.check(args)
            verdict = check.get("verdict")
            if verdict != "allow":
                reason = "requires approval" if verdict == "ask" else "denied"
                write(f"mlld: project policy {reason}; the script was not run\n")
                return {"status": "denied", "denials": [{"verdict": verdict, "check": check.get("check")}]}
        path = str(Path(project.live.cwd) / "firmhand-script.mld")
        with self._cancel_lock:
            self._check_cancel()
            self._request = project.live.request("process", script=cmd, filePath=path,
                                                 host_session={**project.key, "author": "model"})
        try:
            result = self._request.run(timeout, write, on_wait=self._cache_keepalive())
        finally:
            with self._cancel_lock:
                self._request = None
        if (result.get("error") or {}).get("code") == "INVALID_REQUEST":
            raise Stop("Model-authored workspace sessions require mlld with host_session.author support.")
        if not self._cancel.is_set():
            with project.opened():
                project.record(key, result)
        return result

    def show_context(self, items, meta, tail=0):
        if self.observer:
            self.observe("working", items=items[:], path=self.h / "transcript.json",
                         saved=meta.get("transcript_sha", ""), tail=tail)

    def notice(self, text):
        if self.observer:
            self.observe("notice", text=text)
        else:
            print(text, file=sys.stderr)

    @contextlib.contextmanager
    def batch_signals(self):
        # Keep Ctrl-C deferred across interleaved RPC events until every requested call has an outcome.
        self.interrupted = self.executing = False

        def interrupt(signum, frame):
            self.interrupted = True
            if self.executing:
                raise KeyboardInterrupt

        previous = signal.signal(signal.SIGINT, interrupt)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)
        if self.interrupted:
            raise KeyboardInterrupt

    def tool(self, call):
        if "skip" in call:
            item = {**call["result"], "output": call["error"]}
            self.history.result(item, True, {})
            self.observe("skipped", reason=call["skip"])
            return item
        self.history.call(call)
        self.tool_security = {}
        self.tool_failed = "error" in call
        self.meta["tool_calls"] += 1
        if "error" in call:
            result = call["error"]
        else:
            args = call["args"]
            title = args.get("description") or "Run mlld script"
            if self.observer:
                self.observe("script", id=call["result"]["call_id"], title=title, source=args["source"])
            else:
                print(title, file=sys.stderr)
            try:
                self.executing = True
                if self.interrupted:
                    raise KeyboardInterrupt
                result = self.tool_mlld(args, call["number"])
            except KeyboardInterrupt:
                self.interrupted = True
                self.tool_failed = True
                result = "Interrupted by the user. No result available; workspace files may have changed."
            finally:
                self.executing = False
        item = {**call["result"], "output": result}
        self.history.result(item, self.tool_failed, self.tool_security)
        # The same item feeds disk, the renderer and the next model request, including full context replacements.
        if item["call_id"] in self.history.withheld:
            item["output"] = "[withheld: secret]"
        if self.observer:
            self.observe("outcome", id=item["call_id"], failed=self.tool_failed, output=item["output"])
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

    def begin(self, batch):
        self.redirects = []
        turn = self.meta["turn"] = batch["turn"]
        self.edited_pending = False
        reply = batch["reply"]
        self.record_usage(reply, batch["usage"])
        if reply.get("refusal") is not None:
            raise Stop(self.handle_refusal(reply))
        self.observe("usage", turn=turn, **batch["usage"]["totals"])
        if batch["answer"] and batch["more"]:
            self.observe("commentary", text=batch["answer"])
        if batch["answer"]:
            self.journal("assistant", text=batch["answer"])
        self.items.extend(reply["output"])
        if reply["status"] == "incomplete":
            detail = json.dumps(reply.get("incomplete_details"))
            self.notes.append(f"[harness] the model response was cut off: {detail}")
        if batch["calls"]:
            # A killed launcher cannot run its interrupt handler. Persist usage and identity before any side effects.
            prefix = self.items if self.replace_pending else None
            with self.history.atomic():
                self.history.assistant(batch, self.cfg["model"])
                self.history.checkpoint(batch, [], prefix, self.account_tag(self.history), pending=True)
            self.save_meta()

    def accept(self, batch):
        turn, reply = batch["turn"], batch["reply"]
        self.load_transcript_if_edited(when="mid-turn")
        notes_start = len(self.items)
        self.flush_notes()
        if not batch["empty"]:
            self.append_note(self.status_line())
        if self.interrupted:
            self.meta["status"] = "interrupted"
        self.save_transcript()
        self.save_meta()
        # User messages can include image paths that save_transcript freezes into snapshots.
        replace = self.edited_pending or any(item.get("role") == "user" for item in reply["output"])
        snapshot = self.items if replace or self.replace_pending else None
        with self.history.atomic():
            if not batch["calls"]:
                self.history.assistant(batch, self.cfg["model"])
            self.history.checkpoint(batch, self.items[notes_start:], snapshot, self.account_tag(self.history))
        self.show_context(self.items, self.meta)
        self.replace_pending = False
        if not batch["more"] and (self.next_prompt is None or batch["empty"]):
            return None
        # outgoing() may return self.items itself. Freeze the prefix before appending new messages locally.
        ack = {"turn": turn}
        if replace:
            ack["replace"] = self.transcript()[:]
        else:
            ack["append"] = self.items[notes_start:]
        if self.next_prompt and batch["more"] and not self.interrupted:
            # Also catch input during the last tool. All calls must be paired before the new user messages.
            steering = self.redirects + self.steering()
            if steering:
                self.check_login()
                for text in steering:
                    self.history.user(text)
                    self.append_user(text)
                    self.observe("steered", text=text)
                ack["steer"] = steering
        return ack

    def settings(self):
        cfg = self.cfg
        rates = self._rates(0)
        return {
            "chat": self.next_prompt is not None,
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

    @staticmethod
    def expected_ask(ask, question, label, *, free_text=True):
        return (ask.get("source") == "person" and ask.get("menu") == "developer"
                and bool(ask.get("freeText")) == free_text
                and ask.get("question") == [{"text": question, "agentWritten": False}]
                and ask.get("options") == [{"id": "1", "label": label, "agentWritten": False}])

    def prompt_reply(self, ask, pending):
        if not pending or not self.expected_ask(ask, "Next message", "End chat"):
            raise Stop("Unexpected question from agent.mld")
        answer, ack = pending
        text = self.next_prompt(answer)
        if text is None:
            return None, {"chosen": "1"}
        self.check_login()
        self.load_transcript_if_edited(when="between turns")
        self.replace_pending = self.edited_pending
        self.history.user(text)
        self.append_user(text)
        if self.edited_pending:
            # mlld appends the free-text answer itself after adopting the revised prefix.
            ack = {"turn": ack["turn"], "replace": self.transcript()[:-1]}
        return ack, {"text": text}

    def drive(self, live, checkpoint):
        deadline = time.monotonic() + 3600

        def check_timeout(done, _):
            if time.monotonic() >= deadline:
                raise Stop("Timed out waiting for the model.")

        pending = active = receipt = None
        dispatched = 0
        stack = contextlib.ExitStack()

        def update(ack, path="ack"):
            updated = live.request("state:update", requestId=req.id, path=path, value=ack).wait(10)
            if "error" in updated:
                raise Stop("Cannot deliver the updated context to agent.mld")

        def receive(frame):
            nonlocal deadline, pending, active, receipt, dispatched
            if frame["type"] == "guard_ask":
                ask = frame["guard_ask"]
                if receipt is not None:
                    if not self.expected_ask(ask, "Workspace receipt", "Ready", free_text=False):
                        raise Stop("Unexpected question from agent.mld")
                    if self.next_prompt and not self.interrupted and not self.redirects:
                        self.redirects = self.steering()
                    receipt.update(interrupted=self.interrupted, redirected=bool(self.redirects))
                    update(receipt, "receipt")
                    reply = {"chosen": "1"}
                    receipt = None
                else:
                    ack, reply = self.prompt_reply(ask, pending)
                    pending = None
                    if ack is not None:
                        update(ack)
                    deadline = time.monotonic() + 3600
                result = live.request("ask:answer", requestId=req.id, askId=ask["askId"], **reply).wait(10)
                if "error" in result:
                    raise Stop("Cannot deliver input to agent.mld")
                return
            if frame["type"] != "state:write":
                return
            path, value = frame["write"]["path"], frame["write"]["value"]
            if pending or receipt is not None:
                raise Stop("Unexpected state write from agent.mld")
            if path == "batch" and active is None:
                stack.enter_context(self.batch_signals())
                active = value
                dispatched = 0
                self.begin(active)
                if active["calls"]:
                    receipt = {"turn": active["turn"], "number": 0}
                    return
            elif path == "dispatch" and active is not None:
                number = value["number"]
                if (value["turn"] != active["turn"] or number != dispatched + 1
                        or number > len(active["calls"])
                        or value["result"]["call_id"] != active["calls"][number - 1]):
                    raise Stop("Unexpected tool dispatch from agent.mld")
                dispatched = number
                item = self.tool(value)
                self.items.append(item)
                receipt = {"turn": active["turn"], "number": number, "output": item["output"]}
                return
            elif not (path == "commit" and active and value == active["turn"] and dispatched == len(active["calls"])):
                raise Stop("Unexpected state write from agent.mld")
            batch, active = active, None
            ack = self.accept(batch)
            stack.close()
            if ack is not None:
                if batch["more"]:
                    if ack.get("steer"):
                        deadline = time.monotonic() + 3600
                    update(ack)
                else:
                    pending = batch["answer"], ack

        prompts = {"asks": "host", "askTimeoutMs": 86_400_000}
        payload = {**self.settings(), "items": self.transcript(), "checkpoint": checkpoint}
        req = live.request("execute", filepath=str(Path(live.cwd) / "agent.mld"), payload=payload,
                           state={"ack": {"turn": 0}}, tape=False, **prompts)
        with stack:
            frame = req.wait(float("inf"), receive, check_timeout)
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

    def append_user(self, text):
        self.items.append(self.provider.user([{"type": "input_text", "text": text}]))
        self.journal("user", text=text)
        self.save_transcript()
        self.save_meta()
        self.show_context(self.items, self.meta)

    def run_turn(self, interactive=False):
        try:
            with conversation(self.cfg["mlld_bin"], self.h) as self.history:
                if self.followup is None:
                    self.history.open(self.items[0]["content"][0]["text"])
                    self.show_context(self.items, self.meta)
                else:
                    self.history.withheld.update(self.withheld)
                    self.history.open(self.followup)
                    self.append_user(self.followup)
                return self.run_driver()
        except HistoryError as exc:
            return "error", str(exc)

    def check_login(self):
        if self.store.load().get("active") != self.account or not self.store.has_login():
            raise Stop("ChatGPT login changed during the session; stopped before sending.")

    def run_driver(self):
        # Never add the credential to os.environ, the workspace process or the RPC.
        self.meta["auth"] = "chatgpt"
        argv = [self.cfg["mlld_bin"], "serve", "live", "--stdio"]
        checkpoint = None
        try:
            while True:
                self.check_login()
                if checkpoint is None:
                    access = self.store.access_token()
                else:
                    access = self.store.access_token(force_refresh=True)
                # Check both fields in one snapshot, even if the active account changed twice during refresh.
                current = self.store.load()
                active = current.get("accounts", {}).get(self.account, {})
                if current.get("active") != self.account or active.get("access_token") != access:
                    raise Stop("ChatGPT login changed during the session; stopped before sending.")
                env = {"HOME": str(Path.home()), "PATH": os.environ["PATH"], "FIRMHAND_NEXT_ACCESS": access}
                with contextlib.closing(mlldlive.LiveMlld(argv, str(HERE), env, os.devnull)) as live:
                    result = self.drive(live, checkpoint)
                if result["status"] != "refresh":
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


def conversation(binary, directory):
    # Native forks copy the prefix byte-for-byte, including its original host session key.
    info = agent.read_json(directory / "session.json", {})
    key = info.get("history_session", directory.name)
    if not isinstance(key, str) or not SESSION_ID.fullmatch(key):
        raise Stop("Invalid history session key")
    return contextlib.closing(History(binary, directory, session=key))


def copy_images(source, target, urls):
    folder = source / imagefiles.DIRECTORY
    for url in set(urls):
        if not url.startswith(imagefiles.PREFIX):
            continue
        digest = url[len(imagefiles.PREFIX):]
        if not re.fullmatch("[a-f0-9]{64}", digest) or folder.is_symlink() or (folder / digest).is_symlink():
            raise Stop("Invalid image snapshot")
        (target / imagefiles.DIRECTORY).mkdir(exist_ok=True)
        shutil.copyfile(folder / digest, target / imagefiles.DIRECTORY / digest)


def fork_session(binary, source, turn):
    if agent.read_json(source / "session.json", {}).get("cwd") != str(Path.cwd()):
        raise Stop("Fork from the original working directory.")
    name = "branch-" + uuid.uuid4().hex
    temporary = source / ".llm" / "tapes" / name
    script = (HERE / "history.mld").read_text(encoding="utf-8")
    parent = agent.Agent(source)
    with contextlib.closing(parent), parent._session_lock(), conversation(binary, source) as tape:
        try:
            data = tape.replay(script, turn, branch=name)
            return save_branch(source, tape.session, temporary, data)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)


def save_branch(source, key, temporary, data):
    target = session.create(Path.cwd(), interactive=False, overrides={"provider": providers.RESPONSES})
    try:
        info = agent.read_json(target / "session.json", {})
        info.update(history_session=key, forked_from=source.name, fork_turn=data["turn"])
        title = agent.read_json(source / "session.json", {}).get("title")
        if isinstance(title, str) and title:
            suffix = " (branch)"
            info["title"] = session.clip_title(title.removesuffix(suffix), 80 - len(suffix)) + suffix
        agent.write_json(target / "session.json", info)
        for filename in ("config.json", "prompt.md"):
            shutil.copyfile(source / filename, target / filename)
        tapes = target / ".llm" / "tapes"
        tapes.mkdir(parents=True)
        temporary.rename(tapes / "history")
        branch = data["branch"]
        copy_images(source, target, branch["images"])
        with contextlib.closing(agent.Agent(target)) as child:
            # Workspace policy history is never rewound, even when conversation context is.
            meta = agent.read_json(source / ".state" / "meta.json", {})
            for field in ("mlld_session", "mlld_parent_session", "mlld_store"):
                if field in meta:
                    child.meta[field] = meta[field]
            session.fork_mlld(child.meta, source, target)
            child.meta.update(data["totals"], turn=data["turn"], tool_calls=branch["tool_calls"], status="idle",
                              cost_known=branch["cost_known"], cost_usd=round(branch["cost_usd"], 6))
            child.items = data["items"]
            child.save_transcript()
            child.save_meta()
        return target
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise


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


def read_steering():
    # A POSIX terminal in line mode becomes readable on Enter. A pipe holds future prompts, not live input.
    if os.name != "posix" or not sys.stdin.isatty():
        return []
    try:
        fd = sys.stdin.fileno()
    except OSError:
        return []
    messages = []
    while select.select([fd], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line:
            break
        if line.strip():
            messages.append(line.strip())
    return messages


def read_prompt(answer=None):
    if answer is not None:
        print(answer, flush=True)
    while True:
        if sys.stdin.isatty():
            print("> ", end="", file=sys.stderr, flush=True)
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return None
        if not line:
            return None
        if line.strip():
            return line.strip()


def main(argv=None, *, default_tui=False):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=not default_tui)
    mode.add_argument("-p", metavar="TASK")
    mode.add_argument("--chat", action="store_true", help="read one prompt per line until EOF")
    mode.add_argument("--tui", action="store_true", help="open the interactive terminal client (default for firmhand)")
    mode.add_argument("--check", action="store_true", help="check login and mlld availability offline")
    mode.add_argument("--sessions", action="store_true", help="list local sessions for this workspace offline")
    mode.add_argument("--fork", metavar="SESSION", help="branch a completed conversation without changing files")
    mode.add_argument("--history", metavar="SESSION", help="reconstruct working context from the local tape")
    parser.add_argument("--resume", metavar="SESSION", help="continue a session with -p, --chat or --tui")
    parser.add_argument("--allow-account-change", action="store_true",
                        help="allow --resume to send existing context to a different ChatGPT account")
    parser.add_argument("--turn", type=int, help="completed turn to reconstruct (default: latest)")
    args = parser.parse_args(argv)
    if default_tui and not any((args.chat, args.p is not None, args.check, args.sessions,
                                args.fork is not None, args.history is not None)):
        args.tui = True
    if args.tui and (os.name != "posix" or not sys.stdin.isatty() or not sys.stdout.isatty()):
        parser.error("--tui requires a POSIX terminal; use --chat for line input")
    if args.allow_account_change and args.resume is None:
        parser.error("--allow-account-change requires --resume")
    args.chat = args.chat or args.tui
    if args.resume is not None and not (args.chat or (args.p and args.p.strip())):
        parser.error("--resume requires --chat, --tui or a non-empty -p message")
    if args.turn is not None and (not (args.history or args.fork) or args.turn < 1):
        parser.error("--turn requires --history or --fork and a positive turn number")
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise Stop("mlld is not installed")
    if args.sessions:
        print(json.dumps(list_sessions(binary), indent=2))
        return 0
    if args.fork is not None:
        os.environ["FIRMHAND_HOME"] = str(Path.home() / ".firmhand-next")
        print(fork_session(binary, session_directory(args.fork), args.turn).name)
        return 0
    if args.history is not None:
        directory = session_directory(args.history)
        with conversation(binary, directory) as history:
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
    if args.tui:
        try:
            if __package__:
                from .spike_tui import Terminal
            else:
                from spike_tui import Terminal
        except ImportError as exc:
            raise Stop("The terminal client needs project dependencies. Run `uv sync` first.") from exc
        try:
            while True:
                # A fresh editor prevents prompt recall or queued steering from crossing sessions.
                with Terminal(lambda: list_sessions(binary), resuming=args.resume is not None) as screen:
                    rc = run_session(args, store, binary, screen)
                if not screen.switch:
                    return rc
                action, target = screen.switch
                args.allow_account_change = False
                if action == "fork":
                    # The previous worker must release its lock before the tape can be branched.
                    target = fork_session(binary, session_directory(screen.session_id), target).name
                args.resume = target
        except KeyboardInterrupt:
            return 130
    return run_session(args, store, binary, None)


def run_session(args, store, binary, screen):
    prompt = screen.prompt if screen else read_prompt
    cwd = Path.cwd()
    overrides = {"auth": "chatgpt", "provider": providers.RESPONSES, "api_base": auth.RESOURCE,
                 "mlld_bin": str(Path(binary).absolute()), "max_turns": 20, "mlld_box": "on",
                 "shell_environment_policy": {"inherit": "core"}}
    if args.resume is not None:
        directory = session_directory(args.resume)
        if screen:
            screen.session(directory)
    if args.resume is not None and screen:
        # Delay the first prompt until the locked tape has passed the normal resume checks.
        text = None
    else:
        text = prompt() if args.chat else args.p.strip()
        if text is None:
            return 0
    if args.resume is not None:
        worker = Spike(directory, store, followup=text, pins=overrides,
                       allow_account_change=args.allow_account_change)
        if screen:
            worker.resume_prompt = screen.resume_prompt
    else:
        directory = session.create(cwd, interactive=False, overrides=overrides)
        # Use the original prompt before adding project context or applying any future transcript edits.
        first = " ".join(text.splitlines()[0].split()) if text else ""
        session.set_title(directory, session.clip_title("".join(c for c in first if c.isprintable())))
        context = session.context_block(cwd, project=session.trust(cwd) is True)
        (directory / "task.md").write_text(context + text + "\n", encoding="utf-8")
        worker = Spike(directory, store)
        if screen:
            screen.session(directory)
    if not screen:
        print(f"Session: {directory.name}", file=sys.stderr)
    while True:
        if args.chat:
            worker.next_prompt = prompt
        if screen:
            # Direct stderr writes move the cursor behind the full-screen renderer’s back.
            worker.log_to_stderr = False
            worker.observer = screen.event
            worker.steering = screen.steering
        try:
            rc = worker.run()
            break
        except EndChat:
            return 0
        except KeyboardInterrupt:
            worker.notice("Interrupted. Check workspace files before continuing; scripts may have made changes.")
            # Never interpret the next line of a pipe as a decision to continue after an interrupt.
            if not (args.chat and sys.stdin.isatty() and worker.meta["turn"]):
                return 130
            if screen:
                screen.interrupted()
            text = prompt()
            if text is None:
                return 130
            # Reopen from tape, not from a possibly incomplete driver. Do not reuse an account override.
            worker.check_login()
            worker = Spike(directory, store, followup=text, pins=overrides)
    if screen and rc:
        raise Stop(worker.meta["finish_summary"])
    if rc or not args.chat:
        print(worker.meta["finish_summary"], file=sys.stderr if rc else sys.stdout)
    return rc


def console():
    args = sys.argv[1:]
    # Keep account management and other existing subcommands available on this branch.
    if args and (not args[0].startswith("-") or args[0] == "--version"):
        from firmhand.cli import main as command
        return command(args)
    return launch(args, default_tui=True)


def launch(args, *, default_tui=False):
    try:
        return main(args, default_tui=default_tui)
    except (Stop, HistoryError, agent.SessionBusy, auth.AuthError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    sys.exit(launch(sys.argv[1:]))
