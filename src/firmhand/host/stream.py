"""Streaming client adapter. Keep provider events, raw responses and mutable workspace history local."""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import ssl
import time
from urllib.parse import urlsplit

from firmhand.runtime import agent, auth, imagefiles, mlldlive, progress, providers

from . import AGENT_DIR, pinned_project, project
from .connection import Stop, endpoint, provider_project
from .exchange import DISPLAY, HOSTED, Exchange, HostedBatch, display_event, retry_event
from .history import History, HistoryError, redact_results
from .sessions import conversation, has_history, native_context, status_facts
from .stream_history import Recorder, restore
from .transfer import Destination
from .workspace import WorkspaceTools


def interpreter():
    binary = shutil.which(os.environ.get("FIRMHAND_MLLD_BIN") or "mlld")
    if not binary:
        raise HistoryError("mlld is not installed")
    return binary


def rejection_diagnostic(error):
    # Some gateways attach the entire request to an error. Match only wire diagnostics, not user input.
    try:
        envelope = json.loads(error.body)
    except ValueError:
        return error
    if isinstance(envelope, list) and envelope:
        envelope = envelope[0]
    if not isinstance(envelope, dict):
        return error
    inner = envelope.get("error", envelope)
    if isinstance(inner, str):
        return agent.ModelError(error.status, json.dumps({"error": inner}))
    fields = ("code", "type", "message", "detail", "error_description")
    diagnostic = {k: inner[k] for k in fields if isinstance(inner, dict) and isinstance(inner.get(k), str)}
    detail = envelope.get("detail")
    if isinstance(detail, str):
        diagnostic.setdefault("detail", detail)
    elif isinstance(detail, list):
        # Validation entries may include both a diagnostic and the rejected value.
        messages = [d["msg"] for d in detail if isinstance(d, dict) and isinstance(d.get("msg"), str)]
        diagnostic.setdefault("detail", " ".join(messages))
    return agent.ModelError(error.status, json.dumps({"error": diagnostic}))


def result_text(provider, item, key, withheld):
    # Only a single result for the pending slot can enter history, never extra content alongside a marker.
    match provider, item:
        case providers.RESPONSES, {"type": "function_call_output", "call_id": ref, "output": text} if len(item) == 3:
            pass
        case (providers.CHAT | providers.COPILOT), {
            "role": "tool", "tool_call_id": ref, "content": text
        } if len(item) == 3:
            pass
        case providers.ANTHROPIC, {"role": "user", "content": [block]} if len(item) == 2:
            match block:
                case {"type": "tool_result", "tool_use_id": ref, "content": text} if len(block) == 3:
                    pass
                case _:
                    raise HistoryError("Invalid streamed tool outcome")
        case _:
            raise HistoryError("Invalid streamed tool outcome")
    if ref != key or not isinstance(text, str) or (key in withheld and text != "[withheld: secret]"):
        raise HistoryError("Invalid streamed tool outcome")
    return text


class StreamingClient(agent.StreamHost):
    def __init__(self, root=agent.H):
        super().__init__(root)
        self.destination = Destination()
        self.prompt_tail = []
        self.sdk_display = None
        self.cache_plan = None
        self.withheld = set()
        self.rollback = None
        self.offline_notice = None

        info = agent.read_json(self.h / "session.json", {})
        self.history_key = info.get("history_session", self.h.name) if info.get("id") == self.h.name else None
        self.last_account = self.recovery = None
        self.committed_sha = None
        self.recorded_length = None

    @contextlib.contextmanager
    def _session_lock(self):
        with super()._session_lock():
            before = self.transcript_sha
            self.submission_account = None
            try:
                yield
            except (agent.Cancelled, KeyboardInterrupt):
                self.save_revision(before)
                raise
            else:
                self.save_revision(before)

    def save_revision(self, previous):
        # A rewind, shared shell result, cancelled draft or failed edit can change the working copy
        # without a provider completion. The writer is closed here but the session lock is still held.
        if not self.history_key or not self.transcript_sha:
            return
        if not self.meta["turn"] or self.meta.get("transcript_sha") != self.transcript_sha:
            return
        # Never bind a local edit to a destination merely proposed by a preflight or cancelled prompt.
        account = self.submission_account or self.last_account
        if account == self.last_account and self.transcript_sha in (previous, self.committed_sha):
            return
        with pinned_project(AGENT_DIR), conversation(interpreter(), self.h) as history:
            Recorder(self, history, account).revise()

    def redact(self, items):
        return redact_results(items, self.withheld)

    def _cache_keepalive(self):
        plan = self.cache_plan
        if not plan or not self._last_wire:
            return None
        # No budgets or request bodies enter the workspace. Its wait hook owns the deadline and cancellation.
        remaining = plan["cap"]
        rates = self.pricing()
        cfg = dict(rates=rates, long_above=int(rates.get("long_above") or agent.LONG_CONTEXT_ABOVE))
        counters = ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens",
                    "cache_keepalives", "cache_keepalive_cost_usd")

        def tick(done, deadline):
            nonlocal remaining
            age = time.monotonic() - self._cache_t0
            if (not self._last_wire or not remaining or self._cancel.is_set()
                    or not plan["interval"] <= age < plan["expires"]):
                return
            remaining -= 1
            totals = {k: self.meta.get(k, 0) for k in counters}
            bill = dict(usage=dict(totals=totals, cost=0), balance=dict(cost_usd=self.meta["cost_usd"]))
            facts = dict(cfg=cfg, plan=plan, bill=bill)

            def read(token, wire, tracker):
                if self.native_http:
                    return self.native_http(token, None, cache=facts, prefix=wire, done=done, deadline=deadline)
                try:
                    usage = self.provider.keepalive(self, token, wire, tracker)
                    result = {"tokens": self.token_counts(usage)}
                except Exception as exc:  # SDK failures may include the original request; only pass the status.
                    result = {"status": getattr(exc, "status_code", None)}
                with self.private_planner() as planner:
                    return planner.pure("keepalive.mld", "cacheReceipt", **facts, result=result)

            try:
                result = self._read_cache(done, deadline, read)
            except (RuntimeError, OSError):
                result = None
            if not result or not result[0]:
                self._last_wire = None
                if result:
                    self.journal("cache_keepalive", ok=False, status=result[1])
                return
            receipt = result[0]
            if receipt["stop"]:
                self._last_wire = None
            self._keepalive_off = receipt["off"]
            if receipt["entry"]["ok"]:
                for field in counters:
                    self.meta[field] = receipt["usage"]["totals"][field]
                self.meta["cost_usd"] = receipt["balance"]["cost_usd"]
            self.journal(**receipt["entry"])

        return tick

    def append_prompt(self, text, images):
        super().append_prompt(text, images)
        self.prompt_tail.append(True)

    def append_note(self, text):
        before = len(self.items)
        super().append_note(text)
        if self.prompt_tail and len(self.items) > before:
            self.prompt_tail.append(False)

    def discard_prompts(self):
        # Prefix repairs can move the pending inputs, and Chat notes are themselves user rows. Track the
        # appended suffix, never match by text or role: an identical earlier prompt may already be accepted.
        if not self.prompt_tail:
            return
        copies = [self.items]
        if self.edited_pending and self.rollback is not None:
            copies.append(self.rollback)
        slots = [i - len(self.prompt_tail) for i, prompt in enumerate(self.prompt_tail) if prompt]
        for rows in copies:
            if len(rows) < len(self.prompt_tail) or any(rows[i].get("role") != "user" for i in slots):
                raise HistoryError("Invalid pending prompt boundary")
        for rows in copies:
            for i in slots:
                del rows[i]
        self.rollback_at = len(self.items)
        self.prompt_tail.clear()
        self.save_transcript()
        self.journal("unaccepted", count=len(slots))
        self.save_meta()

    def before_submit(self):
        if not self.destination.prepared:
            self.destination.authorize(self, None)
        self.destination.commit(self)
        self.submission_account = self.destination.history

    def credentials(self, force_refresh=False):
        if self.cfg.get("auth") == "google":
            current = auth.google_token(force_refresh, bind_source=True), "google"
        else:
            current = super().credentials(force_refresh)
        self.destination.check(self, current)
        return current

    def switch_api(self, model, provider, **settings):
        # Like a shared shell result, the new view must survive a restart before the next request.
        try:
            with self._session_lock():
                self.sync()
                self._switch_view(model, provider, settings)
        except (agent.SessionBusy, HistoryError) as exc:
            raise ValueError(str(exc)) from None

    def _switch_view(self, model, provider, settings):
        self.load_transcript_if_edited(when="between turns")
        old = self.provider.name
        with self.private_planner() as planner:
            items = planner.pure("session-view.mld", "convertView", src=old, dst=provider,
                                 items=self.redact(imagefiles.capture(self)))
        if not isinstance(items, list) or not all(isinstance(row, dict) for row in items):
            raise ValueError(f"a session cannot move from {old} to {provider}; start a new one with /new")
        before, previous = len(self.items), self.cfg.get("model")
        self.items = items
        self.cfg.update(model=model, provider=provider, **settings)
        if hasattr(self.provider, "close"):
            self.provider.close()
        self.provider = providers.get(provider)
        self.load_prompt()                               # the image note names the new format
        self.request_ends = []
        self._last_wire, self._keepalive_off = None, False
        self.edited_pending = False
        if before or self.saved_len:
            self.notes.append(f"[harness] the person switched the model from {previous} to {model}. "
                              f"{self.h / 'transcript.json'} was converted to the "
                              f"{providers.FORMAT_NAMES.get(provider, provider)} API format; earlier reasoning could "
                              f"not be carried over.")
            self.journal("api_switch", model=model, before=old, after=provider, items_before=before,
                         items_after=len(items))
            self.save_transcript()
            self.save_meta()

    def transfer_context(self):
        with self.private_planner() as edits:
            plan = edits.pure("resume.mld", "resumePlan", selection=None, current={}, requested=None,
                              transfer=True, unfinished=False, saved=self.edited_pending)
        if plan["edit"]["rollback"] != "clear":
            raise HistoryError("Cannot transfer transcript fallback")
        self.rollback = self._last_wire = self.recorded_length = None
        self.edited_pending = False
        self.save_transcript()

    def context(self, cwd, **options):
        with pinned_project(AGENT_DIR):
            return native_context(interpreter(), cwd, **options)

    def restore_transcript(self, raw):
        self.committed_sha = self.transcript_sha = self.meta.get("transcript_sha", "")
        self.recorded_length = self.rollback = self.offline_notice = None
        if self.history_key and has_history(self.h):
            if not self.state_loaded:
                self.load_config()
            with pinned_project(AGENT_DIR):
                return restore(self, interpreter(), raw)
        keys = self.meta.get("stream_withheld") or []
        if not isinstance(keys, list) or not all(isinstance(key, str) for key in keys):
            raise HistoryError("Invalid protected tool IDs")
        self.withheld.update(keys)
        expected = self.meta.get("transcript_sha")
        self.offline_notice = None
        changed = raw is not None and bool(expected) and agent.sha(raw) != expected
        self.rollback = None
        if changed or self.edited_pending:
            path = self.state_dir / "transcript.last_good.json"
            saved = agent.read_json(path, {})
            previous = saved.get("items") if isinstance(saved, dict) else None
            if previous is not None:
                if not isinstance(previous, list) or not all(isinstance(i, dict) for i in previous):
                    raise HistoryError("Invalid streaming transcript fallback")
                previous = redact_results(previous, self.withheld)
            if self.edited_pending:
                self.rollback = previous
        if changed:
            # Merge the very bytes we checked before startup repairs can promote an edit to last good.
            if previous is None:
                raise HistoryError("Missing streaming transcript fallback")
            self.items = list(previous)
            self.saved_len = self.rollback_at = len(previous)
            self.saved_bytes = path.stat().st_size
            self.transcript_sha = expected
            self.load_transcript_if_edited(when="between turns", raw=raw)
            # A branch may change both item counts before this notice reaches the provider.
            self.offline_notice = self.notes.pop()
        else:
            super().restore_transcript(raw)
            self.items = redact_results(self.items, self.withheld)
            self.rollback_at = self.saved_len

    def flush_notes(self):
        if self.offline_notice:
            self.notes.insert(0, self.offline_notice)
            self.offline_notice = None
        super().flush_notes()

    def save_transcript(self, good=True):
        if self.offline_notice:
            # A startup pair repair or context-only save can precede the first submission by another restart.
            self.flush_notes()
        if self.withheld:
            self.meta["stream_withheld"] = sorted(self.withheld)
            self.items = redact_results(self.items, self.withheld)
        if self.history_key:
            self.meta["transcript_view"] = self.provider.name
            self.meta.pop("draft_prefix", None)
            self.meta.pop("draft_turn", None)
        super().save_transcript(good)
        if not self.edited_pending:
            self.rollback = None
        elif self.rollback is not None:
            # Extend only with items appended after the merge, once image paths have been frozen.
            self.rollback.extend(self.items[self.rollback_at:])
            self.rollback_at = self.saved_len
            agent.write_json(self.state_dir / "transcript.last_good.json", {"items": self.rollback})
            self.save_meta()

    def start_stream(self, progress):
        super().start_stream(progress)
        # Queued follow-ups normally stay in memory until the provider accepts the request.
        if self.edited_pending and self.rollback is not None and len(self.items) > self.rollback_at:
            self.save_transcript()

    @contextlib.contextmanager
    def private_planner(self):
        # The streaming interpreter may be waiting for this very callback. Use a private no-effects
        # planner over the same pinned modules, and never send the fallback through the exchange.
        pin = pinned_project(AGENT_DIR) if project() == AGENT_DIR else contextlib.nullcontext()
        with pin, contextlib.closing(History(interpreter(), project())) as edits:
            edits.withheld = self.withheld
            yield edits

    def request_inputs(self, kind):
        # Only the visible history goes to the provider process, never the rollback copy.
        cfg = self.cfg
        limit = cfg.get("max_output_tokens")
        options = dict(model=str(cfg.get("model") or ""), accounts=cfg.get("accounts"), user=self.user,
                       prompt=self.prompt, session=self.meta["session_id"],
                       provider=None if kind == "chatgpt" else self.provider.name,
                       provider_history=True, stream=bool(cfg.get("stream", True)),
                       prompt_cache_key=bool(cfg.get("prompt_cache_key", True)), service_tier=cfg.get("service_tier"),
                       reasoning_effort=cfg.get("reasoning_effort") or "medium",
                       reasoning_summary=cfg.get("reasoning_summary") or None,
                       parallel_tool_calls=bool(cfg.get("parallel_tool_calls", True)),
                       max_output_tokens=int(limit) if limit and kind != "chatgpt" else None)
        items = imagefiles.outgoing(self, self.provider.name)
        if self.provider.name == providers.CHAT:
            providers.validate_chat_extra(cfg.get("request_extra"))
            options.update(hostname=urlsplit(cfg["api_base"]).hostname or "", effort=cfg.get("reasoning_effort"),
                           request_extra=cfg.get("request_extra"), send_reasoning=cfg.get("send_reasoning", "auto"),
                           no_options=getattr(self, "_no_stream_options", False))
        elif self.provider.name == providers.ANTHROPIC:
            options.update(request_ends=self.request_ends)
            items = self.provider.materialize_images(items, cfg.get("workdir") or "/app")
        elif self.provider.name == providers.COPILOT:
            options = dict(model=cfg["model"], prompt=self.prompt, user=self.user, provider_history=True,
                           effort=cfg.get("reasoning_effort"))
        return options, items

    def provider_request(self, kind):
        # SDKs and WebSocket steering still need a body for their own transport.
        options, items = self.request_inputs(kind)
        module, function = {
            providers.RESPONSES: ("providers/openai.mld", "body"),
            providers.CHAT: ("providers/chat.mld", "chatBody"),
            providers.ANTHROPIC: ("providers/anthropic.mld", "streamRequest"),
            providers.COPILOT: ("providers/copilot.mld", "sdkBody"),
        }[self.provider.name]
        with self.private_planner() as planner:
            planner.on_wait = lambda *_: self._check_cancel()
            body = planner.pure(module, function, cfg=options, items=items)
        self._check_cancel()
        points = None
        if self.provider.name == providers.ANTHROPIC:
            points, body = body["points"], body["body"]
        self.check_request(body)
        return body, points

    def check_request(self, body):
        model = self.cfg["model"]
        if self.provider.name == providers.COPILOT:
            if body is None:
                raise providers.HTTPStatusError(400, "Invalid Copilot transcript; check tool calls and inline images.")
        else:
            model = providers.deployment(model, self.cfg.get("accounts"))
        if not isinstance(body, dict) or body.get("model") != model:
            raise HistoryError("Invalid provider request destination")

    def prepare(self):
        super().prepare()
        if self.provider.name == providers.COPILOT:
            self.restore_sdk_window()

    def restore_sdk_window(self):
        self.sdk_display = None
        sample = self.meta.get("copilot_window")
        if isinstance(sample, dict):
            with self.private_planner() as planner:
                self.apply_sdk_window(planner, sample)

    def apply_sdk_window(self, planner, sample):
        plan = planner.pure("providers/copilot.mld", "streamWindow", model=self.cfg["model"],
                            displayed=self.cfg.get("context_window"), previous=self.sdk_display, sample=sample)
        if plan is not None:
            self.sdk_display = plan
            self.cfg["context_window"] = int(plan["limit"])
            self.meta["copilot_window"] = sample

    def sdk_reply(self, result):
        with self.private_planner() as planner:
            planner.on_wait = lambda *_: self._check_cancel()
            reply = planner.pure("providers/copilot.mld", "sdkStreamReply", result=result)
            limit = result.get("_provider_context_window")
            if limit is not None and reply.get("status") in ("completed", "incomplete"):
                self.apply_sdk_window(planner, dict(model=result.get("model"), limit=limit))
        self._check_cancel()
        if reply.get("status") == "interrupted":
            raise providers.StreamInterrupted("Copilot ended before a complete reply")
        if reply.get("status") not in ("completed", "incomplete"):
            raise providers.HTTPStatusError(400, "Copilot ended the request without an assistant response.")
        if "context" in reply:
            reply["_provider_context_tokens"] = int(reply.pop("context"))
        return reply

    def context_prefix(self, matches, recorded, occurrence):
        def rows(items):
            return dict(length=len(items), matches=matches(items))

        if self.edited_pending and self.rollback is None:
            raise HistoryError("Missing streaming transcript fallback")
        fallback = rows(self.rollback) if self.rollback is not None else None
        with self.private_planner() as edits:
            plan = edits.pure("edits.mld", "cutContext", working=rows(self.items), fallback=fallback,
                              recorded=recorded, occurrence=occurrence, offline=bool(self.offline_notice))
        if plan is None:
            return None
        if not isinstance(plan, dict):
            raise HistoryError("Invalid streaming context boundary")
        cut, before, note = plan.get("cut"), plan.get("rollback"), plan.get("notice")
        if (type(cut) is not int or not 0 <= cut <= len(self.items)
                or (before is not None and (self.rollback is None or type(before) is not int
                                            or not 0 <= before <= len(self.rollback)))
                or (before is None and cut and fallback is not None)
                or (note is not None and not isinstance(note, str))):
            raise HistoryError("Invalid streaming context boundary")
        return self.items[:cut], self.rollback[:before] if before is not None else None, note

    def seed_branch(self, directory, title, prefix):
        # The browser cuts the current editing view, not necessarily an existing turn on the tape.
        # Preserve the verified lineage but never copy events beyond the selected boundary.
        source = dict(id=self.h.name, title=title)
        with self.private_planner() as planner:
            branch = planner.pure("titles.mld", "branchInfo", session=self.history_key or directory.name,
                                  source=source, turn=self.meta["turn"])
        path = directory / "session.json"
        agent.write_json(path, {**agent.read_json(path, {}), **branch})
        with contextlib.closing(StreamingClient(directory)) as child:
            child.log_to_stderr = False
            child.start()
            child.last_account = self.last_account
            child.withheld.update(self.withheld)
            child.save_prefix(*prefix)

    def save_prefix(self, items, rollback, notice):
        with self._session_lock():
            disk = agent.read_json(self.state_dir / "meta.json", {})
            if disk and disk.get("transcript_sha") != self.meta.get("transcript_sha"):
                raise HistoryError("The session changed before rewind")
            self.recorded_length = None
            self.items, self.rollback, self.offline_notice = items, rollback, notice
            self.edited_pending = rollback is not None
            self.rollback_at = len(items)
            self.save_transcript()
            self.save_meta()

    def strip_rejected(self, kind):
        with self.private_planner() as edits:
            rows = edits.pure("response.mld", "repairRows", provider=self.provider.name, kind=kind,
                              items=edits.redact(self.items), marker=providers.IMAGE_REMOVED)
        if rows is None or rows == self.items:
            return False
        if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
                or len(rows) > len(self.items) or (kind == "images" and len(rows) != len(self.items))):
            raise HistoryError("Invalid streaming repair")
        if self.edited_pending and self.rollback is not None:
            self.rollback_at -= len(self.items) - len(rows)
        self.items = rows
        return True

    def repair_tool_pairs(self):
        def pair(items, text):
            if not items:
                return 0
            with self.private_planner() as edits:
                before = len(items)
                count = edits.pair_calls(items, text, self.provider.name)
                if self.edited_pending and self.rollback is not None:
                    # Insertions in the working prefix are not new submissions to the fallback.
                    self.rollback_at += len(items) - before
                return count

        return super().repair_tool_pairs(pair)

    def load_transcript_if_edited(self, when="before the call", *, raw=None):
        def merge(before, items, tail, tokens, when):
            self.recorded_length = None
            with self.private_planner() as edits:
                if self.history_key and not self.meta.get("transcript_view"):
                    provider = self.cfg["provider"]
                    items = edits.pure("session-view.mld", "projectContext", provider=provider,
                                       items=self.redact(items), rollback=None)["items"]
                fallback = self.edited_pending and self.rollback is not None
                state = dict(edited=self.edited_pending, pending=False, fallback=fallback)
                edited, plan = edits.merge_edit(before, items, tail, tokens, when, state=state, transfer=False)
                action = plan["edit"]["rollback"]
                if action == "capture":
                    self.rollback = edits.redact(self.items)
                elif action != "keep" or not fallback:
                    raise HistoryError("Invalid streaming edit fallback")
                self.rollback_at = len(plan["items"])
                return edited, plan

        super().load_transcript_if_edited(when, merge=merge, raw=raw)

    def run(self):
        # Bind the destination while the new session is still empty, before run_task seeds task.md.
        preflight_error = False

        def start():
            nonlocal preflight_error
            resumed = self.start()
            try:
                self.before_submit()
            except (auth.NeedLogin, providers.RequestConfigError) as exc:
                if resumed:
                    raise
                # Do not seed a task or contact a provider after a failed preflight.
                self.finish("error", str(exc))
                preflight_error = True
                raise
            return resumed

        def turn():
            status, reply = self.run_turn()
            return ("done" if status == "replied" else status), reply

        try:
            return self.run_task(start, turn)
        except (auth.NeedLogin, providers.RequestConfigError):
            if not preflight_error:
                raise
            return 1

    def run_turn(self, interactive=False):
        if not self.destination.tag:
            self.before_submit()
        with pinned_project(AGENT_DIR), contextlib.closing(History(interpreter(), project())) as planner:
            planner.withheld = self.withheld
            try:
                turn = StreamTurn(self, planner)
                if self.history_key:
                    with conversation(interpreter(), self.h) as tape:
                        turn.recorder = Recorder(self, tape, self.destination.history)
                        return turn.run()
                return turn.run()
            finally:
                self.prompt_tail.clear()


class StreamTurn(WorkspaceTools):
    def __init__(self, host, planner):
        self.host = host
        self.planner = planner
        self.recorder = None
        self.phase = "stream"
        self.failure = None
        self.serial = 0
        self.chain = None
        self.steers = []
        self.results_at = None
        self.progress = progress.Reminder() if host.cfg.get("progress_updates") is True else None

    def read_ws(self, chain):
        self.chain = None
        try:
            response, self.steers = next(chain)
        except StopIteration:
            raise providers.StreamInterrupted("Missing WebSocket continuation") from None
        if self.steers:
            self.chain = chain
        else:
            chain.close()
        return response

    def native_http(self, key, kind, *, traced=None, cache=None, prefix=None, done=None, deadline=None):
        host = self.host
        provider = host.provider.name
        base = str(host.cfg.get("api_base") or host.provider.api_base).rstrip("/")
        try:
            target = endpoint(base)
        except (ValueError, Stop) as exc:
            raise agent.ModelError(0, "Invalid provider endpoint.") from exc
        # Keep the credential out of the planner, workspace and all live RPCs, including on refresh.
        env = {"HOME": os.environ["HOME"], "PATH": os.environ["PATH"]}
        if key:
            env["FIRMHAND_NEXT_ACCESS"] = key
        if cache:
            host.check_request(prefix)
            cfg, items = dict(provider=provider), None
        else:
            cfg, items = host.request_inputs(kind)
        cfg.update(base=base, keyed=bool(key), user_agent=host.user_agent,
                   keep_reasoning_items=bool(host.cfg.get("keep_reasoning_items", True)),
                   stream_idle_timeout_ms=round(1000 * providers.response_timeout(host)),
                   cache_keepalive_s=0 if host._keepalive_off else host.cfg.get("cache_keepalive_s"))
        payload = dict(provider=provider, cfg=cfg, items=items, cache=cache, prefix=prefix)
        sent = None

        def sending(_, wire):
            nonlocal sent
            record = json.loads(wire)
            body = record["body"]
            host.check_request(body)
            retry = record.get("no_options") is True
            if cache or (sent is not None and (provider != providers.CHAT or not retry or host._no_stream_options)):
                raise HistoryError("Unexpected provider request")
            if provider == providers.CHAT:
                host._no_stream_options = retry
            if traced is not None:
                if body != traced:
                    raise HistoryError("WebSocket fallback request changed")
            elif provider == providers.ANTHROPIC:
                host.sending(body, "messages", record["points"])
            else:
                host.sending(body, "messages" if provider == providers.CHAT else "input")
            sent = time.monotonic()
            return True

        # mlld enforces the byte-idle limit. Pings can keep that socket alive without advancing the reply.
        limit = providers.stall_timeout(host)
        last = None

        def check(*_):
            host._check_cancel()
            if cache and (done.is_set() or time.monotonic() >= deadline):
                raise TimeoutError("Tool finished during cache refresh")
            if last is not None and time.monotonic() - last > limit:
                raise providers.StreamStalled(f"only keep-alives and no reply data for {limit:g} s")

        def receive(write):
            nonlocal last
            _, event, data = display_event(write)
            last = time.monotonic()
            host._response_started = True
            if event != "activity":
                host._on_stream(event, data)

        with provider_project(project(), *target) as root:
            with contextlib.closing(mlldlive.LiveMlld(self.planner.live.argv, str(root), env, os.devnull)) as live:
                check()
                if cache:
                    entry = root / "hosted-refresh.mld"
                    req = live.request("execute", filepath=str(entry), payload=payload, tape=False)
                    frame = req.wait(float("inf"), on_wait=check)
                else:
                    exchange = Exchange(live, DISPLAY, sending, check, HistoryError)
                    frame = exchange.execute(payload, state={}, write=receive)
        host._check_cancel()
        if "error" in frame:
            raise HistoryError("Provider request failed in mlld")
        result = json.loads(frame["result"]["output"])
        if cache:
            return result
        if sent is None:
            raise HistoryError("Missing provider request acknowledgement")
        # A gateway may quote its incoming headers in an error. Never pass the credential into call tracing.
        if result.get("http") and key and key in str(result["body"]):
            result["body"] = "Provider rejected the request (details withheld)."
        reply = self.provider_result(result)
        # Never read a plan from the provider's extensible reply object.
        self.native_plan = result.get("plan")
        if not isinstance(self.native_plan, dict):
            raise HistoryError("Missing native response plan")
        if provider == providers.ANTHROPIC:
            host._cache_t0 = sent
            host.request_ends = result["ends"]
            host._last_wire = result.get("prefix")
        return reply

    def provider_result(self, result):
        after = result.get("after")
        if result.get("http"):
            error = result["body"]
            detail = error if isinstance(error, str) else json.dumps(error)
            raise providers.HTTPStatusError(int(result["http"]), detail, after)
        reply = result["reply"]
        if reply.get("status") in ("completed", "incomplete"):
            return reply
        if reply.get("status") == "interrupted":
            raise providers.StreamInterrupted("the stream ended before a complete reply")
        if reply.get("status") == "network":
            if reply.get("refused"):
                raise ConnectionRefusedError("connection refused")
            raise TimeoutError("provider connection failed")
        if reply.get("category") == "provider":
            code = reply.get("code")
            error = json.dumps({"error": {"code": code, "message": code or "provider stream failed"}})
            failure = providers.StreamFailure(code, error, reply.get("after", after))
            failure.repair = reply.get("repair")
            raise failure
        raise agent.ModelError(0, "Provider HTTP transport failed.")

    def failed_attempt(self, exc):
        # Provider bodies and connection diagnostics stay with the client; only fixed facts enter the planner.
        host = self.host
        host._check_cancel()
        self.phase = "failed"
        self.serial += 1
        self.detail = ""
        self.status = None
        self.error = exc.with_traceback(None)
        facts = {}
        if isinstance(exc, (providers.HTTPStatusError, providers.StreamFailure)):
            http = isinstance(exc, providers.HTTPStatusError)
            status = exc.status if http else (429 if exc.code == agent.USAGE_LIMIT_CODE else 200)
            self.status = status
            self.error = agent.ModelError(status, exc.body)
            code = self.error.code if http else exc.code or self.error.code
            self.reason = f"HTTP {status}" if http else f"the stream failed ({code})"
            self.detail = agent.error_detail(exc.body)
            codes = providers.CATALOG["provider_codes"]
            known = isinstance(code, str) and any(code in group for group in codes.values())
            facts.update(kind="http" if http else "provider", http=status, after=exc.retry_after,
                         code=code if known else None,
                         refreshable=bool(self.credentials and self.credentials[1] in ("chatgpt", "google")))
        elif isinstance(exc, auth.AuthError):
            self.reason = f"sign-in refresh: {exc}"
            facts.update(kind="auth")
        elif isinstance(exc, json.JSONDecodeError):
            self.status = 200
            self.error = agent.ModelError(200, f"the API returned a response that could not be parsed ({exc})")
            self.reason = "the response could not be read"
            facts.update(kind="unreadable")
        elif isinstance(exc, agent.ModelError):
            facts.update(kind="model")
        else:
            if not isinstance(exc, providers.StreamInterrupted):
                if not agent.network_error(exc):
                    raise exc
                if isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError):
                    return self.failed_attempt(agent.ModelError(0, agent._connection_problem(exc)))
                if host._response_started:
                    self.error = providers.StreamInterrupted(agent._connection_problem(exc))
            self.reason = agent._connection_problem(self.error)
            if isinstance(self.error, providers.StreamInterrupted):
                self.detail = str(self.error)
                facts.update(kind="interrupted")
            else:
                facts.update(kind="network", local=agent.refused_here(exc, host.cfg.get("api_base")),
                             disconnected=agent.connection_failure(exc))
        if isinstance(self.error, agent.ModelError):
            facts.update(host.rejection_facts(rejection_diagnostic(self.error)))
            repair = getattr(exc, "repair", None)
            if isinstance(repair, dict):
                # Native SSE discards the original error after classifying it in the provider interpreter.
                facts["edit"] |= host.edited_pending and repair.get("edit") is True
                facts["image"] |= repair.get("images") is True
        facts["websocket"] = getattr(host, "_last_transport", None) == "websocket" and not host._ws_off
        self.facts = facts
        return {"failure": facts, "serial": self.serial}

    def retry(self, action):
        host = self.host
        event = retry_event(action, host.pending_turn, HistoryError)
        layer = action["layer"]
        fallback = layer == "fallback" or action.get("fallback") is True
        if self.facts.get("kind") == "model" or (layer == "request" and not self.credentials):
            raise HistoryError("Unexpected streaming retry")
        if fallback and not self.facts["websocket"]:
            raise HistoryError("Unexpected transport fallback")
        if layer == "refresh":
            if self.refreshed or self.facts.get("http") != 401 or not self.facts.get("refreshable"):
                raise HistoryError("Unexpected credential refresh")
            self.refreshed = self.force_refresh = True
        elif event:
            host.wait_retry(event["wait_s"], self.reason, event["attempt"] - 1, self.status, self.detail,
                            layer=layer, max_retries=event["max_retries"])
        if fallback:
            host.fallback_http(self.detail or self.reason)
        host._check_cancel()
        self.phase = "resume"
        self.reuse = layer == "request"
        return dict(turn=host.pending_turn, serial=self.serial, layer=layer, attempt=action.get("attempt"))

    def recover(self, action):
        host = self.host
        status, repairs = action.get("status"), action.get("repairs")
        if (status not in ("error", "stopped_usage_limit", "context_full") or not isinstance(repairs, list)
                or any(kind not in ("edit", "pairs", "images", "reasoning") for kind in repairs)):
            raise HistoryError("Invalid streaming recovery")
        self.credentials = None
        if isinstance(self.error, agent.ModelError):
            error = self.error
            error.retried_s = host._retry_waited
        else:
            error = host._gave_up(self.error, local=self.facts.get("local", False))
        notes = action.get("notes", {})
        if not isinstance(notes, dict):
            raise HistoryError("Invalid streaming recovery notes")
        for kind in repairs:
            note = notes.get(kind)
            if note is not None and (not isinstance(note, str) or not note.startswith("[harness] ")):
                raise HistoryError("Invalid streaming recovery note")
            if host.apply_stream_repair(kind, error, note):
                host.recorded_length = None
                self.phase = "resume"
                self.reuse = None
                return {"serial": self.serial, "repaired": kind}
        self.failure = host.stream_failure(status, error)
        return {"serial": self.serial, "failed": True}

    def attempt(self, reuse=False):
        host = self.host
        self.native_plan = None
        if self.chain is None and not reuse:
            self.credentials = None
            try:
                self.credentials = host.credentials(self.force_refresh)
            except auth.NeedLogin as exc:
                self.failure = "error", str(exc)
                return {"failed": True}
            except auth.AuthError as exc:
                return self.failed_attempt(exc)
            self.force_refresh = False
            host.meta["auth"] = self.credentials[1]
        host._check_cancel()
        try:
            if self.chain is not None:
                # This response is already in flight. Keep the socket's transport and cancellation state.
                self.response = host._receive_once(lambda: self.read_ws(self.chain))
            else:
                self.response = host._send_once(*self.credentials)
        except (agent.ModelError, providers.HTTPStatusError, providers.StreamFailure, providers.StreamInterrupted,
                json.JSONDecodeError, *agent.NETWORK_ERRORS) as exc:
            return self.failed_attempt(exc)
        self.credentials = None
        self.phase = "received"
        prefix = dict(recorded=host.recorded_length, rows=len(host.items), slots=len(host.prompt_tail),
                      prompts=sum(host.prompt_tail))
        receipt = dict(turn=host.pending_turn, billing=self.billing_facts(), prefix=prefix)
        if host.refusal_details(self.response) is not None:
            self.calls = []
            self.disposition = "refused"
            return dict(receipt, refused=True)
        incomplete = self.response.get("status") == "incomplete"
        plan = self.native_plan
        if plan is None:
            # SDK and WebSocket replies arrive without a native HTTP envelope.
            with host.private_planner() as planner:
                planner.on_wait = lambda *_: host._check_cancel()
                plan = planner.pure("response.mld", "streamDigest", provider=host.provider.name,
                                    output=self.response.get("output"), stop=self.response.get("stop_reason"),
                                    keep=bool(host.cfg.get("keep_reasoning_items", True)), incomplete=incomplete,
                                    steers=self.steers)
        if plan["disposition"] == "refused":
            raise HistoryError("Unexpected refusal during replay planning")
        self.output = plan["items"]
        self.items, self.calls, self.text = plan.get("view", self.output), plan["calls"], plan["answer"]
        self.notices, self.disposition = plan["notes"], plan["disposition"]
        if plan.get("cut_prefix"):
            self.notices.append(plan["cut_prefix"] + json.dumps(self.response.get("incomplete_details")))
        self.stopped = plan["stopped"]
        return dict(receipt, calls=self.calls, disposition=self.disposition)

    def billing_facts(self):
        # Only numeric measurements cross this boundary, not provider extensions or refused content.
        host, resp = self.host, self.response
        usage = resp.get("usage") or {}
        self.tokens = host.token_counts(usage)
        previous = {k: host.meta.get(k, 0) for k in (*self.tokens, "model_calls")}
        balance = {k: host.meta[k] for k in ("cost_usd", "cost_known", "model_latency_s")}
        cost = usage.get("cost_usd")
        context = resp.get("_provider_context_tokens")
        return dict(previous=previous, balance=balance, tokens=self.tokens, _latency_s=resp["_latency_s"],
                    usage={"cost_usd": cost if type(cost) in (int, float) else None},
                    context=context if type(context) is int and context > 0 else None)

    def charge(self, action):
        host, resp = self.host, self.response
        totals, balance = action.get("totals"), action.get("balance")

        def number(value):
            return type(value) in (int, float) and math.isfinite(value)

        if (not number(action.get("turn")) or action["turn"] != host.pending_turn
                or not isinstance(totals, dict) or set(totals) != {*self.tokens, "model_calls", "last_context_tokens"}
                or not all(number(n) and n % 1 == 0 for n in totals.values())
                or totals["model_calls"] != host.meta["model_calls"] + 1
                or not isinstance(balance, dict) or set(balance) != {"cost_usd", "cost_known", "model_latency_s"}
                or not number(balance["cost_usd"]) or type(balance["cost_known"]) is not bool
                or not number(balance["model_latency_s"]) or not number(action.get("latency"))
                or "cost" not in action or (action["cost"] is not None and not number(action["cost"]))):
            raise HistoryError("Invalid streaming charge")
        host.meta["turn"], host.pending_turn = host.pending_turn, None
        host.begin_response()
        host.meta.update({k: int(v) for k, v in totals.items()})
        host.meta.update(balance)
        host.context_est = None
        host.journal("model_call", request=host._req, model=resp.get("model"), request_model=str(host.cfg.get("model")),
                     status=resp.get("status"), **self.tokens, cost_usd=action["cost"], latency_s=action["latency"],
                     incomplete=resp.get("incomplete_details"))

    def execute_tool(self, args, number):
        return self.run_script(self.planner, self.calls[number - 1]["call_id"], args, number, self.seconds,
                               history=self.recorder.history if self.recorder else None)

    def tool_exchange(self, name, action):
        host = self.host
        call = self.calls[action["number"] - 1]
        key = call["call_id"]
        if name == "save_result":
            item = action.get("item")
            output = result_text(host.provider.name, item, key, self.planner.withheld)
            if self.recorder:
                plan = action.get("plan")
                if (not isinstance(plan, dict) or not isinstance(plan.get("item"), dict)
                        or plan["item"].get("output") != output):
                    raise HistoryError("Invalid streamed tape result")
                self.recorder.history.result(key, plan)
            host.finish_tool(call, self.tool_args, output, item)
            return {}
        if len(action.keys() & {"args", "error"}) != 1:
            raise HistoryError("Invalid stream tool instruction")
        if "args" in action:
            if call.get("name") != agent.TOOL or not isinstance(action["args"], dict):
                raise HistoryError("Invalid stream tool")
            self.seconds = action["timeout"]
        elif not isinstance(action["error"], str):
            raise HistoryError("Invalid stream tool rejection")
        self.tool_args = action.get("args", {})
        self.tool_status, self.tool_security = "error", {}
        if self.recorder:
            self.recorder.history.call(dict(call_id=key, args=self.tool_args, records=action.get("records")))
        output = host.start_tool(action["number"], call, self.tool_args, action.get("error"), self.execute_tool,
                                 abort_on=(Stop, HistoryError))
        return self.planner.tool_facts(key, self.tool_status, output, self.tool_security)

    def checkpoint(self, action, *, opening=False):
        mode = action.get("checkpoint")
        if opening and self.disposition != "refused":
            allowed = ("batch_append", "batch_replace") if self.calls else ("defer",)
        else:
            allowed = ("append", "replace")
        if mode not in allowed:
            raise HistoryError("Invalid stream checkpoint plan")
        if self.recorder:
            if mode in ("append", "batch_append") and self.host.recorded_length is None:
                raise HistoryError("Cannot append without a recorded prefix")
            if mode in ("append", "replace"):
                return lambda: self.recorder.save(mode)

    def open_batch(self, action):
        host = self.host
        if self.phase != "received" or action.get("disposition") != self.disposition:
            raise HistoryError("Unexpected stream disposition")
        if action["calls"] != [call["call_id"] for call in self.calls]:
            raise HistoryError("Unexpected response calls")
        if self.disposition == "empty":
            count = action.get("count")
            if (type(count) is not int or count < 1 or type(action.get("retry")) is not bool):
                raise HistoryError("Invalid empty stream acknowledgement")
            self.empty = count, action["retry"]
        record = self.checkpoint(action, opening=True)
        self.charge(action)
        if self.recorder:
            self.recorder.begin(self, action)
        host.prompt_tail.clear()
        host.cache_plan = action.get("cache")
        if self.disposition == "refused":
            self.failure = "stopped_refusal", host.handle_refusal(self.response)
            host.save_stream_checkpoint(record)
            self.phase = "stopped"
        elif self.disposition == "empty":
            host.items.extend(self.items)
        else:
            self.results_at = len(host.items) + len(self.items)
            self.start = host.accept_stream(self.response, self.items, self.text, self.progress, self.notices)
        return {"opened": host.meta["turn"]}

    def commit(self, plan):
        host = self.host
        turn, line = host.meta["turn"], plan.get("line")
        if type(plan.get("turn")) not in (int, float) or plan["turn"] != turn:
            raise HistoryError("Invalid stream checkpoint")
        record = self.checkpoint(plan)
        if self.disposition == "empty":
            error = host.empty_stream(*self.empty, record)
            if error:
                self.failure = "error", error
        else:
            if (not isinstance(line, str) or not line.startswith(f"[harness] turn {turn} | context ")
                    or line.splitlines() != [line]):
                raise HistoryError("Invalid stream checkpoint")
            host.commit_stream(self.calls, line, record)
        if self.steers:
            host.steered(self.steers)
            self.steers = []
        self.phase = "stream"
        return {"turn": turn, "cost": host.meta["cost_usd"]}

    def service(self, name, packet):
        host = self.host
        host._check_cancel()
        if name == "open_batch":
            return self.open_batch(packet)
        if name in ("workspace", "save_result"):
            return self.tool_exchange(name, packet) if packet["number"] else {}
        if name == "turn_facts":
            self.results_at = None
            if self.disposition != "empty":
                host.prepare_stream_checkpoint(self.start, self.calls)
            return dict(status=status_facts(host), state=dict(edited=host.edited_pending),
                        notices=[], interrupted=False)
        if name == "commit":
            return self.commit(packet)
        if name == "pause" and self.phase == "stream" and type(packet) in (float, int) and 0 <= packet < 3600:
            host._sleep(packet)
            return True
        if self.failure or not isinstance(packet, dict):
            raise HistoryError("Unexpected provider request")
        if name == "request" and self.phase == "stream" and packet == {"op": "stream"}:
            if self.chain is None:
                host.stage_stream()
            # Recovery can save metadata before the provider accepts the request. Only traces need the next ID.
            host.pending_turn = host.meta["turn"] + 1
            host.start_stream(self.progress if self.chain is None else None)
            host._retry_waited = 0.0
            self.refreshed = self.force_refresh = False
            return self.attempt()
        if type(packet.get("serial")) not in (int, float) or packet["serial"] != self.serial:
            raise HistoryError("Unexpected streaming attempt")
        if name == "request" and self.phase == "resume" and packet.get("op") == "resume":
            if self.reuse is None:
                host.flush_notes()
            return self.attempt(reuse=bool(self.reuse))
        if self.phase == "failed":
            if name == "retry":
                return self.retry(packet)
            if name == "repair" and packet.get("op") == "recover":
                return self.recover(packet)
        raise HistoryError("Unexpected host capability")

    def run(self):
        host = self.host
        cfg = host.cfg
        rates = host.pricing()
        options = dict(max_turns=int(cfg.get("max_turns") or 0), max_cost_usd=float(cfg.get("max_cost_usd") or 0),
                       provider=host.provider.name, rates=rates,
                       cache_keepalive_s=cfg.get("cache_keepalive_s"),
                       cache_keepalive_max=cfg.get("cache_keepalive_max"),
                       long_above=int(rates.get("long_above") or agent.LONG_CONTEXT_ABOVE),
                       timeout=cfg.get("bash_timeout_s"),
                       request_max_retries=host._retry_limit("request_max_retries"),
                       stream_max_retries=host._retry_limit("stream_max_retries"),
                       retry_budget_s=cfg.get("retry_budget_s"),
                       reconnect=cfg.get("unbounded_connection_retries", True))
        payload = dict(connection=options, previous={"turn": host.meta["turn"]},
                       balance={"cost_usd": host.meta["cost_usd"]})
        callbacks = HostedBatch(self.service, HistoryError)
        exchange = Exchange(self.planner.live, HOSTED, callbacks,
                            lambda *_: host._check_cancel(), HistoryError)
        host.ws_reader = self.read_ws
        vertex_sdk = host.provider.name == providers.ANTHROPIC and cfg.get("auth") == "google"
        host.native_http = None if vertex_sdk else self.native_http
        try:
            frame = exchange.execute(payload)
        except (agent.Cancelled, KeyboardInterrupt):
            # A tool_end observer may stop us after the row was saved but before the callback advanced its index.
            if self.results_at is not None and len(host.items) >= self.results_at:
                host.items.extend(self.stopped[len(host.items) - self.results_at:])
                if self.recorder:
                    self.recorder.save("replace", interrupted=True)
            raise
        finally:
            host.native_http = None
            host.pending_turn = None
            host.ws_reader = None
            if self.chain is not None:
                self.chain.close()
        if "error" in frame:
            raise HistoryError("Streaming turn failed in mlld")
        if callbacks.active is not None:
            raise HistoryError("Incomplete turn exchange")
        outcome = json.loads(frame["result"]["output"])
        status = outcome["status"]
        if outcome["discard"]:
            host.discard_prompts()
        if self.failure and status in ("unaccepted", "refused", "empty"):
            return self.failure
        if status in ("stopped_max_turns", "stopped_max_cost"):
            key = "max_turns" if status == "stopped_max_turns" else "max_cost_usd"
            return status, f"{key}={cfg[key]} reached"
        if status != "done" or self.phase != "stream":
            raise HistoryError("Unexpected streaming result")
        return "replied", self.text
