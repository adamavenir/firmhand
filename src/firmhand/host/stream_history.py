"""Store interactive provider views on the same conversation tape as the console."""
from __future__ import annotations

import json

from firmhand.runtime import agent

from . import project
from .driver import conversation
from .history import HistoryError


def restore(host, binary, raw):
    # A native turn can leave a different editable view, an unanswered submission, or an open batch.
    # Never promote the working file to accepted history just because it exists.
    with conversation(binary, host.h) as history:
        script = (project() / "history.mld").read_text(encoding="utf-8")
        saved = history.replay(script, None, recover=True)
        meta = host.meta
        if saved["turn"] != meta["turn"]:
            raise HistoryError("Session metadata and the last completed turn disagree")
        host.withheld.update(saved["withheld"])
        host.last_account = saved.get("account_tag")
        host.recovery = saved.get("recovery")
        provider = host.cfg.get("provider") or "openai-responses"
        # Reuse the exact editing view (including provider extensions) only when its digest is on tape.
        digest = saved.get("view_sha")
        if (digest and not host.recovery and not saved["replace_pending"] and saved.get("rollback") is None
                and not host.edited_pending and digest == meta.get("transcript_sha")
                and provider == meta.get("transcript_view") and raw is not None and agent.sha(raw) == digest):
            host.items = host.redact(json.loads(raw)["items"])
            host.saved_len = host.recorded_length = host.rollback_at = len(host.items)
            host.saved_bytes = len(raw)
            return
        if host.recovery:
            host.meta.update(saved["meta"])
        items = host.redact(saved["items"])
        fallback = saved.get("rollback")
        if fallback is not None:
            fallback = host.redact(fallback)
        changed = raw is not None and agent.sha(raw) != meta.get("transcript_sha")
        pending = saved["replace_pending"] and meta.get("draft_turn") == meta["turn"]
        draft = meta.get("draft_prefix") if pending else None
        if draft is not None and not changed:
            data = json.loads(raw) if raw else None
            rows = data.get("items") if isinstance(data, dict) else data
            if not isinstance(rows, list) or type(draft) is not int or not 0 <= draft <= len(rows):
                raise HistoryError("Missing pending transcript")
            if fallback is None:
                fallback = items
            items = host.redact(rows[:draft])
        view = history.pure("session-view.mld", "projectContext", provider=provider, items=items, rollback=fallback)
        host.items = view["items"]
        host.rollback = view.get("rollback")
        host.edited_pending = host.rollback is not None
        host.saved_len = host.rollback_at = len(host.items)
        if host.recovery:
            prefix = history.pure("session-view.mld", "projectContext", provider=provider,
                                  items=items[:saved["saved_len"]], rollback=None)
            host.saved_len = len(prefix["items"])
        host.transcript_sha = meta.get("transcript_sha", "")
        host.saved_bytes = len(raw or b"")
        if changed:
            host.load_transcript_if_edited(when="between turns", raw=raw)
            host.offline_notice = host.notes.pop()
        if host.recovery:
            host.recovery = (host.recovery, saved["items"], host.last_account)


class Recorder:
    def __init__(self, host, history, account):
        self.host, self.history = host, history
        history.withheld = host.withheld
        self.account = account
        if history.session != host.history_key:
            raise HistoryError("Invalid history destination")
        if host.recovery:
            self.open()
            history.recover(*host.recovery)
            host.recovery = None

    def open(self):
        if not self.history.tape:
            self.history.open()

    def revise(self):
        self.output = self.calls = self.prompts = []
        self.start = len(self.host.items)
        self.usage = dict(tokens={}, cost=0)
        self.counters = ["model_calls", "input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens",
                         "reasoning_tokens", "last_context_tokens"]
        self.save(replace=True)

    def begin(self, turn, action):
        host = self.host
        refused = turn.disposition == "refused"
        self.output = [] if refused else turn.items
        self.calls = [] if refused else [call["call_id"] for call in turn.calls]
        self.usage = dict(tokens=turn.tokens, cost=action["cost"])
        self.counters = list(action["totals"])
        self.start = len(host.items)
        self.prompts = [host.items[i - len(host.prompt_tail)] for i, prompt in enumerate(host.prompt_tail) if prompt]
        if self.start != (host.recorded_length or 0) + len(self.prompts) or not all(host.prompt_tail):
            host.recorded_length = None
        if self.calls:
            self.save(pending=True)
            host.save_meta()

    def save(self, *, pending=False, replace=False, interrupted=False):
        host, meta = self.host, self.host.meta
        closing = self.calls and not pending
        selection = dict(model=host.cfg.get("model") or "", effort=host.cfg.get("reasoning_effort"))
        counters = self.counters + ["cache_keepalives", "cache_keepalive_cost_usd"]
        totals = {k: meta[k] for k in counters if k in meta}
        batch = dict(turn=meta["turn"], usage=dict(self.usage, totals=totals), calls=self.calls, selection=selection)
        # Ordinary turns are deltas. Snapshot only at adoption, conversion or when an edit invalidated the prefix.
        output = [] if closing else self.output
        prompts = [] if closing else self.prompts
        end = self.start + len(self.output) + len(self.calls)
        snapshot = None
        notes = [] if pending else host.items[end:]
        if replace or interrupted or host.recorded_length is None or host.edited_pending:
            snapshot = host.items + output if pending else host.items
            notes = []
        fallback = host.rollback if host.edited_pending else None
        digest = None if pending or interrupted else host.transcript_sha
        records = self.history.pure("session-view.mld", "streamRecords", provider=host.provider.name, batch=batch,
                                    prompts=prompts, output=output, notes=notes, account=self.account, pending=pending,
                                    snapshot=host.redact(snapshot) if snapshot is not None else None,
                                    rollback=host.redact(fallback) if fallback is not None else None,
                                    hidden=sorted(host.withheld), digest=digest)
        kind = "firmhand.batch" if pending else "firmhand.context"
        if not records or records[-1].get("type") != kind or records[-1]["data"].get("turn") != meta["turn"]:
            raise HistoryError("Invalid session checkpoint")
        self.open()
        self.history.record(records)
        host.last_account = self.account
        if not pending:
            host.committed_sha = host.transcript_sha
            host.recorded_length = len(host.items)
