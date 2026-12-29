"""Independent billing expectations and writers of pre-migration policy fixtures. No agent loop."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

from firmhand.host.stream import StreamingClient
from firmhand.runtime import mlldlive as _mlldlive, providers as _providers
from firmhand.runtime.agent import LONG_CONTEXT_ABOVE, TOOL, StreamHost


class BillingReference(StreamHost):
    def _rates(self, inp: int) -> dict[str, Any]:
        pr = self.pricing()
        return pr["long"] if pr.get("long") and inp > int(pr.get("long_above") or LONG_CONTEXT_ABOVE) else pr

    def account(self, resp: dict[str, Any]) -> None:
        u = resp.get("usage") or {}
        counts = self.token_counts(u)
        inp, cached, written = counts["input_tokens"], counts["cached_tokens"], counts["cache_write_tokens"]
        out, reasoning = counts["output_tokens"], counts["reasoning_tokens"]
        priced = str(self.cfg.get("model"))
        rate = self._rates(inp)
        m = self.meta
        reported_cost = u.get("cost_usd")
        if rate:
            plain = max(inp - cached - written, 0)          # input tokens neither read from nor written to the cache
            cost = (plain * float(rate.get("input", 0)) + cached * float(rate.get("cached_input", 0))
                    + written * float(rate.get("cache_write", rate.get("input", 0)))
                    + out * float(rate.get("output", 0)))
            has_cost = True
        elif isinstance(reported_cost, (int, float)):
            cost = float(reported_cost)
            has_cost = True
        else:
            cost = 0.0
            has_cost = False
            m["cost_known"] = False
        m["input_tokens"] += inp
        m["cached_tokens"] += cached
        m["cache_write_tokens"] = m.get("cache_write_tokens", 0) + written
        m["output_tokens"] += out
        m["reasoning_tokens"] += reasoning
        m["cost_usd"] = round(m["cost_usd"] + cost, 6)
        m["model_calls"] += 1
        context = resp.get("_provider_context_tokens") if self.cfg.get("provider") == _providers.COPILOT else None
        m["last_context_tokens"] = context if type(context) is int and context > 0 else inp
        self.context_est = None
        m["model_latency_s"] = round(m["model_latency_s"] + float(resp.get("_latency_s") or 0), 1)
        self.journal("model_call", request=self._req, model=resp.get("model"), request_model=priced,
                     status=resp.get("status"), input_tokens=inp, cached_tokens=cached,
                     cache_write_tokens=written,
                     output_tokens=out, reasoning_tokens=reasoning, cost_usd=round(cost, 6) if has_cost else None,
                     latency_s=round(float(resp.get("_latency_s") or 0), 1), incomplete=resp.get("incomplete_details"))


class PrivatePolicyFixture(StreamingClient):
    """Write the classification-only store used before project tapes."""

    def tool_mlld(self, args: dict[str, Any], k: int) -> str:
        return self.execute_script(args, k, self._run_mlld)

    def _run_mlld(self, live: _mlldlive.LiveMlld, args: dict[str, Any], cmd: str, timeout: int,
                  write: Callable[[str], None], *, link=None) -> dict[str, Any]:
        self._check_cancel()
        host = self._mlld_host(live)
        if host:
            call_id, check = host.check(args)
            if check.get("verdict") != "allow":
                verdict = check.get("verdict")
                reason = "requires approval" if verdict == "ask" else "denied"
                write(f"{TOOL}: project policy {reason}; the script was not run\n")
                denial = {"verdict": verdict, "check": check.get("check")}
                return {"status": "denied", "denials": [denial]}
        result = self.process_script(live, cmd, timeout, write)
        if host and not self._cancel.is_set():
            # A hard timeout may have ended the connection that owned the check.
            live.host_session(host.session, host.parent, host.store).record(call_id, result)
        return result

    def _mlld_host(self, live: _mlldlive.LiveMlld) -> _mlldlive.HostSession | None:
        enabled = self.cfg.get("mlld_host_session")
        if enabled is None:
            cwd = Path(live.cwd).resolve()
            enabled = "mlld_session" in self.meta or "mlld_parent_session" in self.meta or any(
                (folder / "mlld-config.json").is_file() for folder in (cwd, *cwd.parents))
        if not isinstance(enabled, bool):
            raise ValueError("mlld_host_session must be true, false or null")
        if not enabled:
            return None
        current, parent = self.meta.get("mlld_session"), self.meta.get("mlld_parent_session")
        store = _mlldlive.TapeStore(self.state_dir / "mlld.jsonl", bool(self.meta.get("mlld_store")))
        if not store.required and (current or parent):
            store.migrate(live, current or parent)
            self.meta["mlld_store"] = True
            self.save_meta()
        host = live.host_session(current or uuid.uuid4().hex, parent, store)
        if not current:
            self.meta.update(mlld_session=host.session, mlld_store=True)
            self.save_meta()
        return host
