"""Request-scoped mlld callbacks. Only interactive user input uses ask."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

from .history import HistoryError


@dataclass(frozen=True)
class Interface:
    entry: str
    module: str
    functions: dict


HOST_MODULE = "@firmhand/driver"
HOST_FUNCTIONS = {
    "request": ["action"], "retry": ["action"],
    "pause": ["seconds"], "repair": ["reason"], "sdk_request": ["body"], "workspace": ["intent"],
    "open_batch": ["wire"], "save_result": ["packet"], "turn_facts": ["turn"], "commit": ["plan"],
}
HOSTED = Interface("hosted-agent.mld", HOST_MODULE, HOST_FUNCTIONS)
DISPLAY = Interface("hosted-display.mld", "@firmhand/provider", {"sending": ["wire"]})
INCOMPATIBLE = ("Incompatible mlld: install a build with hostModules, @http.stream and host_session.author "
                "(mlld-lang/mlld#719 or later), or set FIRMHAND_MLLD_BIN to its path.")


def expected_ask(ask, question, label):
    return (ask.get("source") == "person" and ask.get("menu") == "developer"
            and ask.get("freeText") is True
            and ask.get("question") == [{"text": question, "agentWritten": False}]
            and ask.get("options") == [{"id": "1", "label": label, "agentWritten": False}])


def display_event(write):
    value = write.get("value")
    if write.get("path") != "display" or not isinstance(value, dict):
        raise HistoryError("Unexpected provider display event")
    turn, event = value.get("turn"), value.get("event")
    data = {k: v for k, v in value.items() if k not in ("turn", "event")}
    if event == "activity":
        valid = (set(data) == {"phase", "chars"} and data["phase"] in ("starting", "thinking", "writing")
                 and type(data["chars"]) is int and data["chars"] >= 0)
    elif event in ("response.output_text.delta", "response.reasoning_summary_text.delta"):
        valid = set(data) == {"delta"} and isinstance(data["delta"], str)
    else:
        valid = not data and event in ("response.output_item.done", "response.completed",
                                       "response.reasoning_summary_part.done")
    if not valid:
        raise HistoryError("Invalid provider display event")
    return turn, event, data


def tool_timeout(seconds, error):
    # host:call encodes even whole numbers as floats. Never truncate a fractional timeout.
    if type(seconds) in (int, float) and 1 <= seconds <= 86400 and int(seconds) == seconds:
        return int(seconds)
    raise error("Unexpected workspace timeout from agent.mld")


def retry_event(action, turn, error):
    if (not isinstance(action, dict) or action.get("op") != "retry"
            or type(action.get("turn")) not in (int, float) or action["turn"] != turn):
        raise error("Unexpected retry from agent.mld")
    layer = action.get("layer")
    if layer in ("refresh", "fallback"):
        return
    wait, attempt, limit = (action.get(k) for k in ("wait_s", "attempt", "max_retries"))
    bounded = type(limit) in (int, float) and 0 <= limit <= 100 and limit % 1 == 0
    if (layer not in ("request", "stream", "connection") or type(wait) not in (int, float)
            or not math.isfinite(wait) or wait < 0 or type(attempt) not in (int, float)
            or attempt < 1 or attempt % 1 or not (bounded or (layer == "connection" and limit is None))):
        raise error("Invalid retry from agent.mld")
    return dict(layer=layer, wait_s=wait, attempt=int(attempt), max_retries=None if limit is None else int(limit))


class HostedBatch:
    """One non-replayable callback sequence per response, independent of the editing view."""

    def __init__(self, service, error):
        self.service, self.error = service, error
        self.active = None
        self.closing = False
        self.awaiting = None
        self.slot = 0

    def __call__(self, name, arg):
        if name == "commit":
            if not self.closing:
                raise self.error("Unexpected turn commit from agent.mld")
            result = self.service(name, arg)
            self.active, self.closing = None, False
            return result
        if self.closing:
            raise self.error("Expected turn commit from agent.mld")
        if name == "open_batch":
            if self.active is not None:
                raise self.error("Unexpected batch opening from agent.mld")
            try:
                batch = json.loads(arg)
            except (TypeError, ValueError):
                raise self.error("Invalid batch opening from agent.mld") from None
            calls = batch.get("calls") if isinstance(batch, dict) else None
            if (not isinstance(calls, list) or not all(isinstance(k, str) and k.strip() for k in calls)
                    or len(set(calls)) != len(calls) or batch.get("pending") is not bool(calls)
                    or type(batch.get("turn")) is not int):
                raise self.error("Unexpected batch opening from agent.mld")
            result = self.service(name, batch)
            if batch.get("disposition") != "refused":
                self.active = batch
                self.slot = 0
            return result
        batch = self.active
        if name == "turn_facts":
            if (batch is None or self.awaiting is not None or type(arg) not in (int, float) or arg != batch["turn"]
                    or self.slot != (len(batch["calls"]) + 1 if batch["calls"] else 0)):
                raise self.error("Unexpected turn facts request from agent.mld")
            self.closing = True
            return self.service(name, arg)
        if name not in ("workspace", "save_result"):
            if batch is not None:
                raise self.error("Unexpected host callback during tool batch")
            return self.service(name, arg)
        return self.workspace(name, arg)

    def workspace(self, name, arg):
        batch = self.active
        if (batch is None or not batch["calls"] or self.slot > len(batch["calls"]) or not isinstance(arg, dict)
                or type(arg.get("turn")) not in (int, float) or arg["turn"] != batch["turn"]
                or type(arg.get("number")) not in (int, float) or arg["number"] != self.slot):
            raise self.error("Unexpected workspace slot from agent.mld")
        packet = dict(arg, turn=batch["turn"], number=self.slot)
        if name == "save_result":
            plan = packet.get("plan")
            item = plan.get("item") if isinstance(plan, dict) else None
            if self.awaiting is None or not isinstance(item, dict) or item.get("call_id") != self.awaiting:
                raise self.error("Unexpected workspace result from agent.mld")
        elif self.slot == 0:
            if set(packet) != {"turn", "number"}:
                raise self.error("Unexpected workspace gate from agent.mld")
        else:
            key = batch["calls"][self.slot - 1]
            if (self.awaiting is not None or packet.get("call_id") != key
                    or len(packet.keys() & {"args", "error", "skip"}) != 1):
                raise self.error("Unexpected tool dispatch from agent.mld")
            if "args" in packet:
                packet["timeout"] = tool_timeout(packet.get("timeout"), self.error)
            self.awaiting = key
            return dict(self.service(name, packet), turn=batch["turn"], number=self.slot)
        result = self.service(name, packet)
        if self.slot:
            result["saved"] = self.awaiting
            self.awaiting = None
        self.slot += 1
        return dict(result, turn=batch["turn"], number=packet["number"])


class Exchange:
    def __init__(self, live, interface, service, check, error):
        self.live, self.interface = live, interface
        self.service, self.check, self.error = service, check, error

    def execute(self, payload, *, state=None, prompt=None, write=None):
        api = self.interface
        options = {"hostModules": {api.module: api.functions}}
        if state is not None:
            options["state"] = state
        if prompt is not None:
            options.update(asks="host", askTimeoutMs=86_400_000, state=state or {})
        req = self.live.request("execute", filepath=str(Path(self.live.cwd) / api.entry), payload=payload,
                                tape=False, **options)
        seen = set()

        def send(method, **fields):
            # Interpreter errors can echo the callback payload. Only identify the failed operation.
            try:
                reply = self.live.request(method, requestId=req.id, **fields).wait(10)
            except OSError:
                raise self.error(f"Lost mlld connection during {method}") from None
            if "error" in reply:
                raise self.error(f"Cannot deliver {method} to mlld")

        def receive(frame):
            kind = frame["type"]
            if kind == "host:call":
                name, args, key = frame.get("function"), frame.get("args"), frame.get("callId")
                if (frame.get("module") != api.module
                        or type(frame.get("requestId")) is not int or frame["requestId"] != req.id
                        or not isinstance(key, str) or not key or key in seen or not isinstance(name, str)
                        or not isinstance(args, dict) or list(args) != api.functions.get(name)):
                    raise self.error("Unexpected host callback from mlld")
                seen.add(key)
                value = self.service(name, args[api.functions[name][0]])
                self.check(None, None)
                send("host:result", callId=key, value=value, labels=[".untrusted"])
            elif kind == "state:write":
                if write is None:
                    raise self.error("Unexpected state write from mlld")
                write(frame["write"])
            elif kind == "guard_ask":
                if prompt is None:
                    raise self.error("Unexpected question from mlld")
                ask = frame["guard_ask"]
                ack, answer = prompt(ask)
                if ack is not None:
                    send("state:update", path="ack", value=ack)
                send("ask:answer", askId=ask["askId"], **answer)

        result = req.wait(float("inf"), receive, self.check)
        error = result.get("error") or {}
        if (error.get("code") == "INVALID_REQUEST"
                and error.get("message", "").startswith("unknown process/execute param 'hostModules'")):
            raise self.error(INCOMPATIBLE)
        return result
