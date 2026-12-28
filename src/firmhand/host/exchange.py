"""Request-scoped mlld callbacks, including the state/ask transport on older interpreters."""
from dataclasses import dataclass
from pathlib import Path

from .connection import Stop
from .history import HistoryError


@dataclass(frozen=True)
class Interface:
    entry: str
    module: str
    functions: dict
    receipts: dict


HOST_MODULE = "@firmhand/driver"
HOST_FUNCTIONS = {
    "pause": ["seconds"], "repair": ["reason"], "sdk_request": ["body"], "workspace": ["intent"],
    "open_batch": ["wire"], "save_result": ["packet"], "turn_facts": ["turn"], "commit": ["plan"],
}
LEGACY_RECEIPTS = {
    "pause": ("Delay elapsed", None),
    "repair": ("Context repair", "repaired"),
    "sdk_request": ("Copilot response", "sdk_reply"),
    "workspace": ("Workspace receipt", "receipt"),
    "save_result": ("Result receipt", "receipt"),
    "turn_facts": ("Turn facts", "facts"),
    "commit": ("Turn receipt", "saved"),
}
CONSOLE = Interface("agent.mld", HOST_MODULE, HOST_FUNCTIONS, LEGACY_RECEIPTS)
DISPLAY = Interface("display.mld", "@firmhand/provider", {"sending": ["wire"]}, {})
STREAM = Interface("stream.mld", "@firmhand/stream", {"exchange": ["action"]},
                   {"action": ("Stream receipt", "receipt")})


def supports_host_modules(live):
    # Negotiate on an empty script. Never replay a conversation after a failed execute.
    frame = live.request("process", script="", tape=False, hostModules={}).wait(10)
    if "error" not in frame:
        return True
    error = frame["error"]
    unknown = "unknown process/execute param 'hostModules'"
    if error.get("code") == "INVALID_REQUEST" and error.get("message", "").startswith(unknown):
        return False
    raise Stop("Cannot check mlld host module support.")


def expected_ask(ask, question, label, *, free_text=True):
    return (ask.get("source") == "person" and ask.get("menu") == "developer"
            and bool(ask.get("freeText")) == free_text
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


def tool_timeout(seconds):
    # host:call encodes even whole numbers as floats. Never truncate a fractional timeout.
    if type(seconds) in (int, float) and 1 <= seconds <= 86400 and int(seconds) == seconds:
        return int(seconds)
    raise Stop("Unexpected workspace timeout from agent.mld")


class Exchange:
    def __init__(self, live, interface, native, service, check, error):
        self.live, self.interface, self.native = live, interface, native
        self.service, self.check, self.error = service, check, error

    def execute(self, payload, *, state=None, prompt=None, write=None):
        api = self.interface
        entry = "hosted-" + api.entry if self.native else api.entry
        options = {}
        if self.native:
            options["hostModules"] = {api.module: api.functions}
        if state is not None:
            options["state"] = state
        if prompt is not None or not self.native:
            options.update(asks="host", askTimeoutMs=86_400_000, state=state or {})
        req = self.live.request("execute", filepath=str(Path(self.live.cwd) / entry), payload=payload,
                                tape=False, **options)
        legacy = None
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
            nonlocal legacy
            kind = frame["type"]
            if kind == "host:call":
                name, args, key = frame.get("function"), frame.get("args"), frame.get("callId")
                if (not self.native or frame.get("module") != api.module
                        or type(frame.get("requestId")) is not int or frame["requestId"] != req.id
                        or not isinstance(key, str) or not key or key in seen or not isinstance(name, str)
                        or not isinstance(args, dict) or list(args) != api.functions.get(name)):
                    raise self.error("Unexpected host callback from mlld")
                seen.add(key)
                value = self.service(name, args[api.functions[name][0]])
                self.check(None, None)
                send("host:result", callId=key, value=value, labels=[".untrusted"])
            elif kind == "state:write":
                event = frame["write"]
                path = event["path"]
                if not self.native and path in api.receipts:
                    if legacy is not None:
                        raise self.error("Unexpected overlapping mlld receipts")
                    legacy = path, event["value"]
                elif write is not None:
                    write(event, legacy is not None)
                else:
                    raise self.error("Unexpected state write from mlld")
            elif kind == "guard_ask":
                ask = frame["guard_ask"]
                if legacy is not None:
                    name, argument = legacy
                    question, slot = api.receipts[name]
                    if not expected_ask(ask, question, "Ready", free_text=False):
                        raise self.error("Unexpected host question from mlld")
                    value = self.service(name, argument)
                    self.check(None, None)
                    if slot:
                        send("state:update", path=slot, value=value)
                    legacy = None
                    answer = {"chosen": "1"}
                elif prompt is not None:
                    ack, answer = prompt(ask)
                    if ack is not None:
                        send("state:update", path="ack", value=ack)
                else:
                    raise self.error("Unexpected question from mlld")
                send("ask:answer", askId=ask["askId"], **answer)

        result = req.wait(float("inf"), receive, self.check)
        if legacy is not None:
            raise self.error("Incomplete mlld receipt")
        return result
