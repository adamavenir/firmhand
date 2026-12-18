"""Offline live-server double: run the shell fixtures in a real subprocess and stream their output."""
import json
import os
import select
import signal
import subprocess
import sys


def send(frame):
    print(json.dumps(frame), flush=True)


def process(request):
    rid = request["id"]
    source = request["params"]["script"]
    if source.startswith("run cmd { ") and source.endswith(" }"):
        commands = source[len("run cmd { "):-2].split(" }\nrun cmd { ")
    elif source.startswith("policy ") and "\nrun sh {\n" in source and source.endswith("\n}"):
        commands = source[:-2].split("\nrun sh {\n")[1:]
        commands = [cmd.removesuffix("\n}") for cmd in commands]
    else:
        send({"id": rid, "error": {"code": "BAD_FIXTURE", "message": "expected a test cmd or sh block"}})
        return
    for cmd in commands:
        output = execute(cmd)
        if output:
            send({"event": {"type": "effect", "requestId": rid,
                            "effect": {"type": "both", "content": output}}})
    send({"id": rid, "result": {"output_security": {"labels": [".src:cmd"]}}})


def execute(cmd):
    # Like mlld, send an effect when the block completes, not for every write to its stdout.
    data = bytearray()
    with subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as child:
        while True:
            ready, _, _ = select.select([sys.stdin, child.stdout], [], [])
            if sys.stdin in ready:
                # No second script until this one finishes. A cancel or EOF stops the whole test group.
                os.killpg(os.getpid(), signal.SIGKILL)
            chunk = child.stdout.read1(65536)
            if not chunk:
                break
            data.extend(chunk)
    return data.decode(errors="replace")


if __name__ == "__main__":
    assert sys.argv[1:] == ["serve", "live", "--stdio"]
    for line in sys.stdin:
        process(json.loads(line))