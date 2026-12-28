# Firmhand

**A coding agent written in [mlld](https://github.com/mlld-lang/mlld), with one tool: mlld.**

Firmhand is an experimental fork of Microsoft's [Freehand](https://github.com/microsoft/FreeHand) (MIT). The model
controls its own context and acts through mlld scripts. Freehand's published benchmark results are Freehand's;
Firmhand has not been benchmarked.

The [agent](agent/README.md) runs the conversation loop, calls providers, dispatches tools and reconstructs
sessions from mlld tapes. The [Python host](src/firmhand/host/) supplies the terminal, credentials, storage and
workspace execution. The project is bundled in the Python wheel. An experimental
[standalone launcher](agent/README.md#standalone-workspace-execution) runs without Python using OpenAI or
Anthropic API keys or an unkeyed endpoint.
Terminal, standalone, web, desktop and ACP share one mlld turn loop and native HTTP stream readers.
Web, desktop and ACP retain their existing editable session format. The benchmark runtime still uses the Python agent.

## Running

**Install [mlld](https://github.com/mlld-lang/mlld) separately.** The terminal, headless CLI, browser, desktop
and ACP clients all require it. Firmhand does not bundle, install or update mlld.

Minimum: [mlld #719](https://github.com/mlld-lang/mlld/pull/719) as merged (`a7713618cf`) or later.
Some earlier builds also report 2.2.0 but lack request-scoped host modules and HTTP streaming. Put `mlld`
on `PATH` or set `FIRMHAND_MLLD_BIN` to its absolute path. `firmhand --check` checks the configured provider
and live protocol without making a model request.

To run from a trusted checkout, use Python 3.10+ and [uv](https://docs.astral.sh/uv/):

```sh
uv run firmhand                         # interactive setup and terminal
uv run firmhand --check                 # check settings and interpreter without calling a model
uv run firmhand -p "Explain this repo"  # headless
uv run python -m firmhand --sessions    # same launcher as the console command
```

To work elsewhere, run `uv run --project /path/to/firmhand firmhand` from that directory. `sh install.sh` installs
`firmhand` with `uv tool`. Settings, credentials and sessions live under `~/.firmhand` (override with
`FIRMHAND_HOME`). See the [agent guide](agent/README.md) for providers, commands,
security boundaries, resuming and forking. Commands run without the workspace box by default (`mlld_box: off`).

## How the tool works

The model calls `mlld(source, description, timeout_s?)`. Firmhand sends `source` to the session's mlld server as a
script located in the working directory, so relative paths resolve there, and returns its output, mlld's errors and
the labels mlld reports on the output. The system prompt asks the model to read the installed introduction
with `run cmd { "$FIRMHAND_MLLD_BIN" howto intro }` before its first task script and look up topics as needed.
`FIRMHAND_MLLD_BIN` points to the executable running the session's server. Documentation is ordinary tool output,
not a bundled manual or an extra tool. `src/firmhand/runtime/mlldlive.py` is the client for the mlld server.

Firmhand replaces effects marked `.secret` with `[REDACTED]` before streaming them to the UI, saving them in
output logs, or returning them to the model. This is label-based, not a credential scanner: it cannot protect
unlabeled content, including literals in the script itself or errors that mlld reports without labels.

An exit status of 0 means the **script** completed. A command inside it can fail and the script can continue.
Firmhand shows these command failures separately in the terminal, web interface and exports, and saves the exit codes
as `command_failures` in the journal. This uses mlld 2.2's stderr diagnostics, not an independent check of every
command. A failure handled with `try` does not produce that diagnostic. To make a failed check fail the script:

```mlld
const @tests = try run cmd { uv run pytest -q }
show @tests
if !@tests.ok => bail "Tests failed"
```

Stopping a script cancels its request. If the server does not respond within five seconds, Firmhand kills the
process group and starts a new server for the next request.

### Policy across scripts

With `mlld-config.json` in the workspace or an ancestor, the terminal, headless CLI, web, desktop and ACP
share the same model-authored policy session when continuing a conversation. The project stores it under
`.llm/tapes/firmhand/`. Keep these tapes private: they can contain commands and output. Branches
inherit parent influence. Missing expected history stops execution rather than resetting policy. This is separate
from the conversation tape in each session folder. Editing `transcript.json` changes working context, not history.

Every proposed `harness:firmhand/mlld` call is checked as `.op:tool:w` because any script can write. Only an `allow`
verdict runs it; a denial, an unanswered ask or a failed check does not. The check applies to the entire tool call,
not individual statements. Project policy still applies inside each script. For example, a project policy can set
`* { llm: { influence_from: [.untrusted] } }` and `.influenced { deny: [.op:tool:w] }` to block **all** subsequent
scripts, including read-only ones, after untrusted output. An empty policy does not impose that restriction.

## Testing the mlld integration

`uv run --extra dev pytest -q --real-mlld tests/agent` runs the agent against local fake providers with a real
interpreter on `PATH`. No model credentials are needed. The core and browser suites also require mlld for tests
that run the agent. A stand-in for workspace scripts does not replace the interpreter running the turn loop.

## License

MIT, as Freehand is. See [LICENSE](LICENSE); the copyright notice there is Microsoft's.
