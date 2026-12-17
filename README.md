# Firmhand

**A one-tool coding agent whose one tool is [mlld](https://github.com/mlld-lang/mlld).**

Firmhand is an experimental fork of Microsoft's [Freehand](https://github.com/microsoft/FreeHand) (MIT). Freehand
gives a frontier model a short runtime description, one `bash` tool and control over its own context. Firmhand keeps
all of that and swaps the tool: every action the model takes is an mlld script, run by one long-running
`mlld serve live --stdio` process per session. mlld tracks where data came from with labels, and a project's mlld
policy can refuse flows of labeled data, so the model works with the same freedom inside rules it cannot talk its way
past.

Freehand's published benchmark results are Freehand's. Firmhand has not been benchmarked.

## Status

Experimental. What has been run: headless (`-p`) sessions on a small coding task with Claude Opus 5.5. Not yet
exercised: the interactive terminal UI, the browser UI, the desktop app, resume, undo, and long-running scripts.

- Labels and policy apply within one script. They do not yet carry from one script to the next: a value the model
  read in one script and wrote out as literal text in the next arrives as the model's own words.
- Commands run without mlld's workspace box by default (`"mlld_box": "off"` in the session config; `"on"` restores
  it).
- The prompt cache is not kept warm while a long script runs.

## Running

Firmhand needs `mlld` (2.2.0) on `PATH` and [uv](https://docs.astral.sh/uv/).

```sh
cd your/project
uv run --project /path/to/firmhand firmhand --provider anthropic --model claude-opus-5-5
```

`firmhand -p "TASK"` runs one task without the interactive UI. Sessions live under `~/.firmhand`, or under
`$FIRMHAND_HOME` when it is set. `sh install.sh`, run from a checkout, installs the `firmhand` command with
`uv tool`.

## How the tool works

The model calls `mlld(source, description, timeout_s?)`. Firmhand sends `source` to the session's mlld server as a
script located in the working directory, so relative paths resolve there, and returns its output, mlld's errors and
the labels mlld reports on the output. The system prompt (`src/firmhand/prompt.md`) carries a short mlld primer and
points the model at `mlld howto` for the rest. `src/firmhand/runtime/mlldlive.py` is the client for the mlld server.

The rest of the harness (providers, transcript editing, compaction, the meter, hooks, the UIs) is Freehand's, renamed;
see `docs/`.

## License

MIT, as Freehand is. See [LICENSE](LICENSE); the copyright notice there is Microsoft's.
