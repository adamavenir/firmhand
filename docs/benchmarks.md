# Benchmark runs (Harbor)

`firmhand.integrations.harbor:FirmhandAgent` uploads the packaged standalone mlld agent. No Python or Firmhand
installation is needed in the task image. Put mlld (merged #719, `a7713618cf` or newer) on its PATH, or pass
`--ak mlld_binary=/host/path/to/mlld` to upload an executable built for the **container's** OS, architecture and
libc. The image needs a POSIX shell, standard Unix utilities, `sha256sum` and `flock` (or Perl).

Harbor is not a dependency of Firmhand; install it next to Firmhand in the environment that runs the benchmark
(it needs Python 3.12 or later):

```bash
pip install git+https://github.com/microsoft/FreeHand harbor
harbor run -p tasks/<task> -a firmhand.integrations.harbor:FirmhandAgent -m gpt-6-astra \
  --ak reasoning_effort=high --ak api_base=http://<proxy>/v1
```

`api_base` includes `/v1`. A custom benchmark proxy must be unkeyed. Only the explicitly selected proxy can
use plain HTTP on the benchmark network. Official endpoints use the provider key from the task environment.
Tools run in `/app` (override with `--ak workdir=...`). Standalone mode refuses workspaces with an ancestor
`mlld-config.json` rather than bypass the hosted project policy checks.

The trial's `harness/` directory contains `result.json`, `stderr.log` and `sessions/<id>/` with the native tape,
transcript and `.state/meta.json`. Harbor polls that metadata during execution and reads it again on exit.

The adapter fixes a few settings so that runs are comparable with each other:

- one JSON response per request (no streaming) and no `prompt_cache_key`;
- no ChatGPT sign-in;
- flat prices for the cost in the model's status line ($10 / $1 / $50 per million input / cached input / output
  tokens), whatever the built-in price table says.

A benchmark session has no context window recorded, so the status line shows the context size without `/ <window>`.
