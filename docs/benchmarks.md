# Benchmark runs (Harbor)

The runtime in `src/firmhand/runtime/` is standard-library Python that runs on 3.9, so it can be copied into a task
container as it is. `firmhand.integrations.harbor:FirmhandAgent` is the Harbor adapter.

Harbor is not a dependency of Firmhand; install it next to Firmhand in the environment that runs the benchmark
(it needs Python 3.12 or later):

```bash
pip install git+https://github.com/microsoft/FreeHand harbor
harbor run -p tasks/<task> -a firmhand.integrations.harbor:FirmhandAgent -m gpt-6-astra \
  --ak reasoning_effort=high --ak api_base=http://<proxy>/v1
```

`api_base` includes `/v1`.

The adapter fixes a few settings so that runs are comparable with each other:

- one JSON response per request (no streaming) and no `prompt_cache_key`;
- the API key from the environment (`auth=api_key`), never a ChatGPT sign-in;
- flat prices for the cost in the model's status line ($10 / $1 / $50 per million input / cached input / output
  tokens), whatever the built-in price table says.

A benchmark session has no context window recorded, so the status line shows the context size without `/ <window>`.
