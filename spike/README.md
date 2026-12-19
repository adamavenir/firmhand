# Firmhand next: subscription spike

From the `next` worktree, with Python 3.10+ and mlld 2.2 on PATH:

```sh
python3 -I spike/run.py --check
python3 -I spike/run.py -p "Read README.md and summarize this project."
```

`--check` is offline. `-p` uses ChatGPT plan usage and runs model-written scripts in the caller's working directory.
Run the launcher from a trusted installation. To work in another folder, invoke it by absolute path from there.

The launcher uses the active subscription from the original Firmhand login. It shares the OAuth refresh lock and
credential store because refresh tokens rotate. **Do not copy auth.json.** Run `firmhand login` in the original
installation if needed. There is no API-key fallback. Separate settings and sessions live in `~/.firmhand-next`;
`model` and `reasoning_effort` in its `config.json` select the model and effort. The subscription endpoint is fixed.

- `agent.mld` owns the loop and decides which calls to dispatch and whether to continue.
- `openai.mld` calls the Responses API with a host-scoped secret. The subscription requires SSE; mlld 2.2 buffers
  the whole response before parsing it, so there is no token-by-token display. HTTP responses are limited to 5 MiB.
- `run.py` adapts OAuth, the existing Responses request and transcript formats, accounting and workspace tool execution.
  The trusted driver and workspace use separate live processes. Only the driver gets the access credential.
  The tool process uses the workspace box, core environment and existing project policy checks. This is not isolation
  from all files readable by your account. The driver requests no run tape.

Until there is native harness dispatch, the driver emits ordered state writes for responses, tools and commits.
The Python adapter returns one next request per committed turn; there is never more than one outstanding update.
mlld validation warns about conditional state writes here. The bridge handles untrusted data, not trusted assertions.

The spike starts a new session per invocation (20 requests maximum). No resume, live steering, compaction, or automatic
retry on HTTP errors. Credentials are refreshed if necessary at startup, not mid-run. The original CLI is unchanged.

Run `uv run pytest -q spike/test_spike.py` with mlld installed. Tests use local scripted responses and no real login.
