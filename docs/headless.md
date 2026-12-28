# One headless turn for an external runner

Run `firmhand --json --stdin` with one task on stdin through EOF, or `firmhand --json -p TEXT`.
On a subsequent turn use `--resume ID` in the same directory with the same login. The caller owns
continuation. No interactive steering, goal loop, account transfer or tool authorization is implied.

Stdout is JSON Lines: `session.started` (id, model, window), `context` (used, window, model),
`tool.started` (id, tool), `tool.completed` (id, failed) and `turn.completed` (id, model, ts, calls,
usage, result). Usage is per invocation, not lifetime; input excludes cache_read and cache_write.
`turn.failed` reports the stopped turn and usage, not the diagnostic. Startup failures, interruptions,
or output errors can exit without a terminal event. Require a completed event AND successful exit.
Never repeat a prompt on a missing receipt: inspect history first, as work may already have run.

Only successful JSON turns append to `replies.jsonl` under this session. This is a final-reply export,
not the editable transcript, not the journal, and not a resume file. It contains model-authored text;
use a distinct session per audience. Treat replies as private until cleared for that audience. Do not
hand off a live session lock. To start a different lane omit `--resume` and supply a fresh task.

New native conversations and fork targets are independent mlld projects for history storage. Their
`mlld-config.json` keeps the history tape local even under a checkout. This does not change the
workspace project's policy. Resuming an existing session never adds or replaces its configuration.
