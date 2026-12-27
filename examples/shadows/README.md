# Local draft gardeners

One local owner, three independent role histories (`task`, `decision`, `memory`). The owner deliberately records
short checkpoints on **one dedicated tape**, not a copy of the principal's session. `project.mld` defines the
roles and projects only matching annotations. `runner.py` is a POSIX example host for the lock, atomic outbox,
process deadline and optional Claude CLI call. No model-facing tool, prompt change in Firmhand, automatic hook,
daemon, live tracker write, or publication. A user must run it. This is not a provider conversation fork.

Requires Python 3.10+, a local mlld CLI with tape-event `.mx.address` support, and for paid calls only, a signed-in
Claude CLI. Use a dedicated private directory outside any repository. The host and CLI read the whole feed, so do
not give them data they may not read. Role filtering is projection by a trusted host, **not** an access policy.
Use only material cleared for that role and provider. The preview covers our request, not provider internals.
The feed uses ordinary tape verification; local unsigned notes are untrusted evidence, not proof. The host is
not a defense against someone who can replace its files or program. Do not use a shared or untrusted directory.

From this example directory, set `CLI` to the absolute path to your candidate binary:

```sh
umask 077
WORK=$(mktemp -d)
printf '{}\n' > "$WORK/mlld-config.json"
cp project.mld "$WORK/"
(
  cd "$WORK" || exit 1
  "$CLI" tape open --name shadow-feed --host lab --session sprint --base-path "$PWD" --json
  "$CLI" tape record --name shadow-feed --host lab --session sprint --kind note \
    --note-kind task --text 'Store upgrade verified on fixtures only; real host check pending.' --json
  "$CLI" tape close --name shadow-feed --host lab --session sprint --json
)
python3 runner.py "$WORK" task --mlld "$CLI"
```

This is a **preview**; review the complete packet. Run the same command with `--opus PREVIEW_ID` to authorize a
single paid, tool-free draft with the `opus` alias (not a pinned model version). A role receives only its last draft,
changed feedback and up to 16 new notes (48,000 bytes including history and feedback). The event list is rescanned
on each invocation; a digest protects the consumed prefix from accidental drift. This is incremental model input,
not an index. Use new checkpoints for corrections, not history rewrites. Add distinct feedback to
`$WORK/outbox/task/feedback.txt`; unchanged feedback is not resent. A revision can use feedback alone.

`$WORK/outbox/ROLE/session.json` records the draft and source addresses in one atomic commit. Treat all model text
as untrusted suggestions. Review citations against `history[].addresses` (the model can abbreviate or invent them).
This host does not edit the project, update a principal session, or apply drafts. Poll each role separately.
A previous draft, not provider resume, carries continuity. A new worker starts without a persisted provider session.

A worker failure leaves a pending ticket. No automatic replay: inspect the preview, since a call may have been billed.
Use `--opus ID --retry ID` only if another attempt is acceptable, or `--defer ID` to leave the batch unresolved and
advance. Blank or oversized input can be deferred after review. An oversized result is saved separately; deferring
does not apply it. A killed supervisor may leave a provider call in flight: check it before retrying. Do not delete
session state to clear errors. If a prefix changed or disappeared, investigate the feed before rebuilding offline.

Offline tests (no model access; uses disposable local tapes):

```sh
SHADOW_MLLD="$CLI" python3 -m unittest discover -s . -p test_runner.py -v
```
