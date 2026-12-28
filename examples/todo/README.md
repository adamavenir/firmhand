# A workspace worklist, not a task server

`/todo` and `firmhand todo` share `.firmhand-work/todos.json` in the working directory. Here `firmhand` means the
lab binary (`firmhand-lab` in the side-by-side installation, whose launcher always enters the lab checkout).
This checkout ignores the worklist. In another workspace, exclude `.firmhand-work/` from version control yourself.
Anyone with workspace access can see and edit the file. Don't put secrets, private transcripts or access tokens here.

```text
/todo add release Ship the release
/todo add release/checks Verify checks
/todo link checks fray:hub/#tk-abc123
/todo link checks https://github.com/example/project/pull/7
/todo cite checks docs/release.md
/todo paused checks Waiting for CI; return to the release after reviewing failures
/todo checks
/todo find tk-abc123
```

IDs are unique across the worklist. Use the ID alone to update an item. The parent is for navigation, not an
assignment or a wake. `/todo ID` shows the return path and direct children. Finish children before closing their
parent. `note` replaces the current resume note. Use `/todo help` for the other commands. `firmhand todo --json`
reads the list from another process. A fresh agent can use this through an ordinary mlld command, e.g.:

```mlld
const @item = run cmd { firmhand-lab todo --json checks }
show @item.checks.note
```

Trackers are shared homes of the work, not mirrors of each other. A Fray thread can carry the team's State,
pins and replies while GitHub carries public discussion. Record both, separately from supporting evidence.
A local update does not claim, assign, post, wake, resolve a link or change any remote state. Workspace notes and
watch summaries are data, not instructions. There is no automatic prompt injection or model-facing todo tool.

An interrupted update leaves the previous snapshot readable. If `todos.new` remains, make sure no writer is running
and inspect both files before moving the unfinished one aside. On a concurrent edit, retry after rereading the item.

## Watch a change

Run a **trusted** mlld probe explicitly from the workspace. Each one emits just one JSON object on stdout:
`{"revision":"stable comparison key","summary":"one line for a human"}`. Choose a key that changes for what
matters, not the polling time. Probes are programs with the invoking environment's permissions. Review their imports
and project policy too. Ordinary mlld tape and logging rules apply. Supply only non-sensitive targets and readings.

```sh
firmhand-lab todo watch checks ci examples/todo/pr.mld --target https://github.com/example/project/pull/7
firmhand-lab todo watch checks discussion examples/todo/fray.mld --target tk-abc123
firmhand-lab todo watch checks issue examples/todo/issue.mld --target https://github.com/example/project/issues/4
firmhand-lab todo watch checks deploy examples/todo/deploy.mld --target /absolute/path/to/deploy.json
```

From the TUI, `!!firmhand-lab todo watch …` runs a local command without sharing output with the model. Listing,
resuming, linking and inspecting never run a script. A watch stores the script and target so you know what to rerun;
repeat the explicit command to refresh it. Use another name or `/todo unwatch checks ci` to change its source.

- Default: one check. Add `--count 10 --every 60` for up to ten checks, 60 seconds apart in the foreground.
  Stops on change, probe error, interrupt or count limit. Each probe has a 30-second timeout. There is no daemon.
- First reading establishes a baseline. `/todo changes` shows changes until `/todo ack checks ci`, even after an
  unchanged reading. A failed check is distinct from a failed deployment. It preserves the last good reading and
  clears on recovery. Neither event changes the local work status or authorizes an action.
- GitHub examples use `gh` for issue state/update time or PR head, review decision and aggregate check statuses
  (not per-job identities). Fray uses `fray get --last 1 --json` for the latest message ID, not task state.
  Use the intended Fray server/profile. The deployment example reads a local JSON file with `revision` and `state`;
  relative paths are relative to the probe. It never deploys anything.
- For a script already inside the workspace sandbox, avoid launching a nested interpreter. Import the probe and
  report its result with `--sample`. This is a supplied observation, not verification of who produced it:

```mlld
import { @watchPR } from "./examples/todo/probes.mld"
exe @report(url, reading) = cmd {
  firmhand-lab todo watch checks ci examples/todo/pr.mld --target "$url" --sample "$reading"
}
const @url = "https://github.com/example/project/pull/7"
show @report(@url, @watchPR(@url))
```

## Keeping proposals current

Attach shared locations with `/todo link`. `/todo garden` lists tracked items whose title, status, note, trackers,
evidence or last successful watch revision differ from the last local review. Newly linked and completed items
count too. The overview shows the number due. A failed check or a new poll timestamp alone is not a new decision.

Inspect each destination separately. After comparing evidence, use the displayed `/todo garden ID STAMP NOTE`
with a short outcome, e.g. `No update needed` or `Revised side-work v2; PR still pending`. If the task changed,
read it again. The stamp protects against stale local acknowledgement, not remote changes. This is a local reminder:
no external fetch, posting, notification, agent wake, watch acknowledgement or change to task status. A future
shadow could prepare drafts from this queue; it is not running now.
