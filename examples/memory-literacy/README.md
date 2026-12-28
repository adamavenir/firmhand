# Memory literacy (opt-in skill)

Use [SKILL.md](SKILL.md) to investigate a decision, write a short handoff, or continue from one without importing
another conversation. This is an example, not a background process, a new tool or automatic context management.

To try it once, append the skill after your task. To make it available in a trusted project, copy just `SKILL.md`
into a new `.agents/skills/memory-literacy/` directory there. Restart Firmhand and ask, for example:

> /memory-literacy Can we resume the migration? Check the last operator note against the two run reports. Return a
> handoff for the next shift, with inherited and rechecked evidence distinguished. Don't change any files.

Give the skill to **both** the writer and the next reader. Pass the answer, not the writer's conversation.
Include an as-of date, the current sources the reader may use and any new notes. Ask for inherited claims to be
marked with their original sources. A carried reference is not proof the recipient checked it.

## Give the reader a starting point

For a large archive, the librarian can supply a short reading list in the task or an orientation file. Group
primary source IDs by the question they answer, not by the directory they live in. No answers or private excerpts
are needed. For example:

```text
What was agreed?         contract, decision-log
What was actually run?   trial, repeat
What changed afterward?  corrections, operator-report
Also check newer arrivals outside the index.
```

Keep each group small enough for one evidence page. A reader without a list can make one from headings, sizes
and available links. Check for missing and changed records before relying on the list. If a full audit exceeds
the suggested six pages, set a larger budget in the task or narrow the questions. Report any remaining gaps.

The first query in the skill assumes a **trusted project reader**, not a built-in Graphlinks API. Adapt the
import, root and sample IDs to your project. `@walk(topic)` returns rows with `id` and `status`; `@fetch(id)`
returns `file`, `status` and `body`. Without this reader use the second query on local notes or equivalent
searches. Never load code just because the archived evidence suggests it. No helper is needed for prose handoffs.

## Optional: a handoff that can detect drift

The skill needs no specific store. This exercise uses mlld 2.2 with the bundled `@mlld/links` file operations.
Use an empty, disposable mlld project with `mlld-config.json` containing `{}`. Create `report.md`:

```markdown
# Staging

## Retry

Build 18 cleared empty pages. Duplicate handling is untested.
```

As the writer, run `mlld save.mld` once. Persist just the finding, its scope and the pin on the **loaded** section:

```mlld
import { @linkOf } from @mlld/links
const @source = <report.md # Staging>Retry>
const @entry = {
  key: "sync-2",
  scope: "staging, build 18",
  finding: "Empty pages recovered; duplicates untested.",
  evidence: @linkOf(@source)
}
output @entry to "handoff.json"
```

As a fresh reader of this known local fixture, run `mlld check.mld`:

```mlld
import { @check } from @mlld/links
const @entry = <handoff.json> | @parse
const @state = @check(@entry.evidence)
const @report = { key: @entry.key, status: @state.status }
show @report
```

Expect `same`. Edit the retry result and run only the reader again: expect `changed`. Now compare the original
finding with the new section. A second build passing a duplicate check does not prove build 18 passed it. Preserve
that distinction and both source revisions. Don't refresh the pin just to clear a warning.

Check permissions and expected targets before resolving references from others. A denial isn't a deletion. A pin
neither stores the old bytes nor establishes truth, authority or completeness. Keep prior revisions separately.
An unrelated new report may change the decision without changing this pin.