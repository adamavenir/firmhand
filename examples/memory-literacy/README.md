# Memory literacy (opt-in skill)

Use [SKILL.md](SKILL.md) to investigate a decision, write a short handoff, or continue from one without importing
another conversation. This is an example, not a background process, a new tool or automatic context management.

To try it once, append the skill after your task. To make it available in a trusted project, copy just `SKILL.md`
into a new `.agents/skills/memory-literacy/` directory there. Restart Firmhand and ask, for example:

> /memory-literacy Can we resume the migration? Check the last operator note against the two run reports. Return a
> handoff for the next shift, with inherited and rechecked evidence distinguished. Don't change any files.

The three sections can be used separately. For a broad review, consider using **Reconcile** and **Write** without
**Read**. The example's reading budget trades detail for context and can miss exceptions. For a second handoff,
give the skill to the **recipient** as well: the original source references can otherwise disappear even when the
conclusion survives. A carried reference is not proof the recipient has checked it.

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