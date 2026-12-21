"""Export public tape rows, never working context, tool logs or private reasoning."""
from __future__ import annotations

import html
import os
import re
from pathlib import Path

from firmhand import export, session, ui
from firmhand.runtime import imagefiles


def prompt_text(text, first):
    if first and text.startswith("<context>\n") and "\n</context>\n\n" in text:
        return text.partition("\n</context>\n\n")[2].rstrip()
    return text


def code_block(text, language):
    fence = "`" * max(3, 1 + max(map(len, re.findall(r"`+", text)), default=0))
    return f"{fence}{language}\n{text}\n{fence}"


def render(directory, cfg, stats, rows, markdown):
    info = session.info(directory)
    info["meta"] = stats
    title = info.get("title") or directory.name
    out = [f"# {title}", f"Firmhand session `{directory.name}` · {cfg['model']}"] if markdown else []
    first = True
    pending = iter(rows)
    row = next(pending, None)
    while row:
        kind = row["kind"]
        following = next(pending, None)
        if kind == "user":
            text = prompt_text(row["text"], first)
            first = False
            out.append(f"## You\n\n{text}" if markdown else
                       '<div class="entry"><div class="label">You</div>'
                       f'<div class="you">{html.escape(text)}</div></div>')
            for ref in row.get("snapshots", []):
                try:
                    url = imagefiles.snapshot_url(directory, ref)
                except (ValueError, OSError):
                    out.append("[image unavailable]")
                else:
                    out.append(f"![attachment]({url})" if markdown else
                               f'<img class="att" alt="attachment" src="{url}">')
        elif kind == "assistant":
            text = row["text"]
            out.append(f"## Model\n\n{text}" if markdown else f'<div class="entry reply">{export._md(text)}</div>')
        elif kind == "script":
            status = "outcome unknown"
            parts = [(row["source"], "mlld")]
            if following and following["kind"] == "outcome" and following["id"] == row["id"]:
                status = "failed" if following["failed"] else "completed"
                parts.append((following["output"], "text"))
                following = next(pending, None)
            if markdown:
                out.append(f"### mlld · {row['title']} · {status}")
                out.extend(code_block(text, lang) for text, lang in parts)
            else:
                body = "".join(f'<pre class="out">{html.escape(text)}</pre>' for text, _ in parts)
                out.append(export._tool("" if status == "completed" else "bad", "mlld", row["title"], status, body))
        elif kind == "outcome":
            out.append(code_block(row["output"], "text") if markdown else
                       f'<pre class="out">{html.escape(row["output"])}</pre>')
        elif kind == "transcript_edit":
            note = f"Working context updated · turn {row['turn']}"
            out.append(f"> {note}" if markdown else f'<div class="note">{html.escape(note)}</div>')
        row = following
    if markdown:
        return "\n\n".join([*out, "---", ui.usage_text(stats)]) + "\n"
    return export.html_document(directory, info, cfg, out)


def save(directory, cfg, stats, rows, arg):
    target = Path(arg).expanduser() if arg else Path.cwd() / f"firmhand-{directory.name}.html"
    text = render(directory, cfg, stats, rows, target.suffix.lower() in (".md", ".markdown"))
    return write(target, text)


def write(target, text):
    # History can contain deleted messages. Never overwrite files or follow a destination symlink.
    with open(target, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(text)
    return target
