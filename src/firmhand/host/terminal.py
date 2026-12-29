"""A terminal view of the live chat channel. The launcher owns execution and cancellation."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import re
import shutil
import signal
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.vi_state import InputMode
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, DynamicContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from firmhand import __version__, attachments, brand, connections, inputs, mcp, meter, session, style, tui, ui
from firmhand.runtime import agent, auth, providers
from firmhand.terminal_theme import TerminalTheme

from . import accounts, export, project
from .history import History, HistoryError
from .toolview import ScriptViewer


def clean(value):
    return "".join(c for c in ui.clean(value) if not 128 <= ord(c) <= 159)


def decimal_token(text):
    # mlld arithmetic takes ASCII digits. Preserve leading zeros and the original display text.
    if text and not text.isascii() and text.isdecimal():
        return "".join(str(unicodedata.decimal(c)) for c in text)
    return text


class LinePreview:
    """Keep stdout checkpoint-only and leave the current input line free for steering."""

    def __init__(self):
        self.tail = ""

    def clear(self):
        if self.tail:
            self.tail = ""
            self._draw()

    def _draw(self):
        # Save the input cursor, update the reserved row above it, and restore the cursor.
        print("\0337\033[1A\r\033[2K" + self.tail + "\0338", file=sys.stderr, end="", flush=True)

    def __call__(self, kind, payload):
        if kind in ("usage", "retry", "log"):
            self.clear()
        if kind != "stream":
            return
        event, data = payload["event"], payload["data"]
        if event == "activity" and data["phase"] == "starting":
            self.clear()
        if event != "response.output_text.delta":
            return
        width = max(1, shutil.get_terminal_size().columns - 1)
        text = (self.tail + clean(data["delta"]).replace("\n", " ").expandtabs(4))[-width:]
        if not text:
            return
        if not self.tail:
            print(file=sys.stderr)
        end = tui.get_cwidth(text)
        self.tail = tui.cells(text, max(0, end - width), end + 1)
        self._draw()


def context_items(snapshot):
    if not snapshot:
        return [], ""
    items = snapshot["items"]
    # A failed follow-up may be on disk but not in the committed context. Only preview external edits.
    try:
        raw = snapshot["path"].read_bytes()
        if agent.sha(raw) == snapshot["saved"]:
            return items, ""
        data = json.loads(raw.decode("utf-8"))
        edited = data["items"] if isinstance(data, dict) else data
        if not isinstance(edited, list) or not all(isinstance(item, dict) for item in edited):
            raise ValueError
    except FileNotFoundError:
        return items, ""
    except (OSError, ValueError, KeyError, RecursionError):
        return items, "Unreadable edit · showing the last checkpoint"
    if snapshot["tail"]:
        edited.extend(items[-snapshot["tail"]:])
    return edited, "Pending transcript edit · not yet sent"


def context_line(item):
    # Never dump provider JSON, even if a hand-edited transcript has an unfamiliar shape.
    kind = item.get("type")
    if kind == "function_call_output":
        return "Tool", "[result hidden]"
    if kind == "function_call":
        return "Tool", "[call]"
    if kind == "reasoning":
        return "Model", "[reasoning hidden]"
    role = item.get("role")
    if role not in ("user", "assistant", "developer", "system") or kind not in ("message", None):
        return "Item", "[not displayed]"
    parts = item.get("content")
    if isinstance(parts, str):
        return role.title(), parts
    texts = []
    for part in parts if isinstance(parts, list) else []:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "input_image":
            texts.append("[image]")
        if part.get("type") in ("input_text", "output_text", "text") and isinstance(part.get("text"), str):
            texts.append(part["text"])
    return role.title(), "\n".join(texts)


class ToolGroup(ui.Deferred):
    """Only finished entries belong to scrollback. A manual choice survives newer groups."""

    def __init__(self, console):
        super().__init__(self.render)
        self.console = console
        self.block = None
        self.entries = []
        self.expanded = True
        self.manual = False

    def toggle(self):
        self.expanded = not self.expanded
        self.manual = True
        self.changed()

    def render(self):
        entries = self.entries
        first, last = entries[0].number, entries[-1].number
        numbers = str(first) if first == last else f"{first}–{last}"
        text = ui.summary_text([entry.source for entry in entries], active=False)
        text.style = "tool"
        text.append(f" · {numbers}", style="dim")
        failed = [str(entry.number) for entry in entries if entry.status == "failed"]
        if failed:
            note = "failed" if first == last else f"{len(failed)} failed: {', '.join(failed)}"
            text.append(f" · {note}", style="err")
        if any(entry.status == "outcome unknown" for entry in entries):
            text.append(" · outcome unknown", style="warn")
        prefix = ui.INDENT if self.console.width >= 40 else ui.PIPE + " "
        mark = Text(prefix, style="rule")
        mark.append("▾ " if self.expanded else "▸ ", style="tool")
        indent = Text(prefix + "  ", style="rule")
        result = ui.gutter(self.console, mark, text, indent)
        if self.expanded:
            digits = len(str(last))
            available = self.console.width - len(indent) - digits - 4
            meta = max(len(e.duration) + (3 + len(e.status) if e.status else 0) for e in entries)
            column = min(max(tui.get_cwidth(e.title) for e in entries), max(1, available - meta))
            for entry in entries:
                result.append("\n")
                result.append_text(indent)
                result.append(tui.TEXT_START)
                result.append(f"{entry.number:>{digits}}  ", style="dim")
                title = tui.fit(entry.title, column)
                result.append(tui.pad(title, column) if entry.duration else title, style="tool")
                if entry.duration:
                    result.append("  " + entry.duration, style="dim")
                if entry.status:
                    result.append(" · " + entry.status, style="err" if entry.status == "failed" else "warn")
        return result


class ToolEntry:
    def __init__(self, group, number, data, replay):
        self.group, self.number = group, number
        self.call_id = data["id"]
        self.title = " ".join(clean(data["title"]).split()) or "Run mlld script"
        self.source = clean(data["source"])
        self.output = None
        self.status = "outcome unknown" if replay else "running"
        self.started = None if replay else time.time()
        self.duration = self.exit_status = ""

    def finish(self, data):
        self.output = clean(data["output"])
        self.status = "failed" if data["failed"] else ""
        # The result trailer is also available on replay, where no local clock was running.
        tail = self.output.rstrip().rpartition("\n")[2]
        match = re.fullmatch(r"\[(exit -?\d+), (\d+(?:\.\d+)?s)(?:, .*)?\]", tail)
        if match:
            self.exit_status, self.duration = match.groups()
        elif self.started is not None:
            self.duration = f"{max(0, time.time() - self.started):.1f}s"


class ResumeScreen:
    """Keep the chat off screen and its bindings inactive until the complete timeline is ready."""

    def __init__(self, host):
        self.host = host
        self.started = time.monotonic()
        self.done = threading.Event()
        self.stage = "Opening session"
        self.details = ""
        self.finished = ()
        self.count = ""
        app = host.app
        self.chat = app.layout, app.key_bindings
        keys = KeyBindings()

        @keys.add(Keys.Any, eager=True)
        def discard(event):
            pass

        @keys.add("escape", eager=True)
        @keys.add("c-c", eager=True)
        @keys.add("c-d", eager=True)
        def cancel(event):
            if not event.app.is_done:
                event.app.exit()

        header = tui.ScreenLog()
        console = Console(file=header, force_terminal=True, highlight=False, emoji=False)

        def resize(width):
            console.width = width
            header.splice(0, "", whole=True)
            drawn = not console.options.ascii_only and width >= brand.WIDTH + 24
            console.print(*brand.banner(host.palette, __version__, [], drawn), sep="\n", no_wrap=True)

        header.on_width = resize
        activity = Window(FormattedTextControl(self.activity, focusable=True), height=1, always_hide_cursor=True)
        app.layout = Layout(HSplit([
            ConditionalContainer(HSplit([header.window()], height=6),
                                 filter=Condition(lambda: app.output.get_size().rows >= 13)),
            Window(FormattedTextControl(self.summary), wrap_lines=True),
            Window(char="─", height=1, style="class:rule"),
            activity,
            Window(char="─", height=1, style="class:rule"),
            Window(FormattedTextControl([("class:dim", "  Esc to cancel · Ctrl-D to quit")]), height=1),
        ]), focused_element=activity)
        app.key_bindings = keys

    def cancelled(self):
        return self.host.closed.is_set()

    def verifying(self, turn):
        parts = [f"{turn} turn{'s' if turn != 1 else ''}"] if type(turn) is int else []
        with contextlib.suppress(OSError):
            folder = self.host.directory / ".llm" / "tapes" / "history"
            size = sum(path.stat().st_size for path in folder.glob("*.tape.jsonl"))
            if size:
                parts.append(ui.size_text(size) + " of history")
        self.details = " · ".join(parts)
        self.stage = "Verifying session history"
        self.host.app.invalidate()

    def verified(self):
        self.finished = ("Session history verified",)
        self.stage = "Reconstructing conversation"
        self.host.app.invalidate()

    def reconstructed(self):
        self.finished += ("Conversation reconstructed",)
        self.stage = "Checking session settings"
        self.host.app.invalidate()

    def summary(self):
        title = "Resuming session " + (self.host.session_id or "…")
        rows = [("class:title", "  " + title), ("class:dim", "\n  " + self.details + "\n")]
        for label in self.finished:
            rows += [("class:accent", "\n  ✓ "), ("class:dim", label)]
        if time.monotonic() - self.started >= 10:
            rows.append(("class:dim", "\n  Large sessions can take a while to restore."))
        return rows

    def activity(self):
        now = time.monotonic()
        tail = self.count + "  ·  " + tui.duration(now - self.started)
        room = self.host.editor._width() - len(tail) - 4
        label = tui.fit(self.stage + "…", max(1, room))
        return [*ui.shimmer(" ● " + label, now, self.host.palette, self.host.renderer.theme), ("class:dim", tail)]

    def reveal(self):
        # Change focus, layout and key bindings together on the terminal's event loop.
        app = self.host.app
        app.layout, app.key_bindings = self.chat
        self.host.resume = None
        app.invalidate()
        self.done.set()


class Composer(tui.InputArea):
    """The shared editor stays open across submissions, including while a script is running."""

    shortcuts = [row for row in tui.SHORTCUTS if row[0] not in ("esc esc", "ctrl+r", "ctrl+o")]
    shortcuts += [("ctrl+o", "toggle script group"), ("alt+o", "inspect script")]

    credentials = {"/login": "sign in or configure a provider", "/logout": "remove a saved credential",
                   "/accounts": "choose a saved account or provider"}
    preferences = {name: ui.COMMANDS[name] for name in ("/thinking", "/theme", "/vim", "/mouse")}
    navigation = {"/resume": "alias for /sessions", "/sessions": "switch conversations",
                  "/new": "start a new conversation", "/fork": "branch at a completed turn",
                  "/rename": "name this conversation"}
    groups = [
        ("Conversation", {"/context": "view the working transcript",
                          "/tool": "inspect latest or /tool N · /tool N-M toggles a group",
                          "/copy": ui.COMMANDS["/copy"], "/export": ui.COMMANDS["/export"]}),
        ("Model", {"/model": "switch model", "/provider": "switch provider", "/effort": "change reasoning effort"}),
        ("Project", {"/skills": ui.COMMANDS["/skills"], "/mcp": "list configured MCP servers"}),
        ("Session", {"/quit": ui.COMMANDS["/quit"], **navigation,
                     "/status": ui.COMMANDS["/status"], "/usage": ui.COMMANDS["/usage"], "/help": "commands and keys"}),
        ("Accounts", credentials),
        ("Display and input", preferences),
    ]
    commands = {key: value for _, group in groups for key, value in group.items()}

    def __init__(self, host, *, vim):
        super().__init__(host, vim=vim, commands=self.commands, files=inputs.FileIndex(Path.cwd()),
                         history=InMemoryHistory(), style=style.pt_style(host.palette), log=host.log)
        self.buffer.read_only = Condition(lambda: bool(host.loading or host.picker or host.switch))
        self.viewer = ScriptViewer(self.app, host.tools)

    def _pane(self, log):
        chat, preview = log.window(), self.host.preview.window()
        picker = Window(FormattedTextControl(self.host._picker))
        current = DynamicContainer(lambda: picker if self.host.picker else preview if self.host.viewing else chat)
        progress = Window(FormattedTextControl(self._shell_progress), dont_extend_height=True, wrap_lines=False)
        answer = Window(FormattedTextControl(self._answer), dont_extend_height=True, wrap_lines=False)
        live = Condition(lambda: bool(self.host.provisional and not (
            self.host.viewing or self.host.picker or self.host.log.offset)))
        return HSplit([current, ConditionalContainer(answer, filter=live),
                       ConditionalContainer(progress, filter=Condition(lambda: bool(self.host.shell)))])

    def _answer(self):
        # Preview outside scrollback: only accepted text is rendered as Markdown, copied or replayed.
        width = max(1, self._width() - 4)
        rows = max(1, self.app.output.get_size().rows // 2)
        tail = self.host.provisional[-width * rows:]
        lines = Text(tail.expandtabs(4)).wrap(self.host.console, width)
        return [("", "\n".join("│  " + line.plain for line in lines[-rows:]))]

    def _shell_progress(self):
        job = self.host.shell
        if not job:
            return []
        label = job.command.splitlines()[0][:48]
        out = [("class:prompt.shell", " ! "), ("", "Running " + clean(label)), ("class:dim", " · Esc stops shell")]
        rows = max(3, self.app.output.get_size().rows - 12) if job.expanded else tui.TAIL_LINES
        for line in ui.tail_lines(inputs.shown_so_far(job.output), rows):
            out.extend([("", "\n"), ("class:dim", "   " + tui.fit(clean(line).expandtabs(4), self._width() - 4))])
        return out

    def _animate(self):
        # A session switch disposes of this editor. Never retain the previous chat in a redraw thread.
        while not self.host.closed.wait(1 / 30 if self.host.busy else 0.1):
            if self.host.busy:
                self.app.invalidate()

    def _hints(self):
        if self.host.shell:
            return [("class:dim", "Esc stops the shell · Ctrl-O shows more")]
        if self.host.viewing and not self.finding:
            return [("class:dim", "Esc back · snapshot frozen until closing")]
        return super()._hints()

    def _accept_menu(self):
        insert = self.menu[self.menu_at][0]
        if insert.startswith("@") and insert.endswith(" "):
            path = insert[1:-1]
            if inputs.image_path(path, self.host.cwd):
                token = self.host.on_paste(path)
                if token.startswith("[Image #"):
                    word = self.buffer.document.text_before_cursor.split()[-1]
                    self.buffer.delete_before_cursor(len(word))
                    self.buffer.insert_text(token)
                    return token
        return super()._accept_menu()

    def _submit(self):
        host, buf = self.host, self.buffer
        draft = buf.text.rstrip()
        text = draft.lstrip()
        if not text or self.finding or host.loading or host.switch or host.picker:
            return
        if host.shell:
            self.flash("Wait for the shell or press Esc to stop it")
            return
        name = text.split(maxsplit=1)[0]
        command = ui.ALIASES.get(name, name)
        command = command if command in self.commands else None
        slash = name.startswith("/")
        path = slash and "/" in name[1:]
        bangs = 2 if draft.startswith("!!") else int(self.shell_mode())
        plan = host._plan("submit", command=command, hasArgument=text != name, slash=slash, path=path, bangs=bangs)
        match plan:
            case {"action": ("warn" | "hint") as action, "text": str(note)}:
                if plan.get("clear") and command in self.credentials:
                    buf.reset()
                host.renderer.notice(clean(note), "warn" if action == "warn" else "dim")
                return
            case {"action": "prompt", "history": True} if not bangs and (not slash or path) and not host.needs_login:
                self._remember(draft, literal=True)
                buf.reset()
                self._text_changed()
                self._queue(text, draft)
                return
            case {"action": "shell", "share": bool(share), "history": bool(recall)} if bangs:
                # A malformed plan must never make private input shareable or eligible for recall.
                if share == recall == (bangs == 1):
                    if recall:
                        self._remember(draft, literal=False)
                    buf.reset()
                    self._text_changed()
                    host.start_shell(text[bangs:], share)
                    return
            case {"action": str(action)} if command:
                buf.reset()
                self._text_changed()
                self._command(action, command, text[len(name):].strip())
                return
        if command in self.credentials:
            buf.reset()
        host.renderer.notice("Could not process local command." if command else "Could not process input.", "warn")

    def _remember(self, draft, *, literal):
        # A literal prompt must stay literal on recall, even after expanding a pasted block.
        kept = self.host.for_history(draft).rstrip()
        if literal and kept.startswith("!"):
            kept = " " + kept
        history = self.buffer.history
        previous = history.get_strings()
        if kept and (not previous or previous[-1] != kept):
            history.append_string(kept)

    def _command(self, action, command, arg):
        host = self.host
        if action == "navigation" and command in self.navigation:
            raw = " ".join(arg.split()) or None
            host._dispatch("navigation", command=command, argument=decimal_token(raw),
                           display=clean(raw).strip() if raw else None)
        elif action == "quit" and command == "/quit":
            self.app.exit()
            if host.busy:
                host.interrupt()
        elif action == "target" and command in ("/model", "/provider", "/effort"):
            host._choose(command, *arg.split())
        elif action == "credentials" and command in self.credentials and not arg:
            host.viewing = False
            host.loading = True
            self.app.exit(result=command)
        elif action == "preference" and command in self.preferences:
            host._preference(command, arg)
        elif action == "local":
            host._local(command, arg)
        elif action == "context":
            host._toggle_context()
        elif action == "tool":
            host._tool_command(arg)
        else:
            host.renderer.notice("Could not process local command.", "warn")

    def _queue(self, text, draft):
        host = self.host
        host.viewing = False
        host.waiting = False
        expanded, images, labels, problems = host.compose(text)
        for problem in problems:
            host.renderer.notice(clean(problem), "warn")
        message = attachments.Message(expanded, tuple(data for _, data in images), tuple(labels))
        host.messages.put(Queued(message, draft, host.images, host.image_paths, host.pastes))
        host.images, host.image_paths, host.pastes = {}, {}, {}
        host.log.bottom()

    def _bindings(self):
        keys = super()._bindings()
        host = self.host
        picking = Condition(lambda: bool(host.picker))
        typing = Condition(lambda: not self.finding)

        filtering = Condition(lambda: host.picker_kind == "/model")

        # Literal search bindings take precedence over Keys.Any, even in the picker.
        @keys.add("n", filter=filtering)
        @keys.add("N", filter=filtering)
        @keys.add(Keys.Any, filter=filtering)
        def filter_model(event):
            if event.data.isprintable() and not event.data.isspace():
                host._filter_models(host.query + event.data)

        @keys.add("backspace", filter=filtering)
        def shorten(event):
            host._filter_models(host.query[:-1])

        @keys.add("up", filter=picking)
        @keys.add("down", filter=picking)
        def select(event):
            delta = -1 if event.key_sequence[0].key == "up" else 1
            host.selected = (host.selected + delta) % len(host.picker)

        @keys.add("enter", filter=picking)
        def open_session(event):
            if host.picker_kind:
                host._accept_choice(host.picker[host.selected][0])
                return
            target = host.picker[host.selected]["id"]
            host.picker = []
            host._dispatch("navigation", selected=target)

        # Let the shared Vim bindings leave insert mode before Esc can clear a draft or stop a script.
        vi_insert = Condition(lambda: self.vim and self.app.vi_state.input_mode == InputMode.INSERT)
        pane = Condition(lambda: host.viewing or bool(host.picker))

        @keys.add("c-c", filter=picking)
        @keys.add("escape", filter=typing & (pane | ~vi_insert))
        def back(event):
            if host.picker and host.picker_kind:
                host._accept_choice(None)
            elif host.picker or host.viewing:
                host.picker = []
                host.viewing = False
            elif self.menu_visible() or self.help:
                self.menu_closed, self.help = True, False
            elif host.busy:
                host.interrupt()
            elif self.buffer.text:
                self.clear_input()

        # The original bindings return a modal action by exiting the application. This host stays live.
        @keys.add("c-r", filter=typing)
        def recall(event):
            self.buffer.history_backward()

        @keys.add("escape", "p", filter=typing)
        @keys.add("escape", "P", filter=typing)
        def model(event):
            if not host.picker and not host.shell:
                host._choose("/model")

        @keys.add("escape", "o", filter=typing)
        @keys.add("escape", "O", filter=typing)
        def inspect_script(event):
            if not host.picker and not host.shell:
                host._tool_command()

        running = Condition(lambda: bool(host.shell))

        @keys.add("escape", filter=running, eager=True)
        @keys.add("c-c", filter=running)
        @keys.add("c-d", filter=running)
        def stop_shell(event):
            host.shell.task.cancel()

        @keys.add("c-o", filter=running)
        def expand_shell(event):
            host.shell.expanded = not host.shell.expanded

        return keys


class ShellJob:
    """Only a submitted composer command can start a local shell, never a queued model message."""

    def __init__(self, host, command, share):
        self.command = command
        self.output = []
        self.expanded = False
        self.process = None
        self.lock = threading.Lock()
        self.cancelled = False
        self.task = host.app.create_background_task(self.run(host, share))
        self.task.add_done_callback(lambda _: host.shell_finished())

    def started(self, process):
        # Esc can arrive while the executor is still spawning bash. Exactly one thread stops the group.
        with self.lock:
            if not self.cancelled:
                self.process = process
                return
        inputs.stop_shell(process)

    async def run(self, host, share):
        try:
            limit = int(host.cfg.get("tool_output_max_chars") or 40000)
            rc, output = await asyncio.to_thread(inputs.run_shell, self.command, host.cwd, limit,
                                                 started=self.started, output=self.output)
        except asyncio.CancelledError:
            with self.lock:
                self.cancelled = True
                process = self.process
            if process:
                await asyncio.to_thread(inputs.stop_shell, process)
            raise
        except (OSError, ValueError):
            host.renderer.notice("Could not run the shell command.", "warn")
            return
        host.renderer.shell(self.command, rc, clean(output))
        if share:
            result = dict(command=self.command, output=output.rstrip(), exit=rc)
            host.messages.put(attachments.Message("", shared=result))
            later = "at its next step" if host.busy else "with your next message"
            host.renderer.info(Text(f"The model will see this output {later} (!! runs without sharing).", style="dim"))


@dataclass
class Queued:
    # Up must restore editable placeholders until the driver claims this submission.
    message: attachments.Message
    draft: str
    images: dict
    paths: dict
    pastes: dict


class Inbox(queue.Queue):
    """The editor can reclaim a steering message only until the launcher takes it."""

    def pending(self):
        with self.mutex:
            return [entry.draft for entry in self.queue if isinstance(entry, Queued)]

    def take_back(self):
        with self.mutex:
            if self.queue and isinstance(self.queue[-1], Queued):
                return self.queue.pop()
            return None


class Terminal(ui.PasteBuffer):
    BROWSE = object()

    def __init__(self, sessions, *, binary=None, resuming=False, provider="ChatGPT", store=None, config=None,
                 first=None):
        super().__init__(Path.cwd())
        self.store = store
        self.needs_login = False
        self.sessions = sessions
        self.controller = History(binary or os.environ.get("FIRMHAND_MLLD_BIN", "mlld"), project())
        self.loading = False
        self.picker = []
        self.picker_kind = None
        self.selected = self.turn = 0
        self.switch = None
        # The terminal can receive input before the main thread enters its first prompt.
        self.waiting = not resuming
        settings = session.load_settings()
        self.theme_setting = settings.get("theme") if settings.get("theme") in style.THEMES else "auto"
        self.terminal_theme = None
        theme = style.detect(self.theme_setting)
        tui.mouse_capture[0] = settings.get("mouse", True) is not False
        self.palette = palette = style.PALETTES[theme]
        self.log = tui.ScreenLog()
        options = dict(force_terminal=True, theme=style.rich_theme(palette), markup=False, highlight=False, emoji=False)
        self.console = Console(file=self.log, **options)
        self.working = None
        self._viewing = False
        self.preview = tui.ScreenLog()
        self.context = Console(file=self.preview, **options)
        self.context.push_theme(style.rich_theme(palette))
        self.context_log = tui.LogConsole(self.context, self.preview)
        self.scrollback = tui.LogConsole(self.console, self.log)
        self.tools = []
        self.replies = []
        self.provisional = ""
        self.stats = dict.fromkeys(("input_tokens", "cached_tokens", "output_tokens", "model_calls", "tool_calls",
                                    "last_context_tokens", "transcript_edits", "cost_usd"), 0)
        self.renderer = ui.Renderer(self.console, thinking=settings.get("show_thinking"), live=True, theme=theme)
        self.renderer.logc = self.scrollback
        self.messages = Inbox()
        if first is not None:
            # argv is literal prompt text, never an editor command or a shell shortcut.
            self.waiting = False
            self.messages.put(Queued(attachments.Message(first), first, {}, {}, {}))
        self.shell = None
        self.directory = None
        self.provider = provider
        self.model = ""
        self.level = self.window = None
        self.held = []
        self.stage_closed = threading.Event()
        self.stage_closed.set()
        self.cfg = config if config is not None else session.new_config(Path.cwd(), interactive=False)
        if not resuming:
            self.configure(self.cfg["model"], self.cfg.get("reasoning_effort"), self.cfg.get("context_window"))
        self.busy = self.stopping = False
        self.turn_t0 = 0.0
        self.ready = threading.Event()
        self.closed = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="terminal")
        self.editor = Composer(self, vim=settings.get("editor_mode") == "vim")
        self.app = self.editor.app
        self.resume = ResumeScreen(self) if resuming else None
        self.log.on_change = self.app.invalidate
        self.preview.on_copy = self.log.on_copy
        self.banner = ui.Deferred(self._welcome)
        self.console.print(self.banner, overflow="ellipsis", no_wrap=True)
        self.renderer.printed = True

    def _welcome(self):
        drawn = not self.console.options.ascii_only and self.console.width >= brand.WIDTH + 24
        room = max(1, self.console.width - (brand.WIDTH + 6 if drawn else 3))
        where = clean(ui.short_path(Path.cwd()))
        if tui.get_cwidth(where) > room:
            where = "…" + tui.cells(where, tui.get_cwidth(where) - room + 1, tui.get_cwidth(where))
        label = " · ".join(filter(None, (self.model, self.provider, "mlld")))
        lines = [Text(tui.fit(label, room), style="dim"), Text(where, style="dim")]
        return Group(*brand.banner(self.palette, __version__, lines, drawn=drawn))

    def configure(self, model, effort, window):
        self.model = clean(model) + (" · " + clean(effort) if effort else "")
        self.window = window

    @property
    def viewing(self):
        return self._viewing

    @viewing.setter
    def viewing(self, value):
        self._viewing = value
        self.editor.log = self.preview if value else self.log

    @property
    def queued(self):
        return self.messages.pending()

    def take_back(self):
        entry = self.messages.take_back()
        if entry is not None:
            self.images, self.image_paths, self.pastes = entry.images, entry.paths, entry.pastes
            return entry.draft
        return None

    def start_shell(self, text, share):
        command = self.expand_pastes(text).strip()
        self.images, self.image_paths, self.pastes = {}, {}, {}
        if command:
            self.viewing = False
            self.log.bottom()
            self.shell = ShellJob(self, command, share)

    def shell_finished(self):
        if self.shell.task.cancelled():
            self.renderer.notice("Shell stopped. Output not shared.", "warn")
        self.shell = None
        self.app.invalidate()

    def activity(self):
        result = None
        if self.renderer.phase == "results" and self.tools:
            entry = self.tools[-1]
            result = entry.title, entry.duration
        return self.renderer.activity(self.turn_t0, self.stopping, [clean(t) for t in self.queued], result=result)

    def footer_parts(self):
        return self.model, self.level, ui.footer_cost(self.stats)

    def image_budget(self):
        return attachments.budget(self.cfg)

    def flash(self, text):
        self.editor.flash(clean(text))

    def expand_last(self):
        if self.picker:
            return
        if self.renderer.last_output:
            self.renderer.expand_last()
            return
        with self.scrollback.lock:
            if self.tools and self.tools[-1].group.entries:
                self.tools[-1].group.toggle()
            else:
                self.flash("No completed scripts in this group yet.")

    def interrupt(self):
        if not self.stopping:
            self.stopping = True
            os.kill(os.getpid(), signal.SIGINT)

    def set_target(self, label, cfg):
        self.provider = label
        self.cfg = cfg
        self.configure(cfg["model"], cfg.get("reasoning_effort"), cfg.get("context_window"))
        self.banner.changed()
        self.app.invalidate()

    def _appearance(self, name):
        if self.theme_setting == "auto":
            style._asked[:] = [name]
            self._apply_theme(name)

    def _apply_theme(self, name):
        if self.renderer.theme == name:
            return
        with self.scrollback.lock:
            self.renderer.set_theme(name)
            self.palette = self.renderer.p
            self.scrollback.redraw_from(0, preserve_view=True)
        with self.context_log.lock:
            self.context.pop_theme()
            self.context.push_theme(style.rich_theme(self.palette))
            self.context_log.redraw_from(0, preserve_view=True)
        self.app.style = style.pt_style(self.palette)
        self.app.invalidate()

    def _preference(self, command, arg):
        self.log.bottom()
        if command == "/thinking":
            facts = dict(choices=ui.Renderer.THINKING, current=self.renderer.thinking)
        elif command == "/theme":
            facts = dict(choices=style.THEMES, current=self.theme_setting)
        else:
            facts = dict(enabled=self.editor.vim if command == "/vim" else tui.mouse_capture[0])
        self._dispatch("preference", command=command, argument=arg, **facts)

    def _save_preference(self, command, value, note):
        # Restrict writes to the requested UI setting, never an arbitrary config key from a plan.
        keys = {"/thinking": "show_thinking", "/theme": "theme", "/vim": "editor_mode", "/mouse": "mouse"}
        try:
            session.save_setting(keys[command], value)
        except (OSError, session.SettingsError):
            self.renderer.notice(f"Could not save {command}. Check config.json.", "warn")
            return
        if command == "/thinking":
            self.renderer.thinking = value
        elif command == "/theme":
            self.theme_setting = value
            if value != "auto":
                self._apply_theme(value)
            if self.terminal_theme:
                self.terminal_theme.set_auto(value == "auto")
                if value == "auto":
                    self.terminal_theme.refresh()
        elif command == "/vim":
            self.editor.set_vim(value == "vim")
        else:
            tui.mouse_capture[0] = value
        self.renderer.notice(clean(note))
        self.app.invalidate()

    def _local(self, command, arg):
        self.viewing = False
        self.log.bottom()
        words = [decimal_token(part) for part in arg.split()] if command == "/copy" else []
        plan = self._plan("local", command=command, hasArgument=bool(arg), words=words, count=len(self.replies))
        match plan:
            case {"action": "hint", "text": str(text)}:
                self.renderer.notice(clean(text))
            case {"action": "copy", "index": int(index), "code": bool(code), "label": str(label)} if command == "/copy":
                self._copy(self.replies[index], code, label)
            case {"action": "export"} if command == "/export":
                self.waiting = False
                self.loading = True
                self.messages.put((command, arg))
            case {"action": "display"}:
                self._display(command)
            case _:
                self.renderer.notice("Could not process local command.", "warn")

    def _display(self, command):
        if command == "/help":
            start = self.log.mark()
            self.renderer.info(ui.Deferred(lambda: ui.command_help(self.console.width, Composer.groups,
                                                                    Composer.shortcuts)))
            if not self.busy:
                self.log.show_line(start)
        elif command == "/skills":
            skills = session.skills(self.cwd, project=session.trust(self.cwd) is True)
            grid = Table.grid(padding=(0, 2))
            for skill in skills:
                grid.add_row(Text(clean(skill["name"]), style="accent"), Text(clean(skill["description"])))
            self.renderer.info(grid if skills else Text("No skills. See `firmhand skills`.", style="dim"))
        elif command == "/mcp":
            # Only names: URLs and command arguments may contain secrets. Never start a server just to list it.
            names = sorted(clean(name) for name in mcp.servers(session.load_settings()))
            message = "MCP servers: " + ", ".join(names) if names else "No MCP servers."
            self.renderer.info(Text(message + " See `firmhand mcp --help`."))
        elif command == "/status":
            self._status()
        elif command == "/usage":
            self.renderer.info(Text(ui.usage_text(self.stats)))
            if self.provider == "ChatGPT":
                self.renderer.notice("ChatGPT plan usage: " + auth.USAGE_URL)

    def _status(self):
        m = self.stats
        used = m["last_context_tokens"]
        context = f"{used:,} tokens"
        if self.window:
            context += f" of {self.window:,} ({100 * used / self.window:.0f}%)"
        credentials = "API key" if self.cfg.get("api_key_env") and self.cfg.get("auth") != "none" else "none"
        if self.provider == "ChatGPT":
            credentials = "ChatGPT subscription"
        elif self.provider == providers.COPILOT:
            credentials = "GitHub Copilot"
        grid = Table.grid(padding=(0, 3))
        grid.add_column(style="dim", no_wrap=True)
        grid.add_column()
        grid.add_row("Model", Text(f"{self.model} · {clean(self.cfg['provider'])}"))
        grid.add_row("Credentials", "Sign-in required · /login" if self.needs_login else credentials)
        grid.add_row("Context", context)
        grid.add_row("Activity", f"{m['tool_calls']:,} tool calls · {m['transcript_edits']:,} context edits")
        grid.add_row("Usage", ui.usage_text(m))
        grid.add_row("Session", Text(clean(ui.short_path(self.directory)) if self.directory else "not started"))
        self.renderer.info(grid)

    def _copy(self, text, code, label):
        if not code:
            self._clipboard(text, label)
            return
        blocks = ui.code_blocks(text)
        if not blocks:
            self.renderer.notice("No code block in that reply.")
        elif len(blocks) == 1:
            self._clipboard(blocks[0][1], "code block")
        else:
            self.selected = 0
            self.picker_kind = "/copy"
            self.picker_title = "Copy which code block?"
            self.picker = [(body, tui.fit((clean(body).strip().splitlines() or [""])[0], 70), clean(lang) or "text")
                           for lang, body in blocks]

    def _clipboard(self, text, label):
        try:
            tui.copy_to_clipboard(text, self.app.output)
        except OSError:
            self.renderer.notice("Cannot access the clipboard.", "warn")
        else:
            self.renderer.notice(f"Copied {label} ({len(text):,} characters).", "ok")

    def _export(self, arg):
        try:
            target = export.save(self.directory, self.cfg, self.stats, self.export_rows(), arg)
        except FileExistsError:
            return "File already exists. Choose a new path with /export PATH."
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            return "Could not export this session. Check the history and destination."
        return "Saved " + ui.short_path(target)

    def _choose(self, command, *args):
        # Only send displayable catalog data. Connection settings and credentials stay with the launcher.
        menu = {}
        if not args:
            cfg = self.cfg
            if command == "/effort":
                menu = dict(current=cfg.get("reasoning_effort"), values=session.model_efforts(cfg) or [])
            elif command == "/provider":
                menu = dict(current=cfg["provider"], values=list(providers.PROVIDERS))
            else:
                saved = connections.saved_models(cfg) or []
                cache = {} if saved else (session.models_cache().get("models") or {})
                cached = [k for k, v in cache.items() if isinstance(v, dict) and v.get("visibility", "list") == "list"]
                menu = dict(current=cfg["model"], options=list(cfg.get("model_options") or {}), saved=saved,
                            cached=cached, builtins=list(session.CONTEXT_WINDOWS), gateway=bool(cfg.get("gateway")))
        self._dispatch("target", command=command, args=args, menu=menu)

    def _filter_models(self, query):
        self.query = query
        rows = [row for row in self.all_models if query.casefold() in row[0].casefold()]
        if query and not any(row[0] == query for row in rows):
            rows.append((query, f"Use “{query}”", "unlisted model"))
        self.selected = 0
        self.picker = rows

    def _accept_choice(self, value):
        kind = self.picker_kind
        self.picker_kind = None
        self.picker = []
        if kind == "transfer":
            self.messages.put(value is True)
        elif kind in Composer.preferences:
            if value is not None:
                self._preference(kind, value)
        elif kind == "/copy":
            if value is not None:
                self._clipboard(value, "code block")
        elif value:
            self._choose(kind, value)

    def confirm_transfer(self, label, address):
        self.selected = 0
        self.picker_title = "Share working context with " + clean(label) + " at " + clean(address) + "?"
        self.picker_kind = "transfer"
        self.picker = [(False, "Cancel", "keep current connection"), (True, "Switch", "send on next prompt")]
        self.app.invalidate()
        return self.messages.get() is True

    def _picker(self):
        size = self.app.output.get_size()
        if self.picker_kind:
            rows = [(name, detail) for _, name, detail in self.picker]
            hint = "↑/↓ choose  ·  Enter select  ·  Esc cancel"
            if self.picker_kind == "/model" and self.query:
                hint += "  ·  filter: " + self.query
            return tui.picker_body(self.picker_title, rows, list(range(len(rows))), self.selected, size.columns,
                                   height=size.rows - 3, hint=hint)
        rows = []
        for row in self.picker:
            status = "current" if row["id"] == self.session_id else clean(str(row["status"]))
            title = " ".join(clean(row["title"]).split())
            detail = f"turn {row['turn']} · {status}"
            if title:
                detail += " · " + row["id"]
            rows.append((title or row["id"], detail))
        return tui.picker_body("Workspace sessions", rows, list(range(len(rows))), self.selected, size.columns,
                               height=size.rows - 3, hint="↑/↓ choose  ·  Enter open  ·  Esc cancel")

    def _plan(self, kind, **event):
        facts = dict(waiting=self.waiting, pending=not self.messages.empty())
        # A broken local command module must not prevent the next ordinary prompt. Use the same trusted
        # snapshot for both calls: the editor thread doesn't inherit the launcher's project ContextVar.
        if kind == "submit":
            facts["needsLogin"] = self.needs_login
            module, function = "input.mld", "submit"
        else:
            facts.update(session=self.session_id, turn=self.turn)
            module, function = "controller.mld", "dispatch"
        source = self.controller.directory / "app" / module
        try:
            result = self.controller.request("call", module=str(source), function=function, noEffects=True,
                                             args=dict(event=dict(kind=kind, **event), facts=facts), timeout_s=2)
            return result.get("value") if isinstance(result, dict) else None
        except (HistoryError, OSError):
            return None

    def _dispatch(self, kind, **event):
        self.viewing = False
        plan = self._plan(kind, **event)
        match plan:
            case {"action": "notice", "text": str(text)}:
                self.console.print(clean(text), style="dim")
            case {"action": "pick", "title": str(title), "rows": list(rows), "selected": at} if 0 <= at < len(rows):
                self.picker_kind = event["command"]
                self.picker_title = clean(title)
                self.selected = at
                self.picker = [(r["value"], clean(r["label"]), clean(r["detail"])) for r in rows]
                if self.picker_kind == "/model":
                    self.query = ""
                    self.all_models = self.picker
            case {"action": "select"} if kind == "target":
                self.waiting = False
                self.loading = True
                self.messages.put((event["command"], *event["args"]))
            case {"action": "warn", "text": str(text)}:
                self.renderer.notice(clean(text), "warn")
            case {"action": "save", "value": value, "note": str(note)} if kind == "preference":
                self._save_preference(event["command"], value, note)
            case {"action": "stay"}:
                return
            case {"action": "browse"} | {"action": "rename", "title": str()}:
                self.waiting = False
                self.loading = True
                self.messages.put(self.BROWSE if plan["action"] == "browse" else ("rename", plan["title"]))
            case {"action": "new"}:
                self.switch = ("new", None)
            case {"action": "fork", "turn": int(turn)}:
                self.switch = ("fork", turn)
            case {"action": "resume", "id": str(target)} if target == event.get("selected"):
                self.switch = ("resume", target)
            case _:
                self.renderer.notice("Could not process local command.", "warn")
        if self.switch:
            self.messages.put(None)

    def _run(self):
        # The agent must stay on the main thread for SIGINT. Only the editor reads the tty.
        try:
            # A fast theme reply can echo onto the shell screen before app.run() enters raw mode.
            self.terminal_theme = TerminalTheme(self.app.input, self.app.output, self._appearance)
            with self.app.input.raw_mode(), contextlib.closing(self.terminal_theme):
                self.terminal_theme.set_auto(self.theme_setting == "auto")
                while True:
                    action = self.app.run(pre_run=self.ready.set, handle_sigint=False, set_exception_handler=False)
                    if action not in Composer.credentials:
                        break
                    if accounts.Dialog(self.store, self).manage(action):
                        self.waiting = False
                        self.messages.put((action,))
                    else:
                        self.loading = False
        except EOFError:
            pass
        except Exception as exc:
            self.error = exc
        finally:
            self.closed.set()
            if self.resume:
                self.resume.done.set()
            self.ready.set()
            self.messages.put(None)

    def __enter__(self):
        self.thread.start()
        self.ready.wait()
        return self

    def __exit__(self, *exc):
        self._wait_stage(cut=True)
        loop = self.app.loop
        if loop and self.app.is_running:
            # The input thread can already be leaving the alternate screen after Ctrl-D.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._stop)
        self.thread.join()
        self.controller.close()
        # InputArea holds the alternate screen across prompts; only the outer host should release it.
        out = self.app.output
        out.quit_alternate_screen()
        out.enable_autowrap()
        out.show_cursor()
        out.flush()
        if self.session_id and not self.switch:
            print(f"Session: {self.session_id}", file=sys.stderr)

        if self.error and not exc[0]:
            raise OSError("Terminal client stopped unexpectedly.") from self.error

    def _stop(self):
        if self.app.future and not self.app.is_done:
            self.app.exit()

    @property
    def session_id(self):
        return self.directory.name if self.directory else None

    def session(self, directory):
        self.directory = directory
        self.app.invalidate()

    def _message(self, text, user=False, labels=()):
        if user:
            self.renderer.user(clean(text), [clean(label) for label in labels])
        else:
            if text.strip():
                self.replies.append(text)
            self.renderer.reply(clean(text))

    def _tool_command(self, target=""):
        selector = " ".join(target.split())
        if len(selector) > 21 or not re.fullmatch(r"[0-9 –-]*", selector):
            selector = "?"
        with self.scrollback.lock:
            count = len(self.tools)
            ranges = []
            if "-" in selector or "–" in selector:
                for entry in self.tools:
                    rows = entry.group.entries
                    if rows and rows[0] is entry:
                        ranges.append([entry.number, rows[-1].number])
        # Never hold the renderer lock across an RPC. A running group can grow while the request is pending.
        plan = self._plan("local", command="/tool", count=count, selector=selector, ranges=ranges)
        with self.scrollback.lock:
            match plan:
                case {"action": "hint", "text": str(text)}:
                    self.flash(clean(text))
                case {"action": "inspect", "index": int(i)} if 0 <= i < count:
                    self.editor.viewer.open(self.tools[i])
                case {"action": "toggle", "index": int(i), "last": int(last)} if 0 <= i < count:
                    group = self.tools[i].group
                    if [i + 1, last] in ranges and group.entries[-1].number == last:
                        group.toggle()
                        self.log.show_line(self.scrollback.starts[group.block])
                    else:
                        self.flash("Use the ID range shown beside a script group.")
                case _:
                    self.flash("Could not process local command.")

    def _publish_tool(self, entry):
        group = entry.group
        group.entries.append(entry)
        if group.block is None:
            self.renderer.gap("tool")
            group.block = self.scrollback.mark()
            self.console.print(group, no_wrap=True, crop=False)
        else:
            group.changed()

    def _tool_event(self, kind, data, replay=False):
        # Dispatch is serial. A skipped call has a result but no script; never attach it to a previous one.
        with self.scrollback.lock:
            self.renderer.last_output = None
            entry = self.tools[-1] if self.tools else None
            if kind == "script":
                # Only visible prints split a run. A new model request alone doesn't start another block.
                group = entry.group if entry else None
                if group is None or group.block is None or group.block + 1 != self.scrollback.mark():
                    if group and group.expanded and not group.manual:
                        group.expanded = False
                        group.changed()
                    group = ToolGroup(self.console)
                entry = ToolEntry(group, len(self.tools) + 1, data, replay)
                self.tools.append(entry)
                if replay:
                    # Interrupted histories can end without a matching outcome.
                    self._publish_tool(entry)
                else:
                    self.renderer.tool = ("mlld", {"source": entry.title})
                    self.renderer.phase, self.renderer.phase_t0 = "tool", entry.started
                return
            if entry and entry.call_id == data["id"] and entry.output is None:
                entry.finish(data)
                if replay:
                    entry.group.changed()
                else:
                    self.renderer.tool = None
                    self.renderer.phase, self.renderer.phase_t0 = "results", time.time()
                    self._publish_tool(entry)
            elif data["output"].startswith("Not started:"):
                self.console.print("    Script not started", style="warn")
            else:
                self.console.print("    Call rejected", style="err")

    def resume_prompt(self, restored):
        first = True
        progress = self.resume
        timeline = restored["timeline"]
        progress.stage = "Restoring messages"
        for index, row in enumerate(timeline):
            if progress.cancelled():
                return None
            progress.count = f"  {index} / {len(timeline)}"
            kind = row["kind"]
            if kind == "user":
                text = export.prompt_text(row["text"], first)
                first = False
                count = row.get("images", 0)
                labels = [f"{count} image{'s' if count != 1 else ''}"] if count else []
                self._message(text, user=True, labels=labels)
            elif kind == "assistant":
                self._message(row["text"])
            elif kind in ("script", "outcome"):
                self._tool_event(kind, row, replay=True)
            elif kind in ("notice", "transcript_edit", "summary"):
                self.event(kind, row)
        if restored["unfinished"]:
            self.console.print("  Unfinished turn · check the workspace before continuing", style="warn")
        self.event("usage", restored["meta"])
        self.turn = restored["fork_turn"]
        self.renderer.close_turn(Text("End of saved history", style="dim"))
        progress.count = f"  {len(timeline)} / {len(timeline)}"
        loop = self.app.loop
        if loop and not progress.cancelled():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(progress.reveal)
        progress.done.wait()
        return None if progress.cancelled() else self.prompt()

    def _toggle_context(self):
        if self.viewing:
            self.viewing = False
            return
        self.context_log.clear()
        self.context.print("Working context · local snapshot", style="accent.bold")
        items, notice = context_items(self.working)
        if notice:
            self.context.print(notice, style="warn")
        if not items:
            self.context.print("No messages in working context.", style="dim")
        for item in items:
            label, text = context_line(item)
            self.context.print(Text.assemble((label + "  ", "dim"), clean(text)))
        self.viewing = True

    def prompt(self, answer=None):
        self._wait_stage(cut=not answer)
        self._clear_preview()
        if answer:
            self._message(answer)
        if self.busy:
            if answer:
                elapsed = tui.duration(time.time() - self.turn_t0)
                self.renderer.close_turn(Text(f"Worked for {elapsed}", style="dim"))
            else:
                self.renderer.interrupted()
        self.renderer.tool = None
        self.busy = self.stopping = False
        self.waiting = True
        self.app.invalidate()
        # If the last tool boundary has passed, a shell result waits for a real submission instead of
        # starting a new model turn. It never becomes an editable draft or crosses into another chat.
        shared = []
        entry = self.messages.get()
        while entry is self.BROWSE or isinstance(entry, (tuple, attachments.Message)):
            if isinstance(entry, attachments.Message):
                shared.append(entry.shared or entry.text)
                entry = self.messages.get()
                continue
            if entry is self.BROWSE:
                self.selected = 0
                self.picker = self.sessions()
                if not self.picker:
                    self.console.print("No saved sessions in this workspace.", style="dim")
            else:
                if entry[0] == "/export":
                    message = self._export(entry[1])
                elif entry[0] == "rename":
                    message = self.rename(entry[1])
                else:
                    message = self.change_target(*entry)
                self.console.print(clean(message), style="dim")
                if self.closed.is_set():
                    return None
            self.loading = False
            self.waiting = True
            self.app.invalidate()
            entry = self.messages.get()
        self.waiting = False
        if entry is not None:
            self.turn_t0 = time.time()
            self.renderer("model_call", {})
            self.busy = True
            message = entry.message
            self._message(message.text, user=True, labels=message.labels)
            if shared:
                return attachments.Message(message.text, message.images, message.labels, tuple(shared))
            return message
        return None

    def steering(self):
        messages = []
        while True:
            try:
                entry = self.messages.get_nowait()
            except queue.Empty:
                break
            if entry is None:
                self.messages.put(None)
                break
            messages.append(entry if isinstance(entry, attachments.Message) else entry.message)
        return messages

    def interrupted(self):
        self._wait_stage(cut=True)
        self._clear_preview()
        self.viewing = False
        with self.scrollback.lock:
            if self.tools and self.tools[-1].status == "running":
                # A cut connection may never deliver an outcome. Match how the incomplete tape replays.
                entry = self.tools[-1]
                entry.status = "outcome unknown"
                self.renderer.tool = None
                self._publish_tool(entry)
        if self.steering():
            self.console.print("Pending messages discarded. Send a new message to continue.", style="warn")

    def failed(self, error):
        self.interrupted()
        self.renderer.retrying = self.renderer.call_state = None
        self.renderer.settle(finished=False)
        self.renderer.close_turn(Text(clean(error), style="err"))
        self.busy = False

    def _wait_stage(self, *, cut):
        if not self.stage_closed.is_set():
            if cut:
                self.editor.slam = None
            self.stage_closed.wait(meter.TOTAL / meter.FPS + 1)

    def _release_stage(self):
        # The animation ticker runs on its own thread. Flush the edit before any later tool or reply.
        with self.scrollback.lock:
            held, self.held = self.held, []
            try:
                for kind, data in held:
                    self._render_event(kind, data)
            finally:
                self.stage_closed.set()

    def event(self, kind, data):
        with self.scrollback.lock:
            if kind == "transcript_edit" and self.window and data.get("tokens_after_est") is not None:
                before = self.level
                self.level = min(1.0, data["tokens_after_est"] / self.window)
                if (not self.held and not data.get("viewed") and before is not None
                        and abs(self.level - before) > 0.005):
                    self.held.append((kind, data))
                    self.stage_closed.clear()
                    self.editor.play_slam(before, self.level, ui.edit_note(data),
                                          by_model=data.get("when") != "between turns", on_done=self._release_stage)
                    return
            if self.held and kind not in ("working", "session", "usage"):
                self.held.append((kind, data))
                return
            self._render_event(kind, data)

    def _clear_preview(self):
        self.provisional = ""
        self.renderer.stream_chars = 0

    def _render_event(self, kind, data):
        if kind == "working":
            self.working = data
            self.stats.update(data.get("stats", {}))
        elif kind == "session":
            self.configure(data["model"], data.get("effort"), data.get("window"))
            self.banner.changed()
        elif kind == "stream":
            event, part = data["event"], data["data"]
            self.renderer.retrying, self.renderer.heard = None, True
            if event == "response.output_text.delta":
                delta = part["delta"]
                self.provisional = (self.provisional + clean(delta))[-16384:]
                self.renderer.phase = "writing"
                self.renderer.stream_chars += len(delta)
            elif event == "activity":
                if part["phase"] == "starting":
                    self._clear_preview()
                    self.renderer.phase = "thinking"
                else:
                    self.renderer.phase = part["phase"]
                    self.renderer.stream_chars += part["chars"]
        elif kind == "retry":
            self._clear_preview()
            self.renderer.call_state = None
            self.renderer.retry(data)
        elif kind == "usage":
            self._clear_preview()
            self.stats.update(data)
            self.renderer.retrying = None
            self.renderer.phase, self.renderer.heard = "thinking", True
            self.turn = data["turn"]
            if self.window:
                self.level = min(1.0, (data.get("last_context_tokens") or 0) / self.window)
        elif kind in ("script", "outcome"):
            if kind == "script":
                self.stats["tool_calls"] += 1
            self._tool_event(kind, data)
        elif kind == "skipped":
            self.console.print("    Not started: " + data["reason"], style="warn")
        elif kind == "summary":
            if self.renderer.thinking != "full":
                return
            self.renderer.summary = clean(data["text"])
            self.renderer.settle()
        elif kind == "commentary":
            self._message(data["text"])
        elif kind == "steered":
            self._message(data["text"], user=True, labels=data.get("labels", ()))
        elif kind == "notice":
            self.renderer.notice(clean(data["text"]), "warn")
        elif kind == "transcript_edit":
            if "turn" in data:  # Tape replay has a marker, not live token estimates.
                self.renderer.notice(f"Working context updated · turn {data['turn']}")
            else:
                self.renderer(kind, data)
        else:
            return
        self.app.invalidate()
