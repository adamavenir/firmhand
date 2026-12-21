"""A terminal view of the live chat channel. The launcher owns execution and cancellation."""
from __future__ import annotations

import contextlib
import json
import os
import queue
import signal
import sys
import threading
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Dimension, DynamicContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.widgets import TextArea
from rich.console import Console
from rich.text import Text

from firmhand import session, style, tui, ui
from firmhand.runtime import agent


def clean(value):
    return "".join(c for c in ui.clean(value) if not 128 <= ord(c) <= 159)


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


class ToolEntry(ui.Deferred):
    """A scrollback block that keeps its expansion state across redraws and terminal resizes."""

    def __init__(self, number, block, data, replay):
        super().__init__(self.render)
        self.number, self.block = number, block
        self.call_id = data["id"]
        self.title = " ".join(clean(data["title"]).split()) or "Run mlld script"
        self.source = clean(data["source"])
        self.output = None
        self.status = "outcome unknown" if replay else "running"
        self.expanded = False

    def finish(self, data):
        self.output = clean(data["output"])
        self.status = "failed" if data["failed"] else ""
        self.changed()

    def render(self):
        arrow = "▾" if self.expanded else "▸"
        text = Text.assemble((f"  {arrow} {self.number}  ", "accent"), self.title)
        if self.status:
            text.append("  · " + self.status, style="err" if self.status == "failed" else "dim")
        if self.expanded:
            text.append("\n    Source\n", style="dim")
            text.append("    " + self.source.replace("\n", "\n    "), style="code")
            if self.output is not None:
                text.append("\n    Result\n", style="dim")
                text.append("    " + self.output.replace("\n", "\n    "))
        return text


class Terminal:
    BROWSE = object()

    def __init__(self, sessions, *, resuming=False):
        self.sessions = sessions
        self.loading = False
        self.picker = []
        self.selected = self.turn = 0
        self.switch = None
        # The terminal can receive input before the main thread enters its first prompt.
        self.waiting = not resuming
        palette = style.PALETTES[style.detect()]
        self.syntax = style.syntax_theme(palette)
        self.log = tui.ScreenLog()
        options = dict(force_terminal=True, theme=style.rich_theme(palette), markup=False, highlight=False, emoji=False)
        self.console = Console(file=self.log, **options)
        self.working = None
        self.viewing = False
        self.preview = tui.ScreenLog()
        self.context = Console(file=self.preview, **options)
        self.context_log = tui.LogConsole(self.context, self.preview)
        self.scrollback = tui.LogConsole(self.console, self.log)
        self.tools = []
        self.messages = queue.SimpleQueue()
        self.directory = None
        self.model = self.usage = ""
        self.activity = ""
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="terminal")
        self.editor = TextArea(prompt=FormattedText([("class:accent.bold", " › ")]),
                               read_only=Condition(lambda: bool(self.loading or self.picker or self.switch)),
                               height=Dimension(min=1, max=7), dont_extend_height=True, history=InMemoryHistory())
        bar = Window(FormattedTextControl(self._status), height=1, style="class:band")
        hints = Window(FormattedTextControl(self._hints), height=1, style="class:dim")
        chat, preview = self.log.window(), self.preview.window()
        picker = Window(FormattedTextControl(self._picker))
        pane = DynamicContainer(lambda: picker if self.picker else preview if self.viewing else chat)
        layout = Layout(HSplit([pane, bar, self.editor, hints]), focused_element=self.editor)
        self.app = Application(layout=layout, style=style.pt_style(palette), key_bindings=self._bindings(),
                               full_screen=True, erase_when_done=True)
        self.log.on_change = self.app.invalidate
        self.console.print(Text.assemble(("Firmhand", "accent.bold"), ("  ·  mlld  ·  ", "dim"),
                                         clean(ui.short_path(Path.cwd()))))

    def _status(self):
        queued = self.messages.qsize()
        waiting = f"{queued} pending" if queued and self.activity else ""
        parts = [self.activity or "Ready", waiting, self.model, self.usage, self.session_id]
        return [("class:bold", " " + "  ·  ".join(x for x in parts if x))]

    def _picker(self):
        size = self.app.output.get_size()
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

    def _hints(self):
        if self.picker:
            return " /new fresh chat  ·  /fork [turn] branch  ·  /rename TITLE name this chat"
        if self.viewing:
            return " Esc back to chat  ·  PgUp/PgDn scroll  ·  Snapshot frozen until closing"
        if self.activity:
            return " Enter steer  ·  Ctrl-C interrupt  ·  Ctrl-O latest tool  ·  /tool N"
        if self.tools:
            return " Enter send  ·  Ctrl-O latest tool  ·  /tool N  ·  /context  ·  /sessions  ·  Ctrl-D quit"
        return " Enter send  ·  Esc Enter newline  ·  ↑ history  ·  /context  ·  /sessions  ·  Ctrl-D quit"

    def _navigate(self, command, *args):
        self.viewing = False
        if not self.waiting or not self.messages.empty():
            self.console.print("Switch sessions between prompts.", style="dim")
            return
        if command == "/rename":
            title = session.clip_title(clean(" ".join(args)).strip())
            if not self.directory:
                self.console.print("Send a message before naming this chat.", style="dim")
            elif not title:
                self.console.print("Use /rename TITLE.", style="dim")
            else:
                try:
                    session.set_title(self.directory, title)
                except (OSError, ValueError):
                    self.console.print("Could not save the session title.", style="warn")
                else:
                    self.console.print("Renamed: " + title, style="dim")
            return
        if command == "/fork":
            if not self.turn:
                self.console.print("No completed turn to fork yet.", style="dim")
                return
            value = args[0] if args else str(self.turn)
            if len(args) > 1 or len(value) > 9 or not value.isdecimal() or not 1 <= int(value) <= self.turn:
                self.console.print(f"Choose /fork 1 through /fork {self.turn}.", style="dim")
                return
            self.switch = ("fork", int(value))
        elif args:
            self.console.print(f"Use {command} without arguments.", style="dim")
            return
        elif command == "/sessions":
            self.waiting = False
            self.loading = True
            self.messages.put(self.BROWSE)
            return
        else:
            self.switch = ("new", None)
        self.messages.put(None)

    def _bindings(self):
        keys = KeyBindings()

        picking = Condition(lambda: bool(self.picker))

        @keys.add("up", filter=picking)
        @keys.add("down", filter=picking)
        def select(event):
            delta = -1 if event.key_sequence[0].key == "up" else 1
            self.selected = (self.selected + delta) % len(self.picker)

        @keys.add("enter")
        def submit(event):
            buf = event.current_buffer
            text = buf.text.strip()
            if self.loading or self.switch:
                return
            if self.picker:
                target = self.picker[self.selected]["id"]
                self.picker = []
                if target != self.session_id:
                    self.switch = ("resume", target)
                    self.messages.put(None)
            elif text and text.split(maxsplit=1)[0] in ("/sessions", "/new", "/fork", "/rename"):
                buf.reset()
                self._navigate(*text.split())
            elif text == "/context":
                buf.reset()
                self._toggle_context()
            elif text == "/tool" or text.startswith("/tool "):
                buf.reset()
                self._toggle_tool(text.removeprefix("/tool").strip())
            elif text:
                self.viewing = False
                self.waiting = False
                self.messages.put(text)
                buf.reset(append_to_history=True)
                self.log.bottom()

        @keys.add("c-o")
        def latest(event):
            if not self.picker:
                self._toggle_tool()

        @keys.add("escape")
        def back(event):
            self.picker = []
            self.viewing = False

        @keys.add("escape", "enter")
        def newline(event):
            event.current_buffer.insert_text(chr(10))

        @keys.add("c-c")
        def interrupt(event):
            if self.picker:
                self.picker = []
            elif self.activity:
                # Keep the launcher's existing deferred interrupt around tape writes.
                os.kill(os.getpid(), signal.SIGINT)
            else:
                event.current_buffer.reset()

        @keys.add("c-d")
        def quit_or_delete(event):
            if event.current_buffer.text:
                event.current_buffer.delete()
            elif not self.activity:
                event.app.exit()

        @keys.add("pageup")
        def older(event):
            log = self.preview if self.viewing else self.log
            log.scroll(log.page)

        @keys.add("pagedown")
        def newer(event):
            log = self.preview if self.viewing else self.log
            log.scroll(-log.page)

        @keys.add("end")
        def bottom(event):
            (self.preview if self.viewing else self.log).bottom()
            event.current_buffer.cursor_right(count=len(event.current_buffer.text))

        return keys

    def _run(self):
        # The agent must stay on the main thread for SIGINT. Only the editor reads the tty.
        try:
            self.app.run(pre_run=self.ready.set, handle_sigint=False, set_exception_handler=False)
        except EOFError:
            pass
        except Exception as exc:
            self.error = exc
        finally:
            self.ready.set()
            self.messages.put(None)

    def __enter__(self):
        self.thread.start()
        self.ready.wait()
        return self

    def __exit__(self, *exc):
        loop = self.app.loop
        if loop and self.app.is_running:
            # The input thread can already be leaving the alternate screen after Ctrl-D.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._stop)
        self.thread.join()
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

    def _message(self, text, user=False):
        mark = Text("› " if user else "● ", style="accent.bold" if user else "dim")
        body = Text(clean(text)) if user else ui.Md(clean(text), self.syntax)
        self.console.print(ui.Deferred(lambda: ui.gutter(self.console, mark, body)))

    def _toggle_tool(self, target=""):
        self.viewing = False
        if not self.tools:
            self.console.print("No scripts in this conversation yet.", style="dim")
            return
        number = len(self.tools)
        if target:
            if not target.isdecimal() or len(target) > 9 or not 1 <= int(target) <= number:
                self.console.print(f"Choose /tool 1 through /tool {number}.", style="dim")
                return
            number = int(target)
        with self.scrollback.lock:
            entry = self.tools[number - 1]
            entry.expanded = not entry.expanded
            entry.changed()
            self.log.show_line(self.scrollback.starts[entry.block])

    def _tool_event(self, kind, data, replay=False):
        # Dispatch is serial. A skipped call has a result but no script; never attach it to a previous one.
        with self.scrollback.lock:
            if kind == "script":
                entry = ToolEntry(len(self.tools) + 1, self.scrollback.mark(), data, replay)
                self.console.print(entry)
                self.tools.append(entry)
                return
            entry = self.tools[-1] if self.tools else None
            if entry and entry.call_id == data["id"] and entry.output is None:
                entry.finish(data)
            elif data["output"].startswith("Not started:"):
                self.console.print("    Script not started", style="warn")
            else:
                self.console.print("    Call rejected", style="err")

    def resume_prompt(self, restored):
        first = True
        for row in restored["timeline"]:
            kind = row["kind"]
            if kind == "user":
                text = row["text"]
                if first and text.startswith("<context>\n") and "\n</context>\n\n" in text:
                    text = text.partition("\n</context>\n\n")[2].rstrip()
                first = False
                self._message(text, user=True)
            elif kind == "assistant":
                self._message(row["text"])
            elif kind in ("script", "outcome"):
                self._tool_event(kind, row, replay=True)
            elif kind in ("notice", "transcript_edit"):
                self.event(kind, row)
        if restored.get("recovery") or restored.get("interrupted"):
            self.console.print("  Unfinished turn · check the workspace before continuing", style="warn")
        self.event("usage", {"turn": restored["turn"], **restored["totals"]})
        if restored.get("recovery"):
            # A recovered batch has no durable fork point until the next submission.
            self.turn -= 1
        self.console.print("  End of saved history", style="dim")
        return self.prompt()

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
        if answer:
            self._message(answer)
        self.activity = ""
        self.waiting = True
        self.app.invalidate()
        text = self.messages.get()
        while text is self.BROWSE:
            self.selected = 0
            self.picker = self.sessions()
            self.loading = False
            if not self.picker:
                self.console.print("No saved sessions in this workspace.", style="dim")
            self.waiting = True
            self.app.invalidate()
            text = self.messages.get()
        self.waiting = False
        if text is not None:
            self.activity = "Working"
            self._message(text, user=True)
        return text

    def steering(self):
        messages = []
        while True:
            try:
                text = self.messages.get_nowait()
            except queue.Empty:
                break
            if text is None:
                self.messages.put(None)
                break
            messages.append(text)
        return messages

    def interrupted(self):
        self.viewing = False
        if self.steering():
            self.console.print("Pending messages discarded. Send a new message to continue.", style="warn")

    def event(self, kind, data):
        if kind == "working":
            self.working = data
        elif kind == "session":
            self.model = clean(data["model"])
            self.usage = f"turn {data['turn']}" if data["turn"] else ""
        elif kind == "usage":
            self.turn = data["turn"]
            self.usage = (f"turn {data['turn']}  ·  {ui.kfmt(data['input_tokens'])} in  "
                          f"{ui.kfmt(data['output_tokens'])} out")
        elif kind in ("script", "outcome"):
            self.activity = "Running script" if kind == "script" else "Working"
            self._tool_event(kind, data)
        elif kind == "skipped":
            self.console.print("    Not started: " + data["reason"], style="warn")
        elif kind == "commentary":
            self._message(data["text"])
        elif kind == "steered":
            self._message(data["text"], user=True)
        elif kind == "notice":
            self.console.print(clean(data["text"]), style="warn")
        elif kind == "transcript_edit":
            turn = f" · turn {data['turn']}" if "turn" in data else ""
            self.console.print("  Working context updated" + turn, style="dim")
        else:
            return
        self.app.invalidate()
