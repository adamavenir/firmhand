"""A terminal view of the live chat channel. The launcher owns execution and cancellation."""
from __future__ import annotations

import contextlib
import os
import queue
import signal
import sys
import threading
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Dimension, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.widgets import TextArea
from rich.console import Console
from rich.text import Text

from firmhand import style, tui, ui


def clean(value):
    return "".join(c for c in ui.clean(value) if not 128 <= ord(c) <= 159)


class Terminal:
    def __init__(self):
        palette = style.PALETTES[style.detect()]
        self.syntax = style.syntax_theme(palette)
        self.log = tui.ScreenLog()
        self.console = Console(file=self.log, force_terminal=True, theme=style.rich_theme(palette),
                               markup=False, highlight=False, emoji=False)
        tui.LogConsole(self.console, self.log)
        self.messages = queue.SimpleQueue()
        self.session_id = None
        self.model = self.usage = ""
        self.activity = ""
        self.ready = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="terminal")
        self.editor = TextArea(prompt=FormattedText([("class:accent.bold", " › ")]),
                               height=Dimension(min=1, max=7), dont_extend_height=True, history=InMemoryHistory())
        bar = Window(FormattedTextControl(self._status), height=1, style="class:band")
        hints = Window(FormattedTextControl(self._hints), height=1, style="class:dim")
        layout = Layout(HSplit([self.log.window(), bar, self.editor, hints]), focused_element=self.editor)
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

    def _hints(self):
        if self.activity:
            return " Enter steer  ·  Ctrl-C interrupt  ·  PgUp/PgDn scroll"
        return " Enter send  ·  Esc Enter newline  ·  ↑ history  ·  PgUp/PgDn scroll  ·  Ctrl-D quit"

    def _bindings(self):
        keys = KeyBindings()

        @keys.add("enter")
        def submit(event):
            buf = event.current_buffer
            text = buf.text.strip()
            if text:
                self.messages.put(text)
                buf.reset(append_to_history=True)
                self.log.bottom()

        @keys.add("escape", "enter")
        def newline(event):
            event.current_buffer.insert_text(chr(10))

        @keys.add("c-c")
        def interrupt(event):
            if self.activity:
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
            self.log.scroll(self.log.page)

        @keys.add("pagedown")
        def newer(event):
            self.log.scroll(-self.log.page)

        @keys.add("end")
        def bottom(event):
            self.log.bottom()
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
        if self.session_id:
            print(f"Session: {self.session_id}", file=sys.stderr)

        if self.error and not exc[0]:
            raise OSError("Terminal client stopped unexpectedly.") from self.error

    def _stop(self):
        if self.app.future and not self.app.is_done:
            self.app.exit()

    def session(self, name):
        self.session_id = name
        self.app.invalidate()

    def _message(self, text, user=False):
        mark = Text("› " if user else "● ", style="accent.bold" if user else "dim")
        body = Text(clean(text)) if user else ui.Md(clean(text), self.syntax)
        self.console.print(ui.Deferred(lambda: ui.gutter(self.console, mark, body)))

    def prompt(self, answer=None):
        if answer:
            self._message(answer)
        self.activity = ""
        self.app.invalidate()
        text = self.messages.get()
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
        if self.steering():
            self.console.print("Pending messages discarded. Send a new message to continue.", style="warn")

    def event(self, kind, data):
        if kind == "session":
            self.model = clean(data["model"])
            self.usage = f"turn {data['turn']}" if data["turn"] else ""
        elif kind == "usage":
            self.usage = (f"turn {data['turn']}  ·  {ui.kfmt(data['input_tokens'])} in  "
                          f"{ui.kfmt(data['output_tokens'])} out")
        elif kind == "script":
            self.activity = "Running script"
            self.console.print(Text.assemble(("  ↳ ", "accent"), " ".join(clean(data["title"]).split())))
        elif kind == "outcome":
            self.activity = "Working"
            if data["failed"]:
                self.console.print("    Call rejected" if data["rejected"] else "    Script failed", style="err")
        elif kind == "skipped":
            self.console.print("    Not started: " + data["reason"], style="warn")
        elif kind == "commentary":
            self._message(data["text"])
        elif kind == "steered":
            self._message(data["text"], user=True)
        elif kind == "notice":
            self.console.print(clean(data["text"]), style="warn")
        elif kind == "transcript_edit":
            self.console.print("  Working context updated", style="dim")
        else:
            return
        self.app.invalidate()