"""Read-only script inspection over the live terminal, independent of the transcript's scroll position."""
from prompt_toolkit.filters import Condition
from prompt_toolkit.key_binding import ConditionalKeyBindings, KeyBindings
from prompt_toolkit.layout import ConditionalContainer, Float, FloatContainer, Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.widgets import Frame
from rich.cells import chop_cells

from firmhand import tui


class ScriptViewer(UIControl):
    def __init__(self, app, tools):
        self.app, self.tools = app, tools
        self.entry = None
        self.offset = self.limit = 0
        self.page = 1
        self.notice = ""
        self.cache = None
        visible = Condition(lambda: self.entry is not None)
        frame = Frame(Window(self, always_hide_cursor=True), modal=True, key_bindings=self._bindings())
        overlay = Float(ConditionalContainer(frame, filter=visible),
                        width=lambda: min(112, max(1, app.output.get_size().columns - 4)),
                        height=lambda: max(1, app.output.get_size().rows - 2))
        app.layout.container = FloatContainer(app.layout.container, floats=[overlay])
        # App-wide shortcuts would otherwise still submit drafts, interrupt turns or scroll the chat.
        app.key_bindings = ConditionalKeyBindings(app.key_bindings, ~visible)

    def is_focusable(self):
        return True

    def open(self, entry):
        self.entry = entry
        self.offset, self.notice = 0, ""
        self.app.layout.focus(self)
        self.app.invalidate()

    def _bindings(self):
        keys = KeyBindings()

        @keys.add("escape", eager=True)
        @keys.add("c-c")
        @keys.add("q")
        def close(event):
            self.entry = self.cache = None
            self.app.layout.focus_last()

        @keys.add("left")
        @keys.add("right")
        def browse(event):
            number = self.entry.number + (-1 if event.key_sequence[0].key == "left" else 1)
            if 1 <= number <= len(self.tools):
                self.entry = self.tools[number - 1]
                self.offset, self.notice = 0, ""

        @keys.add("up")
        @keys.add("down")
        @keys.add("pageup")
        @keys.add("pagedown")
        @keys.add("home")
        @keys.add("end")
        def scroll(event):
            delta = {"up": -1, "down": 1, "pageup": -self.page, "pagedown": self.page,
                     "home": -self.limit, "end": self.limit}
            self._scroll(delta[event.key_sequence[0].key])

        @keys.add("y")
        def copy(event):
            text = self.entry.source
            if self.entry.output is not None:
                text += "\n\n" + self.entry.output
            try:
                tui.copy_to_clipboard(text, self.app.output)
                self.notice = "Copied"
            except OSError:
                self.notice = "Copy failed"

        return keys

    def _scroll(self, amount):
        self.offset = min(self.limit, max(0, self.offset + amount))
        self.notice = ""

    def mouse_handler(self, mouse_event):
        if mouse_event.event_type == MouseEventType.SCROLL_UP:
            self._scroll(-3)
        elif mouse_event.event_type == MouseEventType.SCROLL_DOWN:
            self._scroll(3)

    def _lines(self, width):
        # Only rewrap long output on resize, navigation or arrival of the selected result, not every spinner tick.
        entry = self.entry
        key = entry, entry.output, entry.status, width
        if self.cache and self.cache[0] == key:
            return self.cache[1]
        lines = []
        for heading, body in (("Source", entry.source), ("Output", entry.output)):
            lines.append(("class:accent.bold", heading))
            if body is None:
                lines.append(("class:dim", "Running…" if entry.status == "running" else "Outcome unknown"))
                break
            for line in body.expandtabs(4).splitlines() or ["(empty)"]:
                lines.extend(("", part) for part in chop_cells(line, width) or [""])
            if heading == "Source":
                lines.append(("", ""))
        self.cache = key, lines
        return lines

    def create_content(self, width, height):
        entry = self.entry
        inner = max(1, width - 2)
        lines = self._lines(inner)
        self.page = max(1, height - 4)
        self.limit = max(0, len(lines) - self.page)
        self.offset = min(self.offset, self.limit)
        status = " · ".join(filter(None, (entry.status.capitalize() or "Completed", entry.exit_status, entry.duration)))
        color = "class:err" if entry.status == "failed" else "class:dim"
        title = f"Script {entry.number} of {len(self.tools)}"
        rows = [[("class:bold", " " + title), (color, " · " + status)],
                [("", " " + tui.fit(entry.title, inner))], []]
        rows += [[(style, " " + text)] for style, text in lines[self.offset:self.offset + self.page]]
        rows.extend([[]] * (self.page + 3 - len(rows)))
        hint = "← → scripts · ↑ ↓ scroll · y copy · esc close" if inner >= 45 else "← →  ↑ ↓  y copy  esc close"
        note = self.notice or (f"{self.offset + 1}–{self.offset + self.page}/{len(lines)}" if self.limit else "")
        footer = f"{note}   {hint}" if note else hint
        rows.append([("class:dim", " " + tui.fit(footer, inner))])
        return UIContent(get_line=rows.__getitem__, line_count=len(rows), show_cursor=False)
