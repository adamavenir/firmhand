from repl_driver import wait_until
from .support import navigation_terminal


def test_target_catalogs(provider_call):
    def plan(command, args=(), waiting=True, **menu):
        event = dict(kind="target", command=command, args=args, menu=menu)
        return provider_call("dispatch", module="./app/controller.mld", event=event, facts=dict(waiting=waiting))

    model = dict(current="gpt-active", saved=[], options=["custom", "gpt-active"], cached=["other", "gpt-cached"],
                 builtins=["gpt-cached", "gpt-known", "claude-other"])
    assert [r["value"] for r in plan("/model", **model)["rows"]] == ["gpt-active", "custom", "gpt-cached", "gpt-known"]
    assert [r["value"] for r in plan("/model", gateway=True, **model)["rows"]] == [
        "gpt-active", "custom", "other", "gpt-cached"]
    model["saved"] = ["another", "custom"]
    assert [r["value"] for r in plan("/model", **model)["rows"]] == ["gpt-active", "custom", "another"]
    assert plan("/effort", values=[])["action"] == "notice"
    efforts = plan("/effort", current="high", values=["none", "high"])
    assert efforts["selected"] == 1
    assert efforts["rows"] == [dict(value="none", label="off", detail=""),
                               dict(value="high", label="on", detail="current")]
    assert plan("/provider", current="b", values=["a", "b"])["selected"] == 1
    assert plan("/provider", ["a", "model"])["action"] == "select"
    assert plan("/model", ["a", "b"])["action"] == "notice"
    assert plan("/effort", ["high"], waiting=False)["text"] == "Switch models between prompts."


def test_model_picker_submits_only_the_selected_target(launch):
    server, _ = launch
    with navigation_terminal() as (keys, screen):
        keys.send_text("/model\r")
        wait_until(lambda: screen.picker, timeout=3)
        keys.send_text("fixture-unlisted\r")
        wait_until(lambda: not screen.messages.empty(), timeout=3)
        assert screen.messages.get_nowait() == ("/model", "fixture-unlisted")
        assert not screen.picker and screen.loading
    assert not server.requests


def test_preference_plans_while_busy(provider_call):
    def plan(command, argument="", **details):
        event = dict(kind="preference", command=command, argument=argument, **details)
        return provider_call("dispatch", module="./app/controller.mld", event=event, facts=dict(waiting=False))

    assert plan("/vim", enabled=False)["value"] == "vim"
    assert plan("/vim", "off", enabled=False)["value"] == "emacs"
    assert plan("/mouse", enabled=True)["value"] is False
    assert plan("/mouse", "on", enabled=True)["value"] is True
    assert plan("/mouse", "yes")["action"] == "warn"
    theme = dict(choices=["auto", "dark"], current="auto")
    assert plan("/theme", "invalid", **theme) == dict(action="warn", text="/theme takes one of: auto, dark")
    assert plan("/theme", **theme)["rows"][0]["detail"] == "current · follow terminal appearance"
    assert plan("/thinking", "full", choices=["titles", "full", "off"])["note"] == "Reasoning summaries: full"


def test_local_command_plans(provider_call):
    def plan(command, words=(), count=2, **facts):
        event = dict(kind="local", command=command, words=words, hasArgument=bool(words), count=count)
        return provider_call("dispatch", module="./app/controller.mld", event=event, facts=facts)

    assert plan("/help")["action"] == "display"
    assert plan("/usage", ["extra"])["text"] == "Use /usage without arguments."
    assert plan("/export", waiting=True, pending=True)["text"] == "Export between prompts."
    assert plan("/export", waiting=True)["text"] == "Send a message before exporting this chat."
    assert plan("/export", waiting=True, session="saved")["action"] == "export"
    assert plan("/copy", count=0)["text"] == "No reply to copy yet."
    assert plan("/copy") == dict(action="copy", index=1, code=False, label="last reply")
    assert plan("/copy", ["code", "02"]) == dict(action="copy", index=0, code=True, label="reply 2 from the end")
    for words in (["0"], ["3"], ["code", "code"], ["1", "2"], ["0000000001"]):
        assert plan("/copy", words)["action"] == "hint"


def test_local_copy_and_export_stay_local(launch, tmp_path):
    server, _ = launch
    copied = []
    with navigation_terminal() as (keys, screen):
        screen.session(tmp_path)
        screen.replies = ["Older", "Newer"]
        screen._clipboard = lambda text, label: copied.append((text, label))
        keys.send_text("/copy ２\r/export file name.md\r")
        wait_until(lambda: not screen.messages.empty(), timeout=3)
        assert copied == [("Older", "reply 2 from the end")]
        assert screen.messages.get_nowait() == ("/export", "file name.md")
    assert not server.requests


def test_submission_routes_and_history(provider_call):
    from firmhand.host.terminal import Composer

    def plan(command=None, *, argument=False, bangs=0, path=False, slash=False, **facts):
        event = dict(kind="submit", command=command, hasArgument=argument, bangs=bangs, slash=slash, path=path)
        return provider_call("submit", module="./app/input.mld", event=event, facts={"waiting": True, **facts})

    assert plan() == plan(slash=True, path=True) == {"action": "prompt", "history": True}
    assert plan(slash=True)["action"] == "warn"
    assert plan(needsLogin=True)["action"] == "warn"
    assert plan(bangs=1, needsLogin=True) == {"action": "shell", "share": True, "history": True}
    assert plan(bangs=2) == {"action": "shell", "share": False, "history": False}
    for command in Composer.commands:
        assert plan(command, needsLogin=True)["action"] not in ("prompt", "shell", "warn")
        assert not plan(command).get("history")
    for command in ("/context", "/quit"):
        assert plan(command, argument=True) == {"action": "hint", "text": f"Use {command} without arguments."}
    for command in Composer.credentials:
        assert plan(command, argument=True)["clear"] is True
        assert plan(command, waiting=False)["action"] == plan(command, pending=True)["action"] == "hint"
        assert plan(command, needsLogin=True)["action"] == "credentials"


def test_editor_submission_privacy_and_recall(launch, monkeypatch):
    server, _ = launch
    with navigation_terminal() as (keys, screen):
        calls = []
        request = screen.controller.request

        def observe(method, **kwargs):
            calls.append(kwargs["args"])
            assert kwargs["noEffects"]
            return request(method, **kwargs)

        monkeypatch.setattr(screen.controller, "request", observe)
        buf = screen.editor.buffer
        keys.send_text("/login private-argument\r")
        wait_until(lambda: any("sign-in dialog" in screen.log.plain(i) for i in range(len(screen.log.lines))))
        assert not buf.text and not buf.history.get_strings()
        keys.send_text("/typo-private details\r")
        wait_until(lambda: any("Unknown command" in screen.log.plain(i) for i in range(len(screen.log.lines))))
        assert buf.text == "/typo-private details" and screen.messages.empty()
        screen.needs_login = True
        keys.send_text("\x15not-sent-private\r")
        wait_until(lambda: any("before sending" in screen.log.plain(i) for i in range(len(screen.log.lines))))
        assert buf.text == "not-sent-private" and not buf.history.get_strings()
        screen.needs_login = False
        keys.send_text("\x15/tmp/private-path\r")
        wait_until(lambda: screen.queued)
        assert screen.queued == ["/tmp/private-path"] and buf.history.get_strings() == screen.queued
        assert len(calls) == 4 and "private" not in str(calls)
    assert not server.requests


def test_failed_submission_keeps_draft_and_attachments(launch):
    from firmhand.host import driver

    server, _ = launch
    (driver.AGENT_DIR / "app/input.mld").write_text('bail "unavailable"')
    with navigation_terminal() as (keys, screen):
        body = "pasted " * 300
        token = screen.on_paste(body)
        screen.images[1] = ("sample", b"image")
        draft = token + "[Image #1]"
        keys.send_text(draft + "\r")
        wait_until(lambda: any("Could not process input" in screen.log.plain(i) for i in range(len(screen.log.lines))))
        assert screen.editor.buffer.text == draft and screen.pastes == {1: body} and 1 in screen.images
        assert screen.messages.empty() and not screen.editor.buffer.history.get_strings()
    assert not server.requests


def test_malformed_plan_never_sends_a_command_or_shares_private_shell(launch, monkeypatch):
    server, _ = launch
    with navigation_terminal() as (keys, screen):
        monkeypatch.setattr(screen, "_plan", lambda *args, **kwargs: {"action": "prompt", "history": True})
        keys.send_text("/status\r")
        wait_until(lambda: any("Could not process local command" in screen.log.plain(i)
                               for i in range(len(screen.log.lines))))
        assert screen.messages.empty()
        plan = {"action": "shell", "share": True, "history": True}
        monkeypatch.setattr(screen, "_plan", lambda *args, **kwargs: plan)
        keys.send_text("!!echo private\r")
        wait_until(lambda: any("Could not process input" in screen.log.plain(i) for i in range(len(screen.log.lines))))
        assert screen.messages.empty() and not screen.editor.buffer.history.get_strings()
        assert not screen.shell and screen.editor.buffer.text == "!!echo private"
    assert not server.requests


def test_literal_paste_and_quit_alias(launch):
    server, _ = launch
    with navigation_terminal() as (keys, screen):
        pasted = "!!literal " + "x" * 1600
        token = screen.on_paste(pasted)
        keys.send_text(token + "\r")
        wait_until(lambda: screen.queued)
        assert screen.messages.get_nowait().message.text == pasted
        assert screen.editor.buffer.history.get_strings() == [" " + pasted]
        keys.send_text("/exit extra\r")
        wait_until(lambda: any("Use /quit without arguments" in screen.log.plain(i)
                               for i in range(len(screen.log.lines))))
        assert screen.editor.buffer.text == "/exit extra"
        keys.send_text("\x15/exit\r")
        assert screen.closed.wait(3)
    assert not server.requests


def test_script_selection_uses_only_displayed_ranges(provider_call):
    def plan(selector, count=4):
        event = dict(kind="local", command="/tool", count=count, selector=selector, ranges=[[1, 2], [3, 3]])
        return provider_call("dispatch", module="./app/controller.mld", event=event, facts={})

    assert plan("", 0)["text"] == "No scripts in this conversation yet."
    assert plan("") == {"action": "inspect", "index": 3}
    assert plan("0002") == {"action": "inspect", "index": 1}
    assert plan("1 - 02") == plan("1–2") == {"action": "toggle", "index": 0, "last": 2}
    for invalid in ("0", "0000000001", "5", "2-", "1-2-3", "?"):
        assert plan(invalid)["text"] == "Choose /tool 1 through /tool 4 or a group range."
    for invalid in ("2-2", "1-3", "4-4", "1-0"):
        assert plan(invalid)["text"] == "Use the ID range shown beside a script group."


def test_script_selection_keeps_script_and_output_private(launch, monkeypatch):
    server, _ = launch
    with navigation_terminal() as (keys, screen):
        screen.event("script", dict(id="private-id", title="private-title", source="private-source"))
        screen.event("outcome", dict(id="private-id", output="private-result", failed=False))
        calls, opened = [], []
        request = screen.controller.request

        def observe(method, **kwargs):
            calls.append(kwargs["args"]["event"])
            return request(method, **kwargs)

        monkeypatch.setattr(screen.controller, "request", observe)
        monkeypatch.setattr(screen.editor.viewer, "open", opened.append)
        keys.send_text("/tool private-argument\r/tool 1\r")
        wait_until(lambda: opened)
        assert opened == [screen.tools[0]] and "private" not in str(calls)
        assert [c["selector"] for c in calls if "selector" in c] == ["?", "1"]
        assert screen.messages.empty() and not screen.editor.buffer.history.get_strings()
    assert not server.requests


def test_script_range_rechecked_after_planning(launch, monkeypatch):
    with navigation_terminal() as (_, screen):
        def complete(key):
            screen.event("script", dict(id=key, title="test", source="show 1"))
            screen.event("outcome", dict(id=key, failed=False, output="1"))

        complete("one")
        complete("two")
        group = screen.tools[0].group
        original = screen._plan

        def delayed(*args, **kwargs):
            plan = original(*args, **kwargs)
            assert plan == {"action": "toggle", "index": 0, "last": 2}
            complete("three")
            return plan

        monkeypatch.setattr(screen, "_plan", delayed)
        screen._tool_command("1-2")
        assert len(group.entries) == 3 and not group.manual
