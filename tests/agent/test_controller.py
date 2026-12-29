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
