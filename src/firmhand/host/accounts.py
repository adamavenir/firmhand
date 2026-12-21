"""Sign-in runs outside the model driver. Only provider settings live in the next home."""
from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from firmhand import cli, connections, session
from firmhand.runtime import auth, copilot, providers


@contextlib.contextmanager
def next_home():
    # CLI commands are single-threaded. Keep CLI browser/SDK login in the shared credential home.
    before = os.environ.get("FIRMHAND_HOME")
    os.environ["FIRMHAND_HOME"] = str(Path.home() / ".firmhand-next")
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("FIRMHAND_HOME", None)
        else:
            os.environ["FIRMHAND_HOME"] = before


def preset(service, places=None, model=None):
    if service == "chatgpt":
        return providers.RESPONSES, {}
    if service == "copilot":
        return providers.COPILOT, {}
    extra = session.service_settings(service, places, model)
    if service == "openai":
        # The Responses endpoint alone denotes the subscription, never implicit API billing.
        extra["auth"] = "api_key"
    return cli.KEY_SERVICES[service][1], extra


def command(argv):
    parser = argparse.ArgumentParser(prog="firmhand")
    cli.credential_commands(parser.add_subparsers(dest="command", required=True), google=False)
    args = parser.parse_args(argv)
    try:
        if getattr(args, "key_env", None) and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.key_env):
            parser.error("--key-env takes a variable name, not a key.")
        if args.command == "logout":
            return cli.cmd_logout(args)
        with next_home():
            settings = session.read_settings()
        if args.command == "status":
            return cli.cmd_status(args, settings=settings)
        target = cli.key_target(args)
        if target:
            label, provider, name = target

            def save(key, places, model):
                store = auth.Store()
                first = not (store.has_login() or copilot.ready() or store.api_keys()
                             or any(os.getenv(row[2]) for row in cli.KEY_SERVICES.values()))
                store.set_api_key(name, key)
                print(f"Saved {label} key in {store.path}. {name} in the environment takes precedence.")
                if provider and (args.default or (first and not settings.get("gateway")
                                                  and not settings.get("api_base"))):
                    with next_home():
                        session.set_default_provider(*preset(args.service, places, model))
                    print(f"New sessions use {label}.")
                elif provider:
                    print(f"To make it the default, run firmhand login {args.service} --default.")
                return 0

            return cli.login_key(args, *target, save=save)
        change = args.default
        args.default = False
        rc = cli.cmd_login(args)
        if change and not rc:
            with next_home():
                session.set_default_provider(*preset(args.service))
            print("Updated the default for new sessions.")
        return rc
    except (OSError, ValueError, auth.AuthError, session.SettingsError):
        print("Could not read or update credentials or next settings.", file=sys.stderr)
        return 1


class Dialog:
    """The composer is stopped while any credential question owns the terminal."""

    def __init__(self, store, screen=None):
        from firmhand import style, tui, ui
        self.store, self.screen = store, screen
        self.tui, self.clean = tui, ui.clean
        theme = session.load_settings().get("theme", "auto")
        palette = screen.palette if screen else style.PALETTES[style.detect(theme)]
        self.options = {"style": style.pt_style(palette)}
        if screen:
            self.options.update(input=screen.app.input, output=screen.app.output, log=screen.log)

    def say(self, text):
        if self.screen:
            self.screen.renderer.notice(self.clean(text))
        else:
            print(self.clean(text), file=sys.stderr)

    def pick(self, title, choices, subtitle=""):
        rows = [(self.clean(label), self.clean(detail)) for _, label, detail in choices]
        i = self.tui.select(title, rows, subtitle=subtitle, **self.options)
        return choices[i][0] if i is not None else None

    def confirm(self, title, detail):
        return self.pick(title, [(False, "Cancel", ""), (True, "Continue", "")], detail)

    def manage(self, action):
        try:
            session.read_settings()
            if action == "/logout":
                return self.logout()
            if action == "/accounts":
                return self.accounts()
            return self.login()
        except (OSError, ValueError, auth.AuthError, session.SettingsError, copilot.CopilotError):
            self.say("Could not complete setup. Check your settings and credentials, then try /login.")
            return False

    def login(self):
        choices = [("chatgpt", "Continue with ChatGPT", "Use your subscription in a browser"),
                   ("openai", "OpenAI API key", "Separate API billing"),
                   ("anthropic", "Anthropic API key", "Claude"),
                   ("other", "Another API service", "OpenRouter, Gemini, DeepSeek and more"),
                   ("local", "Local server", "Chat Completions without a key"),
                   ("copilot", "GitHub Copilot", "Official SDK device sign-in"),
                   ("new", "Add a ChatGPT account", "Register another account"),
                   ("saved", "Saved accounts and connections", "Use a previous sign-in")]
        service = self.pick("Set up Firmhand", choices,
                            "Sets the default for next. Sign-ins and saved keys are shared with Firmhand.")
        if service == "saved":
            return self.accounts()
        if service == "other":
            services = [(k, v[0], str(session.SERVICES[k].get("model", "")))
                        for k, v in cli.KEY_SERVICES.items() if k not in ("openai", "anthropic")]
            service = self.pick("Which API service?", services)
        if not service:
            return False
        if service == "local":
            return self.local()
        if service in ("chatgpt", "new"):
            hint = cli.remote_sign_in()
            if hint:
                self.say(hint)

            def sign_in(notify):
                return auth.login(self.store, new_account=service == "new", notify=notify,
                                  open_browser=(lambda url: None) if hint else None)

            result = self.wait("Waiting for ChatGPT in your browser", sign_in)
            if not result:
                return False
            if not result[0].get("plan_usage"):
                self.say("Plan usage was not granted. Sign in again and allow plan usage.")
                return False
            service = "chatgpt"
        elif service == "copilot":
            notice = f"The official SDK keeps this sign-in in a file under {self.store.root}, not the system keychain."
            if not self.confirm("Keep the GitHub sign-in in a file?", notice):
                return False
            if not self.copilot("login"):
                return False
        else:
            return self.api_key(service)
        session.set_default_provider(*preset(service))
        return True

    def wait(self, label, operation):
        # Browser links and device codes belong only to the transient question, not scrollback or session logs.
        import shutil
        import textwrap
        notice = []

        def tail():
            width = max(10, shutil.get_terminal_size().columns - 8)
            return "\n".join(part for line in notice for part in textwrap.wrap(line, width))

        def notify(text):
            notice[:] = self.clean(text).splitlines()

        done, result = self.tui.wait(label, lambda: operation(notify), tail=tail, **self.options)
        if not done:
            self.say("Stopped waiting. Sign-in or sign-out may still finish in the background.")
        return result if done else None

    def copilot(self, operation):
        def work(notify):
            def device(event):
                data = event.get("login")
                if data:
                    notify(f"Open {data['url']} and enter code {data['code']}.")

            with contextlib.closing(copilot.Bridge(home=self.store.root)) as bridge:
                return bridge.request(operation, {"allow_plaintext": True} if operation == "login" else {},
                                      notify=device, timeout=600)

        result = self.wait("GitHub Copilot · " + operation, work)
        if result is None:
            return False
        if operation == "login" and not result.get("authenticated"):
            self.say("GitHub sign-in did not complete.")
            return False
        return True

    def local(self):
        base = self.tui.ask("Local API base", default="http://127.0.0.1:11434/v1", **self.options)
        if not base:
            return False
        config = connections.validate({"provider": providers.CHAT, "api_base": base, "auth": "none"})
        url = urlsplit(base)
        if url.hostname not in ("localhost", "127.0.0.1") or not re.fullmatch(r"[a-zA-Z0-9.-]+(:[0-9]+)?", url.netloc):
            self.say("Use localhost or 127.0.0.1 for a local server.")
            return False
        model = self.tui.ask("Local model ID", **self.options)
        if not model or not model.isprintable() or any(c.isspace() for c in model):
            return False
        config["model"] = model
        session.set_default_provider(config.pop("provider"), config)
        return True

    def api_key(self, service):
        label, _, name = cli.KEY_SERVICES[service]
        places = {}
        for field, default in session.service_places(service).items():
            value = self.tui.ask(f"{label} {field}", default=default, **self.options)
            if not value:
                return False
            places[field] = value
        model = None
        if session.SERVICES[service].get("deployment"):
            model = self.tui.ask(f"{label} deployment name", **self.options)
            if not model:
                return False
        provider, extra = preset(service, places, model)
        choice = "save"
        if os.getenv(name) or self.store.api_keys().get(name):
            choice = self.pick(f"{label} key", [("use", "Use existing key", name), ("save", "Save a new key", name)])
            if not choice:
                return False
        if choice == "save":
            key = self.tui.secret(f"{label} API key", subtitle="Saved only to the shared credential store.",
                                  **self.options)
            if not key:
                return False
            self.store.set_api_key(name, key)
        if os.getenv(name):
            self.say(f"{name} is set in the environment and takes precedence.")
        session.set_default_provider(provider, extra)
        return True

    def accounts(self):
        data = self.store.load()
        choices = []
        for subject, account in data["accounts"].items():
            if account.get("plan_usage") and account.get("refresh_token"):
                detail = "active" if subject == data["active"] else "saved"
                choices.append((("account", subject), "ChatGPT · " + (account.get("email") or "account"), detail))
        settings = connections.materialize(session.read_settings())
        for cid, profile in settings["connections"].items():
            config = profile["config"]
            provider, base, _, mode, _ = connections.identity(config)
            if mode == "google" or (provider == providers.RESPONSES and mode in ("auto", "chatgpt")):
                continue
            # Never render a malformed saved URL containing embedded credentials.
            address = urlsplit(base)
            if address.username is not None or address.password is not None or address.query or address.fragment:
                continue
            choices.append((("connection", cid), profile["name"], base))
        if not choices:
            self.say("No saved connections. Use /login to add one.")
            return False
        choice = self.pick("Accounts and connections", choices,
                           "Choose the default for next. The active ChatGPT sign-in is shared with Firmhand.")
        if not choice:
            return False
        kind, selected = choice
        if kind == "account":
            with self.store._locked():
                current = self.store.load()
                account = current["accounts"].get(selected, {})
                if not account.get("refresh_token") or not account.get("plan_usage"):
                    self.say("This sign-in is no longer available.")
                    return False
                if current["active"] != selected:
                    current["active"] = selected
                    self.store.save(current)
            session.set_default_provider(*preset("chatgpt"))
        else:
            with session._settings_lock():
                current = connections.materialize(session.read_settings())
                if current["connections"].get(selected) != settings["connections"][selected]:
                    self.say("The connection changed. Reopen /accounts.")
                    return False
                connections.activate(current, selected)
                session.write_settings(current)
        return True

    def logout(self):
        data = self.store.load()
        choices = []
        if data["accounts"].get(data["active"], {}).get("refresh_token"):
            choices.append((("chatgpt", None), "Active ChatGPT sign-in", "Revoke and remove"))
        choices.extend((("key", name), name, "Remove saved key") for name in sorted(self.store.api_keys()))
        choices.append((("copilot", None), "GitHub Copilot", "Remove the SDK-managed sign-in"))
        choice = self.pick("Remove which credential?", choices, "Keys set in the environment are not removed.")
        if not choice or not self.confirm("Remove this credential?", "Also removes it from original Firmhand."):
            return False
        kind, name = choice
        if kind == "chatgpt":
            def revoke(_):
                with self.store._locked():
                    if self.store.load()["active"] != data["active"]:
                        raise auth.AuthError("Active account changed.")
                    return auth.logout(self.store)
            result = self.wait("Revoking ChatGPT sign-in", revoke)
            if result is False:
                self.say("Removed locally. Remote revocation was not confirmed.")
            return result is not None
        if kind == "copilot":
            return self.copilot("logout")
        self.store.set_api_key(name, None)
        return True
