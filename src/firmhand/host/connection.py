"""Trusted provider selection. A session file never chooses a credential or its destination."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from firmhand import session
from firmhand.runtime import agent, copilot, providers


class Stop(Exception):
    pass


class SetupNeeded(Stop):
    """A missing credential or incomplete connection, not a malformed settings file."""


class Connection:
    @classmethod
    def select(cls, store, provider=None, model=None, effort=None, *, resuming=False):
        if provider and provider not in providers.PROVIDERS:
            raise Stop("Choose a provider: " + ", ".join(providers.PROVIDERS))
        if model is not None and (not model or not model.isprintable() or any(c.isspace() for c in model)):
            raise Stop("Enter a model ID without spaces.")
        overrides = {k: v for k, v in (("provider", provider), ("model", model)) if v}
        try:
            settings = session.read_settings()
            cfg = session.new_config(Path.cwd(), interactive=False, overrides=overrides)
            cfg["stream"] = settings.get("stream", True)
            if not cfg.get("model") or not cfg.get("api_base"):
                raise SetupNeeded("Set a model and api_base for this provider in the next configuration.")
            if effort is not None and not resuming:
                cfg["reasoning_effort"] = cls.effort(cfg, effort)
            target = cls(store, cfg)
        except (ValueError, session.SettingsError) as exc:
            raise Stop("Invalid provider configuration.") from exc
        if target.plan and not store.has_login():
            raise SetupNeeded("No ChatGPT subscription login. Run `firmhand login`.")
        target.requested = {"model": model, "effort": effort}
        target.explicit_provider = provider
        return target

    @staticmethod
    def effort(cfg, value):
        offered = session.model_efforts(cfg)
        if not offered:
            raise Stop("This model does not support reasoning effort.")
        if value == "off":
            value = "none"
        elif value == "on" and offered == ["none", "high"]:
            value = "high"
        if value not in offered:
            raise Stop("Choose a reasoning effort: " + ", ".join(offered))
        return value

    def choose(self, command, *args):
        if len(args) != 1 and not (command == "/provider" and len(args) == 2):
            raise Stop("Use /model ID, /provider NAME [MODEL] or /effort LEVEL.")
        if command == "/provider":
            return self.select(self.store, *args)
        model = args[0] if command == "/model" else self.cfg["model"]
        effort = args[0] if command == "/effort" else None
        target = self.select(self.store, self.explicit_provider, model, effort)
        if effort is None and not target.cfg.get("model_options") and self.provider == target.provider:
            target.cfg["reasoning_effort"] = session.fit_effort(self.cfg.get("reasoning_effort"),
                                                                 session.model_efforts(target.cfg))
        return target

    def pin(self):
        if self.plan:
            self.identity = self.store.load().get("active")
            if not self.identity:
                raise Stop("Cannot identify the active ChatGPT account.")
        else:
            self.check()

    def same_account(self, other):
        return (self.plan, self.provider, self.base, self.identity) == (
            other.plan, other.provider, other.base, other.identity)

    def overrides(self, binary):
        return {"model": self.cfg["model"], "reasoning_effort": self.cfg.get("reasoning_effort"),
                "auth": "chatgpt" if self.plan else self.mode, "provider": self.provider,
                "api_base": self.base, "api_key_env": self.env,
                "mlld_bin": str(Path(binary).absolute()), "mlld_box": "on",
                "shell_environment_policy": {"inherit": "core"}}

    @property
    def label(self):
        return "ChatGPT" if self.plan else self.provider

    def restore(self, history, previous, transfer):
        plan = history.pure("settings.mld", "transition", previous=previous, requested=self.requested,
                            transfer=transfer)
        model = plan["model"] or self.cfg["model"]
        if not isinstance(model, str) or not model.isprintable() or any(c.isspace() for c in model):
            raise Stop("Invalid saved model.")
        # A saved choice may select model parameters, never a gateway route or credential.
        if model != self.cfg["model"]:
            self.cfg.update(session.model_changes(self.cfg, model), model=model)
        if self.requested["effort"] is not None:
            self.cfg["reasoning_effort"] = self.effort(self.cfg, plan["effort"])
        elif plan["effort"]:
            self.cfg["reasoning_effort"] = session.fit_effort(plan["effort"], session.model_efforts(self.cfg))
        return plan["convert"]

    @property
    def options(self):
        return {k: self.cfg[k] for k in ("request_extra", "send_reasoning", "max_output_tokens", "stream")
                if k in self.cfg}

    def __init__(self, store, cfg):
        self.cfg = cfg
        self.store = store
        self.provider = cfg["provider"]
        self.base = str(cfg.get("api_base") or "").rstrip("/")
        self.mode = cfg.get("auth") or "auto"
        self.env = cfg.get("api_key_env")
        default = providers.get(self.provider)
        own = self.base == default.api_base.rstrip("/")
        # No implicit billing change when a subscription expires or is signed out.
        self.plan = self.provider == providers.RESPONSES and own and self.mode in ("auto", "chatgpt")
        self.sdk = self.identity = None
        if self.plan:
            return
        if self.provider == providers.COPILOT:
            if (not own or self.mode != "auto" or cfg.get("gateway") or cfg.get("request_extra")
                    or cfg.get("max_output_tokens") or self.env not in (None, default.api_key_env)):
                raise Stop("Copilot requires its official SDK connection without custom request options.")
            self.sdk = copilot.Bridge(home=store.root)
            self.access = self.identity = None
            self.hostname = "api.githubcopilot.com"
            return
        if self.mode not in ("api_key", "auto", "none"):
            raise Stop("Unsupported provider authentication or subscription address.")
        url = urlsplit(self.base)
        self.local = url.hostname in ("localhost", "127.0.0.1")
        if (not url.hostname or not re.fullmatch(r"[a-zA-Z0-9.-]+(:[0-9]+)?", url.netloc)
                or url.query or url.fragment or any(ord(c) <= 32 for c in self.base)
                or not (url.scheme == "https" or (self.local and url.scheme == "http"))):
            raise Stop("Set api_base to an HTTPS endpoint or a local server without embedded credentials.")
        self.hostname, self.authority = url.hostname, url.netloc
        if self.mode == "none":
            self.env = None
        self.access = self.key()
        if self.access is not None and not isinstance(self.access, str):
            raise Stop("Invalid API key configuration.")
        if not self.access and (self.env or self.provider == providers.ANTHROPIC or self.mode == "api_key"):
            raise SetupNeeded("Missing provider API key. Run `firmhand login` or set the configured key variable.")
        self.identity = agent.sha(json.dumps([self.provider, self.base, self.access]).encode())

    def key(self):
        if self.env:
            return os.environ.get(self.env) or self.store.api_keys().get(self.env)
        return None

    def check(self):
        if self.sdk:
            try:
                status = self.sdk.request("status")
            except copilot.CopilotError:
                raise Stop("Cannot check Copilot sign-in. Install the copilot extra and run `firmhand login copilot`.")
            login = status.get("login")
            if not status.get("authenticated") or not login:
                raise Stop("Cannot identify the signed-in GitHub account. Run `firmhand login copilot`.")
            if self.identity is not None and login != self.identity:
                raise Stop("The active Copilot account changed during this session.")
            self.identity = login
            return
        if self.key() != self.access:
            raise Stop("Provider credential changed during the session; stopped before sending.")

    def call_sdk(self, body):
        self.check()
        try:
            return self.sdk.request("call", {**body, "expected_login": self.identity})
        except copilot.CopilotError as error:
            # SDK errors can echo request content. Only pass the numeric status to the retry planner.
            return {"http": error.status}

    def inputs(self):
        return dict(self.options, provider=self.provider, base=self.base, hostname=self.hostname,
                    keyed=bool(self.access))

    @contextlib.contextmanager
    def driver(self, root):
        if self.sdk:
            yield root
            return
        # mlld requires a literal host in a secret declaration. Only substitute a validated DNS name;
        # no secret, user data or arbitrary URL enters the module source.
        with tempfile.TemporaryDirectory(prefix="firmhand-provider-") as tmp:
            path = Path(tmp)
            for source in [*root.glob("*.mld"), *root.glob("providers/*.mld"), root / "mlld-config.json"]:
                target = path / source.relative_to(root)
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
            module = path / "providers/transport.mld"
            script = module.read_text().replace("provider.invalid", self.hostname)
            if self.local:
                hosts = json.dumps([self.authority])
                script = "policy @endpoint = { * { http: { private_hosts: " + hosts + " } } }\n" + script
            module.write_text(script)
            yield path
