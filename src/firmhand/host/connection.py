"""Trusted provider selection. A session file never chooses a credential or its destination."""
from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from firmhand import modelmetadata, session
from firmhand.runtime import agent, copilot, providers

from . import copy_project, project
from .history import History, HistoryError


class Stop(Exception):
    pass


class SetupNeeded(Stop):
    """A missing credential or incomplete connection, not a malformed settings file."""


class Connection:
    parameters = ("context_window", "max_output_tokens", "image_max_bytes", "request_extra", "service_tier",
                  "reasoning_effort")

    @classmethod
    def apply_parameters(cls, planner, cfg, model):
        options = cfg.get("model_options") or {}
        selected = options.get(model) or {}
        defaults = cfg["model_defaults"]
        base = planner.pure("settings.mld", "baseModel", model=model, known=list(agent.PRICING))
        window = session.context_window(model, base=base)
        # The planner needs precedence, not the contents of arbitrary request extensions.

        def facts(source, name):
            return {k: name if k == "request_extra" and source.get(k) is not None else source.get(k)
                    for k in cls.parameters}

        plan = planner.pure("settings.mld", "modelParameters", model=model, provider=cfg["provider"],
                            defaults=facts(defaults, "default"), selected=facts(selected, "selected"),
                            enabled=bool(options), window=window)
        if not isinstance(plan, dict) or set(plan).difference(cls.parameters):
            raise Stop("Invalid model parameter selection.")
        if "request_extra" in plan:
            source = selected if plan["request_extra"] == "selected" else defaults
            plan["request_extra"] = source.get("request_extra")
        cfg.update(plan, model=model)
        return base

    @classmethod
    def select(cls, store, provider=None, model=None, effort=None, *, binary, resuming=False, current=None,
               preset=None, cwd=None):
        if provider and provider not in providers.PROVIDERS:
            raise Stop("Choose a provider: " + ", ".join(providers.PROVIDERS))
        if model is not None and (not model or not model.isprintable() or any(c.isspace() for c in model)):
            raise Stop("Enter a model ID without spaces.")
        overrides = dict(preset or {})
        overrides.update({k: v for k, v in (("provider", provider), ("model", model)) if v})
        try:
            settings = session.read_settings()
            cfg = session.new_config(cwd or Path.cwd(), interactive=False, overrides=overrides, fit_reasoning=False)
            cfg["stream"] = settings.get("stream", True)
            if not cfg.get("model") or not cfg.get("api_base"):
                raise SetupNeeded("Set a model and api_base for this provider in config.json.")
            with contextlib.closing(History(binary, project())) as planner:
                base = cls.apply_parameters(planner, cfg, cfg["model"])
                if not resuming:
                    cls.resolve_effort(planner, cfg, effort, current=current)
            target = cls(store, cfg)
        except HistoryError as exc:
            raise Stop("Cannot select reasoning effort with mlld serve live.") from exc
        except (ValueError, session.SettingsError) as exc:
            raise Stop("Invalid provider configuration.") from exc
        if target.plan and not store.has_login():
            raise SetupNeeded("No ChatGPT subscription login. Run `firmhand login`.")
        target.catalog_name = base
        target.binary = binary
        target.requested = {"model": model, "effort": effort, "defaultModel": cfg["model"]}
        target.explicit_provider = provider
        return target

    @staticmethod
    def resolve_effort(planner, cfg, requested, *, current=None, saved=None):
        # Send catalog facts, not the full connection or its per-model request options.
        model = {"provider": cfg["provider"], "options": bool(cfg.get("model_options")),
                 "effort": cfg.get("reasoning_effort")}
        plan = planner.pure("settings.mld", "resolveEffort", model=model, offered=session.model_efforts(cfg),
                            levels=modelmetadata.LEVELS, fallback=agent.DEFAULT_CONFIG["reasoning_effort"],
                            requested=requested, current=current, saved=saved)
        if not isinstance(plan, dict) or "effort" not in plan:
            if isinstance(plan, dict) and plan.get("error"):
                raise Stop(plan["error"])
            raise Stop("Missing reasoning effort selection.")
        cfg["reasoning_effort"] = plan["effort"]

    def choose(self, command, *args):
        if len(args) != 1 and not (command == "/provider" and len(args) == 2):
            raise Stop("Use /model ID, /provider NAME [MODEL] or /effort LEVEL.")
        if command == "/provider":
            return self.select(self.store, *args, binary=self.binary)
        if command == "/effort":
            return self.select(self.store, self.explicit_provider, self.cfg["model"], args[0], binary=self.binary)
        current = {"provider": self.provider, "effort": self.cfg.get("reasoning_effort")}
        return self.select(self.store, self.explicit_provider, args[0], binary=self.binary, current=current)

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
        return {"model": self.cfg["model"], **{k: self.cfg[k] for k in self.parameters if k in self.cfg},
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
        model = plan["model"]
        if not isinstance(model, str) or not model or not model.isprintable() or any(c.isspace() for c in model):
            raise Stop("Invalid saved model.")
        # A saved choice may select model parameters, never a gateway route or credential.
        if model != self.cfg["model"]:
            self.catalog_name = self.apply_parameters(history, self.cfg, model)
        self.resolve_effort(history, self.cfg, self.requested["effort"], saved=plan["effort"])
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
        with copy_project(root) as path:
            module = path / "providers/transport.mld"
            script = module.read_text().replace("provider.invalid", self.hostname)
            if self.local:
                hosts = json.dumps([self.authority])
                script = "policy @endpoint = { * { http: { private_hosts: " + hosts + " } } }\n" + script
            module.write_text(script)
            yield path
