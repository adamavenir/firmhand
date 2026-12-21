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

from firmhand.runtime import agent, copilot, providers


class Stop(Exception):
    pass


class Connection:
    def __init__(self, store, cfg):
        self.store = store
        self.provider = cfg["provider"]
        self.base = str(cfg.get("api_base") or "").rstrip("/")
        self.mode = cfg.get("auth") or "auto"
        self.env = cfg.get("api_key_env")
        self.options = {k: cfg[k] for k in ("request_extra", "send_reasoning", "max_output_tokens", "stream")
                        if k in cfg}
        default = providers.get(self.provider)
        own = self.base == default.api_base.rstrip("/")
        # No implicit billing change when a subscription expires or is signed out.
        self.plan = self.provider == providers.RESPONSES and own and self.mode in ("auto", "chatgpt")
        if self.plan:
            return
        self.sdk = None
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
            raise Stop("Missing provider API key. Set api_key_env in the next configuration and supply the key.")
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
            for source in [*root.glob("*.mld"), root / "mlld-config.json"]:
                shutil.copyfile(source, path / source.name)
            module = path / "transport.mld"
            script = module.read_text().replace("provider.invalid", self.hostname)
            if self.local:
                hosts = json.dumps([self.authority])
                script = "policy @endpoint = { * { http: { private_hosts: " + hosts + " } } }\n" + script
            module.write_text(script)
            yield path
