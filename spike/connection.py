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

from firmhand.runtime import agent, providers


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
        self.plan = (self.provider == providers.RESPONSES and own and
                     (self.mode == "chatgpt" or (self.mode == "auto" and self.env in (None, default.api_key_env)
                                                 and store.has_login())))
        if self.plan:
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
        if not self.access and (self.env or self.provider == providers.ANTHROPIC or self.mode == "api_key"):
            raise Stop("Missing provider API key. Set api_key_env in the next configuration and supply the key.")
        self.identity = agent.sha(json.dumps([self.provider, self.base, self.access]).encode())

    def key(self):
        if self.env:
            return os.environ.get(self.env) or self.store.api_keys().get(self.env)
        return None

    def check(self):
        if self.key() != self.access:
            raise Stop("Provider credential changed during the session; stopped before sending.")

    def inputs(self):
        return dict(self.options, provider=self.provider, base=self.base, hostname=self.hostname,
                    keyed=bool(self.access))

    @contextlib.contextmanager
    def driver(self, root):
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
