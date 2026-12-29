"""Harbor adapter: the whole Firmhand runtime runs inside the task container.

    harbor run -p tasks/<task> -a firmhand.integrations.harbor:FirmhandAgent -m gpt-6-astra \
        --ak reasoning_effort=high --ak api_base=http://<proxy>/v1

api_base includes the API version (".../v1"); a tagged proxy path keeps its tag, e.g. http://<host>:<port>/t/<job>/v1.
The image provides mlld, or pass --ak mlld_binary=/host/path/to/a/container-compatible/mlld.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import shutil
import time
from pathlib import Path
from typing import Any

try:
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except ImportError as exc:      # not a dependency of firmhand: only benchmark runs need it, and it needs Python 3.12
    raise ImportError("the Harbor adapter needs the harbor package, which Firmhand does not install: "
                      "`pip install harbor` (Python 3.12 or later) in the environment that runs `harbor run`") from exc

import firmhand
from firmhand.host import AGENT_DIR
from firmhand.host.connection import endpoint, provider_project

log = logging.getLogger("firmhand.harbor")
ENV_NOTE = "<environment>\ncwd: {workdir} (the task's container; you are {user})\n</environment>\n\n"


def _coerce(raw: str, like: Any) -> Any:
    bool_words = ("1", "0", "true", "false", "yes", "no", "on", "off")
    if isinstance(like, bool) or (like == "auto" and raw.lower() in bool_words):
        return raw.lower() in ("1", "true", "yes", "on")
    if like is None or isinstance(like, (int, float)):
        try:
            return int(raw) if "." not in raw else float(raw)
        except ValueError:
            return None if raw.lower() in ("null", "none") else raw
    if isinstance(like, (dict, list)):          # e.g. --ak 'pricing_per_token={"input": 5e-6, ...}'
        return raw if isinstance(raw, (dict, list)) else json.loads(raw)
    return raw


class FirmhandAgent(BaseAgent):
    SUPPORTS_ATIF = False

    def __init__(self, logs_dir: Path, model_name: str | None = None, logger: logging.Logger | None = None,
                 mcp_servers=None, skills_dir: str | None = None, *args, extra_env=None, load_trajectory=None,
                 environment_logs_dir=None, **kwargs) -> None:
        super().__init__(logs_dir, model_name, logger, mcp_servers, skills_dir, *args, extra_env=extra_env,
                         load_trajectory=load_trajectory, environment_logs_dir=environment_logs_dir)
        self.overrides: dict[str, Any] = dict(kwargs)
        self.root = str(self.overrides.pop("session_root", "/firmhand"))
        self.binary = self.overrides.pop("mlld_binary", None)
        self._user = "root"
        self._context: AgentContext | None = None
        self._t0 = 0.0

    @staticmethod
    def name() -> str:
        return "firmhand"

    def version(self) -> str | None:
        return firmhand.__version__

    # ------------------------------------------------------------------ #
    def _config(self) -> dict[str, Any]:
        cfg = json.loads((AGENT_DIR / "catalog.json").read_text())["defaults"]
        cfg.update(stream=False, prompt_cache_key=False, auth="api_key")
        # Flat prices keep the status line comparable with benchmark records.
        cfg.update(pricing_per_token={"input": 1e-5, "cached_input": 1e-6, "output": 5e-5})
        if self.model_name:
            cfg["model"] = self.model_name.split("/", 1)[-1]
        for key, raw in self.overrides.items():
            if key in cfg and key != "_doc":
                cfg[key] = _coerce(raw if isinstance(raw, (dict, list)) else str(raw), cfg[key])
            else:
                self.logger.warning("firmhand: ignoring unknown agent kwarg %s", key)
        cfg["user"] = self._user
        base = cfg["api_base"].rstrip("/")
        if cfg["provider"] == "anthropic":
            if "api_base" not in self.overrides:
                base = "https://api.anthropic.com"
            if "api_key_env" not in self.overrides:
                cfg["api_key_env"] = "ANTHROPIC_API_KEY"
        official = "https://api.anthropic.com" if cfg["provider"] == "anthropic" else "https://api.openai.com/v1"
        if base != official:
            if self.overrides.get("auth", "none") != "none":
                raise ValueError("Harbor proxies must be unkeyed; use auth=none")
            cfg["auth"] = "none"
        cfg["api_base"] = base
        return cfg

    async def setup(self, environment: BaseEnvironment) -> None:
        u = await environment.exec("id -un 2>/dev/null || id -u")
        self._user = (u.stdout or "").strip() or "an unknown user"
        # A fresh directory makes the metadata glob unambiguous even if an image contains an earlier run.
        if not self.root.startswith("/") or "\n" in self.root:
            raise ValueError("session_root must be an absolute directory")
        probe = (
            f'for base in {shlex.quote(self.root)} "$HOME/.firmhand" /tmp /var/tmp; do '
            'mkdir -p "$base" 2>/dev/null && mktemp -d "$base/firmhand.XXXXXXXX" 2>/dev/null && exit 0; '
            'done; exit 1'
        )
        r = await environment.exec(probe)
        if r.return_code or not (r.stdout or "").strip().startswith("/"):
            raise RuntimeError("firmhand setup failed: no writable harness root")
        self._stage = r.stdout.strip()
        self.root = self._stage + "/harness"
        if self.binary:
            target = self._stage + "/upload"
            await environment.upload_file(Path(self.binary), target)
            # docker cp may assign ownership to root; copy as the task user before chmod.
            self._bin = self._stage + "/mlld"
            cmd = f"cp {shlex.quote(target)} {shlex.quote(self._bin)} && chmod 700 {shlex.quote(self._bin)}"
            if (await environment.exec(cmd)).return_code:
                raise RuntimeError("firmhand: cannot install the supplied mlld binary")
        else:
            self._bin = "mlld"
        check = await environment.exec(f"{shlex.quote(self._bin)} --version && (command -v flock || command -v perl)")
        if check.return_code:
            raise RuntimeError("Install mlld (merged #719) and flock in the image or supply --ak mlld_binary=PATH")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self._context = context
        self._t0 = time.time()
        cfg = self._config()
        base = cfg["api_base"]
        # Validate the authority before rendering a literal private-host policy. Only the unkeyed
        # harness proxy can be plain HTTP; never relax standalone's credential destination checks.
        secure = "https:" + base[5:] if base.startswith("http://") else base
        hostname, authority, _ = endpoint(secure)
        stage = self._stage + "/agent"
        with provider_project(AGENT_DIR, hostname, authority, cfg["auth"] == "none") as src:
            for script in AGENT_DIR.glob("*.sh"):
                shutil.copyfile(script, src / script.name)
            (src / "direct.json").write_text(json.dumps(cfg), encoding="utf-8")
            task = ENV_NOTE.format(user=self._user, workdir=cfg["workdir"]) + instruction.strip()
            (src / "questions.json").write_text(json.dumps([task]), encoding="utf-8")
            for f in [src, *src.rglob("*")]:
                f.chmod(0o755 if f.is_dir() else 0o644)
            await environment.upload_dir(src, stage)
        root = shlex.quote(self.root)
        install = f"mkdir -p {root}/agent && cp -R {shlex.quote(stage)}/. {root}/agent/"
        if (await environment.exec(install)).return_code:
            raise RuntimeError("firmhand: could not install the native agent")
        cmd = f"sh {root}/agent/direct.sh --conversation --config {root}/agent/direct.json"
        if base.startswith("http://"):
            cmd += " --harbor-proxy " + shlex.quote(base)
        cmd += f" < {root}/agent/questions.json > {root}/result.json 2> {root}/stderr.log"
        env = {"FIRMHAND_HOME": self.root, "FIRMHAND_MLLD_BIN": self._bin, "MLLD_BOX": cfg["mlld_box"]}
        poller = asyncio.create_task(self._poll_meta(environment))
        try:
            r = await environment.exec(cmd, cwd=cfg["workdir"], env=env)
            if r.return_code:
                raise RuntimeError(f"Native Firmhand launcher exited {r.return_code}; see harness/stderr.log")
        finally:
            poller.cancel()
            try:
                await poller
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            try:
                await self._refresh(environment)
            except Exception:
                log.warning("firmhand: could not read final usage", exc_info=True)
            try:
                await environment.download_dir(self.root, self.logs_dir / "harness")
            except Exception:  # noqa: BLE001
                log.warning("firmhand: could not download the harness dir", exc_info=True)

    # ------------------------------------------------------------------ #
    async def _poll_meta(self, environment: BaseEnvironment) -> None:
        while True:
            await asyncio.sleep(60)
            try:
                await self._refresh(environment)
            except Exception:  # noqa: BLE001
                log.debug("firmhand: meta poll failed", exc_info=True)

    async def _refresh(self, environment: BaseEnvironment) -> None:
        r = await environment.exec(f"cat {shlex.quote(self.root)}/sessions/*/.state/meta.json 2>/dev/null")
        if r.return_code != 0 or not (r.stdout or "").strip():
            return
        meta = json.loads(r.stdout)
        ctx = self._context
        if ctx is None:
            return
        ctx.n_input_tokens = int(meta.get("input_tokens") or 0)
        ctx.n_cache_tokens = int(meta.get("cached_tokens") or 0)
        ctx.n_output_tokens = int(meta.get("output_tokens") or 0)
        ctx.cost_usd = float(meta.get("cost_usd") or 0.0)
        ctx.metadata = {
            "harness": "firmhand", "version": firmhand.__version__, **{k: v for k, v in meta.items() if k != "t0"},
            "run_elapsed_s": round(time.time() - self._t0, 1), "logs": str(self.logs_dir / "harness"),
        }
