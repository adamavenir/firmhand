"""A workspace policy session shared between host checks and model-authored scripts."""
import base64
import contextlib
import re
import uuid
from functools import partial
from pathlib import Path

from firmhand.runtime import mlldlive

from . import mail
from .connection import Stop


class Project(mlldlive.HostSession):
    # Reuse the runtime's conservative write check and classification-only result records.
    # A script needs exclusive ownership of the file-backed session between these two operations.
    def __init__(self, live, session):
        self.live = live
        self.key = dict(name="firmhand", host="firmhand", session=session)

    def _persist(self, req):
        return self._result(req)

    @contextlib.contextmanager
    def opened(self, parent=None):
        req = self.live.request("tape:open", **self.key, basePath=self.live.cwd, forkedFrom=parent, lockWaitMs=0)
        try:
            self.tape = self._result(req)["tape"]
            try:
                yield
            finally:
                self.close()
        except BaseException:
            self.live.kill(req.proc)
            raise

    def verify(self, session, **options):
        params = {**self.key, "session": session, "basePath": self.live.cwd}
        result = self._result(self.live.request("tape:verify", **params, **options))
        if not result.get("verified") or not result.get("files"):
            raise RuntimeError("Missing or invalid project policy tape")
        return result["files"]

    def migrate(self, path, session):
        # Earlier versions kept classification-only host records as deltas under the session lock.
        # Never copy a private conversation tape, payloads or unverifiable bytes into a checkout.
        store = mlldlive.TapeStore(path, True).load()
        if store["payloads"]:
            raise RuntimeError("Unexpected policy payloads")
        for row in self.verify(session, store=store):
            run = row["runId"]
            target = Path(row["path"])
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", run) or target.name != run + ".tape.jsonl":
                raise RuntimeError("Invalid policy run")
            if any(folder.is_symlink() for folder in list(target.parents)[:3]):
                raise RuntimeError("Symlinked policy tape directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(store["files"][run], validate=True)
            try:
                with target.open("xb") as f:
                    f.write(data)
            except FileExistsError:
                if target.is_symlink() or target.read_bytes() != data:
                    raise RuntimeError("Conflicting policy run") from None

    @classmethod
    def for_tool(cls, worker, live):
        meta = worker.meta
        current, parent = meta.get("mlld_session"), meta.get("mlld_parent_session")
        enabled = worker.cfg.get("mlld_host_session")
        if enabled is None:
            cwd = Path(live.cwd).resolve()
            enabled = bool(current or parent or any((p / "mlld-config.json").is_file() for p in (cwd, *cwd.parents)))
        if not isinstance(enabled, bool):
            raise ValueError("Invalid project policy setting")
        if not enabled:
            return None
        project = cls(live, current or uuid.uuid4().hex)
        if meta.get("mlld_store"):
            project.migrate(worker.state_dir / "mlld.jsonl", current or parent)
        if current or parent:
            project.verify(current or parent)
        return project

    @classmethod
    def execute(cls, host, live, args, cmd, timeout, write):
        def run(**options):
            if not mail.enabled():
                return host.process_script(live, cmd, timeout, write, **options)
            writes = []
            result = host.process_script(live, cmd, timeout, write, collect_writes=writes, **options)
            if writes:
                host._check_cancel()
                mail.commit_reply(host.h, writes, result, write)
            return result

        project = cls.for_tool(host, live)
        if not project:
            return run()
        with project.opened(host.meta.get("mlld_parent_session")):
            host.meta.update(mlld_session=project.key["session"], mlld_store=False)
            host.save_meta()
            key, check = project.check(args)
            verdict = check.get("verdict")
            if verdict != "allow":
                reason = "requires approval" if verdict == "ask" else "denied"
                write(f"mlld: project policy {reason}; the script was not run\n")
                return {"status": "denied", "denials": [{"verdict": verdict, "check": check.get("check")}]}
        result = run(host_session={**project.key, "author": "model"})
        if (result.get("error") or {}).get("code") != "INVALID_REQUEST":
            with project.opened():
                project.record(key, result)
        return result


class WorkspaceTools:
    """Shared execution boundary for console and streaming turns."""

    def run_script(self, history, call_id, args, number, seconds):
        return self.host.execute_script(args, number, self.dispatch, partial(history.tool_output, call_id),
                                        seconds=seconds, blocked=self.blocked)

    def blocked(self, reason):
        self.tool_status = "blocked"
        return reason

    def dispatch(self, live, args, cmd, timeout, write):
        self.host._check_cancel()
        try:
            result = Project.execute(self.host, live, args, cmd, timeout, write)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            self.host._check_cancel()
            raise Stop("Cannot verify or update workspace policy history; check mlld and the project tape.") from exc
        if (result.get("error") or {}).get("code") == "INVALID_REQUEST":
            raise Stop("Model-authored workspace sessions require mlld with host_session.author support.")
        self.tool_security = result.get("security") or {}
        self.tool_status = result["status"]
        return result
