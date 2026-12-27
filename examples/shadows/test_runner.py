"""Offline tests only. Worker doubles never invoke a provider."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import runner


class Drafts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root / "outbox"
        self.rows = []
        self.calls = []
        self.add("initial finding")

    def add(self, text):
        self.rows.append({"at": {"string": f"a/{len(self.rows)}"}, "text": text})

    def load(self):
        return {"policy": "use evidence", "rows": self.rows}

    def worker(self, policy, packet):
        self.calls.append(packet)
        return f"draft {len(self.calls)}"

    def step(self, worker=None, ticket=None, retry=None):
        return runner.step(self.home, "task", self.load, worker, ticket, retry)

    def commit(self):
        return self.step(self.worker, self.step()["id"])

    def test_restart_correction_and_history_change(self):
        self.commit()
        self.assertEqual(self.step()["status"], "caught up")
        self.add("correction: pending")
        self.commit()
        self.assertEqual(self.calls[-1]["events"], self.rows[1:])
        self.assertEqual(self.calls[-1]["previous"], "draft 1")
        self.rows[0]["text"] = "rewritten"
        with self.assertRaisesRegex(ValueError, "history changed"):
            self.step()
        self.assertEqual(len(self.calls), 2)

    def test_stale_approval_and_single_writer(self):
        old = self.step()["id"]
        self.add("change")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.step(self.worker, old)
        self.assertEqual(self.calls, [])

        def concurrent(*args):
            with self.assertRaises(BlockingIOError):
                self.step()
            return "only draft"

        self.step(concurrent, self.step()["id"])
        self.assertEqual(self.step()["status"], "caught up")

    def test_unknown_outcome_freezes_batch_and_requires_explicit_retry(self):
        def interrupted(*args):
            raise KeyboardInterrupt

        ticket = self.step()["id"]
        with self.assertRaises(KeyboardInterrupt):
            self.step(interrupted, ticket)
        self.add("later note")
        (self.home / "task/feedback.txt").write_text("shorter")
        self.assertEqual(self.step()["status"], "unknown")
        with self.assertRaises(RuntimeError):
            self.step(self.worker, ticket)
        self.assertFalse(self.calls)
        self.assertEqual(self.step(self.worker, ticket, ticket)["remaining"], 1)
        self.assertEqual(self.calls[0]["feedback"], "")
        self.assertEqual(self.step()["packet"]["feedback"], "shorter")

    def test_feedback_revises_once_without_moving_cursor(self):
        self.commit()
        (self.home / "task/feedback.txt").write_text("state limits")
        self.assertEqual(self.commit()["count"], 1)
        self.assertEqual(self.calls[-1]["events"], [])
        self.assertEqual(self.step()["status"], "caught up")
        self.add("new evidence")
        self.commit()
        self.assertEqual(self.calls[-1]["feedback"], "")

    def test_batches_shrink_and_resume(self):
        self.add("a" * 30000)
        self.add("b" * 30000)
        self.assertEqual(self.commit()["remaining"], 1)
        self.assertEqual(self.commit()["remaining"], 0)
        self.assertEqual(self.step()["status"], "caught up")

    def test_explicit_defer_preserves_unresolved_batch_and_later_work(self):
        self.rows[0]["text"] = "x" * 49000
        self.add("later correction")
        plan = self.step()
        self.assertEqual(plan["status"], "blocked")
        with self.assertRaises(ValueError):
            self.step(self.worker, plan["id"])
        result = runner.step(self.home, "task", self.load, defer=plan["id"])
        self.assertEqual(result["status"], "deferred")
        self.assertEqual(self.commit()["remaining"], 0)
        self.assertEqual(self.calls[0]["events"], self.rows[1:])
        state = json.loads((self.home / "task/session.json").read_text())
        self.assertEqual(state["history"][0]["status"], "deferred")

    def test_oversized_answer_saved_and_can_be_abandoned_without_another_call(self):
        ticket = self.step()["id"]
        with self.assertRaisesRegex(ValueError, "Oversized"):
            self.step(lambda *_: "x" * 13000, ticket)
        self.assertTrue((self.home / "task" / f"oversized-{ticket}.json").exists())
        runner.step(self.home, "task", self.load, defer=ticket)
        self.assertEqual(self.step()["status"], "caught up")
        self.assertEqual(self.calls, [])

    def test_adapter_and_duplicate_address_refusal(self):
        from unittest.mock import patch
        shutil.copy(Path(runner.__file__).with_name("project.mld"), self.root)
        row = {"at": {"string": "r/e", "run": "r", "event": "e", "tape": "shadow-feed"}, "text": "hi"}
        with patch.object(runner, "invoke", return_value=runner.encode({"role":"task", "rows":[row, row]})):
            with self.assertRaises(ValueError):
                runner.project(self.root, "unavailable", "task")
        ok = runner.encode({"subtype": "success", "result": "answer"})
        with patch.object(runner, "invoke", return_value=ok) as fake:
            self.assertEqual(runner.opus("test", {}), "answer")
            cmd = fake.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        with patch.object(runner, "invoke", return_value=b'{"is_error":true}'):
            with self.assertRaises(RuntimeError):
                runner.opus("test", {})

    def test_timeout_stops_child(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            runner.invoke([sys.executable, "-c", "import time; time.sleep(10)"], self.root, timeout=0.2)

    @unittest.skipUnless(os.getenv("SHADOW_MLLD"), "set SHADOW_MLLD to a tape-address build")
    def test_real_tape_separate_roles_and_cursors(self):
        cli = os.environ["SHADOW_MLLD"]
        shutil.copy(Path(runner.__file__).with_name("project.mld"), self.root)
        (self.root / "mlld-config.json").write_text("{}")
        feed = ["--name", "shadow-feed", "--host", "test", "--session", "demo", "--json"]
        runner.invoke([cli, "tape", "open", *feed, "--base-path", str(self.root)], self.root)
        addresses = {}
        for role in (*runner.ROLES, "other"):
            answer = runner.invoke([cli, "tape", "record", *feed, "--kind", "note", "--note-kind", role,
                                    "--text", f"{role} only"], self.root)
            addresses[role] = json.loads(answer)["event"]
        runner.invoke([cli, "tape", "close", *feed], self.root)
        for role in runner.ROLES:
            def load():
                return runner.project(self.root, cli, role)

            plan = runner.step(self.home, role, load)
            self.assertEqual(len(plan["packet"]["events"]), 1)
            event = plan["packet"]["events"][0]
            self.assertEqual(event["at"]["string"], addresses[role])
            self.assertEqual(event["text"], f"{role} only")
            runner.step(self.home, role, load, self.worker, plan["id"])
            self.assertEqual(runner.step(self.home, role, load)["status"], "caught up")
        self.assertEqual(len(self.calls), 3)


if __name__ == "__main__":
    unittest.main()
