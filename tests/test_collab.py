import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from fakes import FakeResponses, say
from repl_driver import Driver, wait_until
from firmhand import collab, localmail, session


def test_wake_uses_current_session_without_stealing_input(tmp_path):
    srv = FakeResponses([[say("First answer")], [say("Keep my answer here")]])
    try:
        session.save_setting("api_base", srv.url)
        a, b = [session.create(tmp_path, interactive=True) for _ in range(2)]
        drv = Driver(a, tmp_path)
        drv.turn("Original context")
        drv.send(f"/collab {b.name} 1 1\r")
        wait_until(lambda: drv.app.asking == "Allow automatic coding turns?", what="consent")
        drv.send("\x1b[B\r")
        wait_until(lambda: drv.app.collab is not None and drv.app.prompt.app.is_running, what="grant")
        drv.send("draft")
        wait_until(lambda: drv.app.prompt.buffer.text == "draft")
        with localmail.mailbox() as db:
            key = localmail.post(db, b.name, a.name, "Peer-only text")
        time.sleep(0.7)
        assert len(srv.requests) == 1 and drv.app.prompt.buffer.text == "draft"
        drv.send("\x15")
        wait_until(lambda: len(srv.requests) == 2, what="coding wake")
        drv.wait_idle()
        assert drv.app.collab is None
        drv.quit()
        turn = srv.requests[1]
        body = json.dumps(turn['input'])
        assert 'Original context' in body and f'firmhand-lab inbox {key}' in body
        assert 'Peer-only text' not in body and turn['tools']
        with localmail.mailbox() as db:
            assert db.execute('SELECT count(*) FROM mail').fetchone()[0] == 1
    finally:
        srv.close()


def test_only_new_unanswered_peer_mail_can_wake(tmp_path):
    a, b, c = [session.create(tmp_path, interactive=True).name for _ in range(3)]
    for arg in (a, 'wave:x', 'local', b + ' 31', b + ' 1 6', b + ' 0', b + ' 1 1 allow'):
        with pytest.raises(localmail.MailError):
            collab.Request.parse(a, arg, native=False)
    request = collab.Request.parse(a, b, native=False)
    with localmail.mailbox() as db:
        localmail.post(db, b, a, 'old')
        grant = collab.Grant(request, 'target')
        localmail.post(db, c, a, 'unrelated')
        key = localmail.post(db, b, a, 'manual')
        localmail.post(db, a, key, 'already answered', reply=True)
        assert grant.next_key() is None
        first = localmail.post(db, b, a, 'new')
        assert grant.next_key() == first


@pytest.mark.parametrize('action', ['disconnect', 'expire', 'change'])
def test_pending_wake_cannot_cross_disconnect_expiry_or_account_change(tmp_path, action):
    a, b = [session.create(tmp_path, interactive=True).name for _ in range(2)]
    grant = collab.Grant(collab.Request.parse(a, b, native=False), 'original')
    owner = SimpleNamespace(collab=grant, renderer=SimpleNamespace(notice=lambda *args: None))
    with localmail.mailbox() as db:
        localmail.post(db, b, a, 'pending')

    async def exercise():
        ready = False
        task = asyncio.create_task(grant.listen(owner, lambda: ready, lambda: 'changed', pytest.fail))
        await asyncio.sleep(0)
        if action == 'disconnect':
            owner.collab = None
        elif action == 'expire':
            grant.deadline = time.monotonic() - 1
        else:
            ready = True
        await asyncio.wait_for(task, 3)
    asyncio.run(exercise())
    assert grant.remaining == 2 and owner.collab is None
