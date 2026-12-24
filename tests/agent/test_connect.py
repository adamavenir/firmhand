import asyncio
import json
import os
import threading
import time

import pytest

import fakes
from firmhand.host import exchange, mail
from .support import terminal_client


def test_two_connected_terminals(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say(word)] for word in ('Ready-left', 'Ready-right', 'First-reply', 'Second-reply')]
    home = tmp_path / '.firmhand/sessions'
    with (terminal_client(expect_timeout=55) as (left, see_left),
          terminal_client(expect_timeout=55) as (right, see_right)):
        left(b'Private-Alpha\r')
        see_left(b'Ready-left')
        a, = home.iterdir()
        right(b'Private-Beta\r')
        see_right(b'Ready-right')
        b, = set(home.iterdir()) - {a}
        left(f'/send {b.name} Old-message\r'.encode())
        see_left(b'Old-message')
        see_right(b'Old-message')
        for send, see, other in [(left, see_left, b.name), (right, see_right, a.name)]:
            send(f'/connect {other} 2 1\r'.encode())
            see(b'Enter to allow')
            send(b'\r')
            see(b'Connected')
        right(b'/inbox\r')
        see_right(b'Old-message')
        left(f'/send {b.name} Hello-peer\r'.encode())
        see_left(b'Hello-peer')
        see_right(b'tool-free wake')
        see_right(b'First-reply')
        see_left(b'First-reply')
        see_left(b'Second-reply')
        see_right(b'Second-reply')
        see_right(b'Not sent to model')
    assert len(server.requests) == 4
    for call, expected in zip(server.requests[2:], ('Hello-peer', 'First-reply')):
        raw = json.dumps(call)
        assert expected in raw and not call.get('tools')
        assert 'Private-' not in raw and 'Ready-' not in raw and 'Old-message' not in raw
    with mail.mailbox() as db:
        assert [r['reply_to'] for r in mail.page(db, a.name)] == [None, None, 2, 3]


@pytest.fixture
def peers(launch, tmp_path):
    ids = ['20261223-110000-' + d*6 for d in 'abc']
    for sid in ids:
        path = tmp_path / '.firmhand/sessions' / sid
        path.mkdir(parents=True)
        (path / 'session.json').write_text('{}')
    return ids


def test_terms(peers):
    a, b, c = peers
    assert exchange.terms(a, b) == (b, 10, 5, False)
    assert exchange.terms(a, b + ' 3 1 allow') == (b, 3, 1, True)
    for spec in [a, 'local', 'wave:x', 'missing', b+' 0', b+' 31', b+' 5 11', b+' 1 0', b+' abc']:
        with pytest.raises(mail.MailError):
            exchange.terms(a, spec)


def test_bounded_queue(peers):
    a, b, c = peers
    link = exchange.Exchange(a, b, 5, 2, 1)
    with mail.mailbox() as db:
        for sid in [b, c, 'wave:peer', b, b, b]:
            mail.post(db, sid, a, 'message')
        rows = mail.page(db, a)
        assert [link.offer(row) for row in rows] == [False, False, False, True, True, False]
        assert not link.offer(rows[3])
    calls = []

    def ask(prompt, text, stop):
        calls.append(json.loads(text))
        return 'NO_REPLY' if len(calls) == 1 else 'agreed'

    asyncio.run(link.run(lambda: True, ask, lambda _: None))
    assert len(calls) == 2 and link.remaining == 0 and not link.live()
    with mail.mailbox() as db:
        answer, = mail.page(db, a, 6)
        assert answer['reply_to'] == 5 and answer['text'] == 'agreed'


@pytest.mark.parametrize('action', ['disconnect', 'expire', 'manual'])
def test_stop_in_flight(peers, action):
    a, b, _ = peers
    link = exchange.Exchange(a, b, 5, 1, 0)
    with mail.mailbox() as db:
        key = mail.post(db, b, a, 'message')
        link.offer(mail.read(db, a, key))
    started, release = threading.Event(), threading.Event()

    def ask(prompt, text, stop):
        started.set()
        release.wait(5)
        return 'Late text'

    async def exercise():
        task = asyncio.create_task(link.run(lambda: True, ask, lambda _: None))
        assert await asyncio.to_thread(started.wait, 3)
        if action == 'disconnect':
            link.close()
        elif action == 'expire':
            link.deadline = time.monotonic() - 1
        else:
            with mail.mailbox() as db:
                mail.reply(db, a, key, 'Manual')
        release.set()
        await task

    asyncio.run(exercise())
    with mail.mailbox() as db:
        assert [r['text'] for r in mail.page(db, a, key)] == (['Manual'] if action == 'manual' else [])


def test_busy_terminal_does_not_wake_after_disconnect(peers):
    a, b, _ = peers
    link = exchange.Exchange(a, b, 5, 1, 0)
    calls = []

    async def exercise():
        link.offer(dict(id=1, sender=b, recipient=a))
        task = asyncio.create_task(link.run(lambda: False, lambda *args: calls.append(1), lambda _: None))
        await asyncio.sleep(0)
        link.close()
        await asyncio.wait_for(task, 2)

    asyncio.run(exercise())
    assert not calls and link.remaining == 1


def test_recent_peers_across_folders(peers, tmp_path):
    current, old, new = peers
    root = tmp_path / '.firmhand/sessions'
    for sid, age in [(old, 1500), (new, 10)]:
        (root / sid / 'session.json').write_text(json.dumps(dict(cwd='/outside/' + sid, title='Saved title')))
        log = root / sid / 'log'
        log.mkdir()
        journal = log / 'journal.jsonl'
        journal.write_text(json.dumps(dict(kind='tool_result', output='x' * 300000)) + '\n' +
                           json.dumps(dict(kind='user', text='question')) + '\n' +
                           json.dumps(dict(kind='assistant', text='last answer')) + '\n' +
                           json.dumps(dict(kind='tool_result', text='private')) + '\n{"kind":')
        when = time.time() - age
        os.utime(journal, (when, when))
    (root / '20261223-110000-dddddd').mkdir()
    (root / '20261223-110000-dddddd/session.json').write_text('invalid')
    rows = mail.recent_peers(current)
    assert [row[0] for row in rows] == [new, old]
    assert rows[1][2:] == ('/outside/' + old, 'Saved title', 'last answer')
    assert mail.recent_peers(current, limit=1) == rows[:1]


def test_recent_picker_previews_then_confirms(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say('Ready-here')]]
    home = tmp_path / '.firmhand/sessions'
    with terminal_client(expect_timeout=55) as (send, see):
        send(b'Local-question\r')
        see(b'Ready-here')
        send(b'/connect\r')
        see(b'No other local sessions')
        for i, letter in enumerate('ab'):
            peer = home / ('20261223-110000-' + letter * 6)
            (peer / 'log').mkdir(parents=True)
            (peer / 'session.json').write_text(json.dumps(dict(cwd='/elsewhere/' + letter, title='Lab ' + letter)))
            journal = peer / 'log/journal.jsonl'
            journal.write_text(json.dumps(dict(kind='user', text='\x1b[31mPeer-\nmessage ' + letter)))
            when = time.time() - 1500 - i * 60
            os.utime(journal, (when, when))
        send(b'/connect\r')
        see(b'recent local sessions')
        see(b'25m ago')
        see(b'/elsewhere/a')
        see(b'Peer- message a')
        send(b'\x1b')
        see(b'Local-question')
        send(b'/connect\r')
        see(b'recent local sessions')
        send(b'\x1b[B\r')
        see(b'Unverified local ' + peer.name.encode())
        see(b'Enter to allow')
        send(b'\r')
        see(b'Connected')
        see(b'wakes left')
        send(b'/connect\r')
        see(b'wakes left')
        send(b'/disconnect\r')
        see(b'stopped')
    assert len(server.requests) == 1
