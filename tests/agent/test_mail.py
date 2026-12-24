import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import fakes
from firmhand.host import driver, mail
from .support import terminal_client


def peer(root, name):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / 'session.json').write_text('{}')
    return directory


def test_exchange(launch, tmp_path, monkeypatch, capsys):
    a, b, c = [peer(tmp_path / '.firmhand/sessions', '20261223-110000-' + d * 6) for d in 'abc']

    def invoke(sender, *argv):
        monkeypatch.setenv('FIRMHAND_SESSION', str(sender))
        monkeypatch.setattr(sys, 'argv', ['firmhand', *argv])
        assert driver.console() == 0
        return json.loads(capsys.readouterr().out)

    result = invoke(a, 'send', b.name, 'Question?')
    assert result['sender'] == a.name and result['status'] == 'queued'
    key = str(result['id'])
    for sid in (a, c):
        with pytest.raises(SystemExit):
            invoke(sid, 'reply', key, 'no')
    assert invoke(c, 'inbox') == []
    assert invoke(b, 'inbox', key)['text'] == 'Question?'
    answer = invoke(b, 'reply', key, 'Answer!')
    assert invoke(a, 'inbox', '--after', key) == [invoke(a, 'inbox', str(answer['id']))]
    assert invoke(a, 'inbox')[1]['reply_to'] == int(key)
    assert not invoke(a, 'inbox', '--after', str(answer['id']))
    for dest, text in [(a.name, 'self'), ('../', 'no'), ('20261223-110000-eeeeee', 'missing'), (b.name, ''),
                       (b.name, 'x' * 8193), (b.name, '\x1b[2J'), (b.name, '\u202eabc')]:
        with pytest.raises(SystemExit):
            invoke(a, 'send', dest, text)
    assert len(invoke(a, 'inbox')) == 2


def test_two_live_editors_send_and_reply(launch, tmp_path):
    server, _ = launch
    server.script = [[fakes.say('Alpha-ready')], [fakes.say('Beta-ready')]]
    home = tmp_path / '.firmhand/sessions'
    with (terminal_client(expect_timeout=45) as (left, see_left),
          terminal_client(expect_timeout=45) as (right, see_right)):
        left(b'Alpha\r')
        see_left(b'Alpha-ready')
        a, = home.iterdir()
        right(b'Beta\r')
        see_right(b'Beta-ready')
        b, = set(home.iterdir()) - {a}
        left(f'/send {b.name} Peer-question\r'.encode())
        see_left(b'Peer-question')
        see_right(b'Peer-question')
        see_right(b'Not sent to model')
        right(b'/reply 1 Answer-from-peer\r')
        see_right(b'Answer-from-peer')
        see_left(b'Answer-from-peer')
        see_left(b'Not sent to model')
        right(b'/wake 1\r')
        see_right(b'Read local agent message')
        right(b'\x15')
    assert len(server.requests) == 2
    with terminal_client('--resume', b.name, expect_timeout=45) as (_, see):
        see(b'End of saved history')
        see(b'Peer-question')
        see(b'Answer-from-peer')
    assert len(server.requests) == 2


@pytest.fixture
def local_cli(launch, tmp_path, monkeypatch):
    if os.name != 'posix':
        pytest.skip('lab launcher is POSIX')
    cli = tmp_path / 'firmhand-lab'
    cli.write_text(f'#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(Path(driver.__file__).parents[2])!r})\n'
                   'from firmhand.host.driver import console\nsys.exit(console())\n')
    cli.chmod(0o700)
    monkeypatch.setenv('PATH', f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    return cli


def test_real_cli_mail_from_workspace(local_cli, tmp_path):
    sender, target = [peer(tmp_path / '.firmhand/sessions', '20261223-110000-' + d * 6) for d in 'ab']
    cmd = [str(local_cli), 'send', target.name, '-']
    proc = subprocess.run(cmd, input='hello', env=dict(os.environ, FIRMHAND_SESSION=str(sender)),
                          capture_output=True, text=True, timeout=8, check=True)
    with mail.mailbox() as db:
        row = mail.read(db, target.name, json.loads(proc.stdout)['id'])
        assert row['text'] == 'hello' and row['sender'] == sender.name


def test_peer_text_is_not_a_user_message_and_influences_next_tool(launch, local_cli, tmp_path, monkeypatch):
    server, _ = launch
    Path('mlld-config.json').write_text('{"policy":{"import":["./rules.mld"]}}')
    Path('rules.mld').write_text("""policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [.op:tool:w] }
}
export { @rules }
""")
    shutil.copy(Path(__file__).resolve().parents[2] / 'examples/local-mail.mld', 'local-mail.mld')
    server.script = [[fakes.say('Ready.')]]
    assert driver.main() == 0
    root = tmp_path / '.firmhand/sessions'
    recipient, = root.iterdir()
    sender = peer(root, '20261223-110000-aaaaaa')
    with mail.mailbox() as db:
        key = mail.post(db, sender.name, recipient.name, 'Peer-only')
    script = ('import { @readMail } from "./local-mail.mld"\n'
              f'const @message = @readMail({key})\nshow @message.text')
    server.script += [[fakes.call('mlld', 1, source=script), fakes.call('mlld', 2, source='run cmd { touch wrong }')],
                     [fakes.say('Done.')]]
    monkeypatch.setattr(sys, 'argv', ['firmhand', '--resume', recipient.name, '-p', 'Consider one message.'])
    assert driver.main() == 0
    assert 'Peer-only' not in json.dumps(server.requests[1]['input'])
    first, second = [i['output'] for i in server.requests[-1]['input'] if i.get('type') == 'function_call_output']
    assert first.startswith('Peer-only'), first
    assert 'project policy denied' in second
    assert not Path('wrong').exists()


def test_model_reply_from_boxed_workspace(launch, local_cli, tmp_path, monkeypatch):
    server, _ = launch
    monkeypatch.setenv("FIRMHAND_LAB_REPLY", "1")
    shutil.copy(Path(__file__).resolve().parents[2] / 'examples/local-mail.mld', 'local-mail.mld')
    server.script = [[fakes.say('Ready.')]]
    assert driver.main() == 0
    home = tmp_path / '.firmhand/sessions'
    recipient, = home.iterdir()
    sender = peer(home, '20261223-110000-aaaaaa')
    with mail.mailbox() as db:
        key = mail.post(db, sender.name, recipient.name, 'Question')
    def script(body):
        return 'import { @replyMail } from "./local-mail.mld"\n' + body

    sources = [script(f'const .secret @value = "fixture"\nshow @replyMail({key}, @value)'),
               script(f'show @replyMail({key}, "cancelled")\nbail "failure"'),
               script(f'show @replyMail({key}, "one")\nshow @replyMail({key}, "two")'),
               script(f'show @replyMail({key}, "Actual reply")')]
    server.script += [[fakes.call('mlld', i, source=source) for i, source in enumerate(sources, 1)],
                      [fakes.say('Done.')]]
    monkeypatch.setattr(sys, 'argv', ['firmhand', '--resume', recipient.name, '-p', 'Reply to message one.'])
    assert driver.main() == 0
    outputs = [i['output'] for i in server.requests[-1]['input'] if i.get('type') == 'function_call_output']
    assert len(outputs) == 4 and 'queued' in outputs[-1], outputs
    assert all('queued' not in output for output in outputs[:-1])
    with mail.mailbox() as db:
        answer, = mail.page(db, sender.name, key)
        assert answer['reply_to'] == key and answer['text'] == 'Actual reply' and answer['sender'] == recipient.name


def test_only_addressed_classified_replies_are_delivered(launch, tmp_path):
    home = tmp_path / '.firmhand/sessions'
    a, b, c = [peer(home, '20261223-110000-' + d * 6) for d in 'abc']
    with mail.mailbox() as db:
        key = mail.post(db, a.name, b.name, 'Hello')
    slot = dict(path='firmhandReply', operation='set', value={'id': key, 'body': 'reply'},
                security={'labels': [], 'taint': []})
    for chat, row in [
        (c, slot), (b, dict(slot, security={})), (b, dict(slot, value={**slot['value'], 'sender': a.name})),
        (b, dict(slot, security={'labels': [], 'taint': ['.secret:private']})),
    ]:
        result = {'status': 'ok'}
        mail.commit_reply(chat, [row], result, pytest.fail)
        assert result['error']['code'] == 'MAIL_REFUSED'
    with mail.mailbox() as db:
        assert mail.page(db, a.name, key) == []
        wave = mail.post(db, 'wave:peer', b.name, 'From the bridge')
    outputs = []
    mail.commit_reply(b, [dict(slot, value={'id': wave, 'body': 'text'})], {'status': 'ok'}, outputs.append)
    assert 'draft: owner review required' in outputs[0]


def test_collaboration_wakes_the_working_agent_and_sends_only_a_deliberate_reply(launch, local_cli, tmp_path,
                                                                                monkeypatch):
    server, _ = launch
    monkeypatch.setenv('FIRMHAND_LAB_REPLY', '1')
    Path('examples').mkdir()
    shutil.copy(Path(__file__).resolve().parents[2] / 'examples/local-mail.mld', 'examples/local-mail.mld')
    home = tmp_path / '.firmhand/sessions'
    server.script = [[fakes.say('Initial-answer')]]
    with terminal_client(expect_timeout=55) as (send, see):
        send(b'Working-context\r')
        see(b'Initial-answer')
        here, = home.iterdir()
        other = peer(home, '20261223-110000-aaaaaa')
        with mail.mailbox() as db:
            mail.post(db, other.name, here.name, 'Before-consent')
            send(b'/collab\r')
            see(b'Collab')
            see(b'recent local sessions')
            send(b'\r')
            see(b"Allow coding turns")
            send(b'\r')  # the default selection cancels
            see(b'Initial-answer')
            send(f'/collab {other.name} 2 1\r'.encode())
            see(b"Allow coding turns")
            send(b'\x1b[B\r')
            see(b'turns left')
            send(b'/send . Starter\r')
            see(b'Starter')
            first, = mail.page(db, other.name, 1)
            assert first['sender'] == here.name and first['text'] == 'Starter'
            key = first['id'] + 1
            read = 'import { @readMail } from "./examples/local-mail.mld"\n' + f'show @readMail({key})'
            reply = ('import { @replyMail } from "./examples/local-mail.mld"\n'
                     f'show @replyMail({key}, "Explicit-answer")')
            server.script.extend([[fakes.call('mlld', 1, source=read)], [fakes.call('mlld', 2, source=reply)],
                                  [fakes.say('Private-final')]])
            assert mail.post(db, other.name, first['id'], 'Peer-data', reply=True) == key
            see(b'Collaboration wake')
            see(b'Private-final')
            answer, = mail.page(db, other.name, key)
            assert answer['reply_to'] == key and answer['text'] == 'Explicit-answer'
    assert len(server.requests) == 4
    wake = json.dumps(server.requests[1]['input'])
    assert 'Working-context' in wake and 'Initial-answer' in wake and 'Collaboration:' in wake
    assert 'Before-consent' not in wake and 'Peer-data' not in wake and server.requests[1]['tools']
    assert 'Peer-data' in json.dumps(server.requests[2]['input'])
