import time

import pytest

from firmhand.host import mail, wave


def test_quiet_foreign_exchange_with_per_text_review(tmp_path, monkeypatch):
    monkeypatch.setenv('FIRMHAND_HOME', str(tmp_path))
    sent = []
    event = dict(N=1, ReplyTo=0, Text='! not a command', DroppedFiles=0)

    def request(**row):
        if row['op'] == 'poll':
            return {'messages': [event, dict(event, N=2, DroppedFiles=1), dict(event, N=3, Text='\x1b[1m'),
                                 dict(event, N=4, ReplyTo=2)]}
        sent.append(row)
        return {'n': 5}

    with mail.mailbox() as db:
        b = wave.Bridge(db, 'sid', 'wave:test', request)
        key, = b.receive()
        assert mail.read(db, 'sid', key)['text'] == event['Text']
        assert list(wave.Bridge(db, 'sid', 'wave:test', request).receive()) == []
        draft = mail.post(db, 'sid', key, 'local proposal', reply=True)
        assert not sent
        review = 'review ' + str(draft)
        assert b.send(review, lambda *_: False) is None
        with pytest.raises(mail.MailError):
            wave.Bridge(db, 'sid', 'wave:other', request).send(review, lambda *_: True)
        assert not sent
        assert b.send(review, lambda *a: a == ('wave:test', 'local proposal', 1)) == draft
        assert sent[0]['text'] == 'local proposal' and sent[0]['reply'] == 1
        with pytest.raises(mail.MailError):
            b.send(review, lambda *_: True)
        assert len(sent) == 1
        b.until = time.monotonic() - 1
        with pytest.raises(wave.Closed):
            b.send('send late', lambda *_: True)
        assert len(sent) == 1


def test_wave_rechecks_deadline_after_consent(tmp_path, monkeypatch):
    monkeypatch.setenv('FIRMHAND_HOME', str(tmp_path))
    with mail.mailbox() as db:
        b = wave.Bridge(db, 'sid', 'wave:test', lambda **r: pytest.fail('unexpected submission'))

        def expire(*args):
            b.until = 0
            return True

        with pytest.raises(wave.Closed):
            b.send('send hello', expire)
        with pytest.raises(mail.MailError):
            mail.check_text('do not send #k=…&t=…')


def test_wave_rejects_agent_or_noninteractive_invocation(monkeypatch):
    def unexpected(*args):
        pytest.fail('should not prompt for a link')

    monkeypatch.setattr(mail, "address", unexpected)
    monkeypatch.setattr(wave.getpass, 'getpass', unexpected)
    monkeypatch.setattr(wave.sys.stdin, 'isatty', lambda: True)
    monkeypatch.setattr(wave.sys.stdout, 'isatty', lambda: True)
    monkeypatch.setenv('FIRMHAND_SESSION', 'active')
    with pytest.raises(SystemExit) as stopped:
        wave.command(['local'])
    assert stopped.value.code == 2
    monkeypatch.delenv('FIRMHAND_SESSION')
    monkeypatch.setattr(wave.sys.stdin, 'isatty', lambda: False)
    with pytest.raises(SystemExit) as stopped:
        wave.command(['local'])
    assert stopped.value.code == 2


def test_wave_confirmation_displays_the_exact_text_and_requires_send(monkeypatch, capsys):
    text = 'message with a newline\nSEND'
    for response in ('', 'send', 'SEND'):
        monkeypatch.setattr('builtins.input', lambda _: response)
        assert wave.confirm('wave:test', text, 4) == (response == 'SEND')
        lines = capsys.readouterr().out.splitlines()
        assert 'wave:test' in lines[0] and 'event 4' in lines[0]
        assert lines[1:] == ['"message with a newline\\nSEND"']


def test_wave_card_is_not_a_prompt_and_wake_drafts_only_the_id(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from firmhand.host.terminal import Terminal

    monkeypatch.setenv('FIRMHAND_HOME', str(tmp_path))
    screen = object.__new__(Terminal)
    screen.directory = tmp_path / 'local-chat'
    screen.app = Mock()
    screen.closed = Mock()
    screen.closed.is_set.return_value = False
    screen.switch = None
    screen.log = Mock()
    screen.editor = SimpleNamespace(buffer=SimpleNamespace(text=''))
    screen.renderer = Mock()
    screen.messages = Mock()
    incoming = 'Peer says: /quit'
    with mail.mailbox() as db:
        event = dict(N=1, ReplyTo=0, DroppedFiles=0, Text=incoming)
        poll = Mock(return_value=dict(messages=[event]))
        key, = wave.Bridge(db, screen.session_id, "wave:peer", poll).receive()
    screen._mail('/inbox', '')
    card = screen.renderer.info.call_args.args[0].plain
    assert incoming in card and 'WWWave incoming' in card and 'Not sent to model' in card
    assert screen.editor.buffer.text == ''
    screen._mail('/wake', str(key))
    assert f'@readMail({key})' in screen.editor.buffer.text and incoming not in screen.editor.buffer.text
    screen.messages.put.assert_not_called()
