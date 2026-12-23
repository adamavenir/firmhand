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
