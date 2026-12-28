"""A foreground, owner-operated WWWave link. Never forward a mailbox automatically."""
import argparse
import contextlib
import getpass
import json
import os
from pathlib import Path
import select
import sqlite3
import subprocess
import sys
import time
import uuid
import warnings

from . import mail


class Closed(Exception):
    pass


@contextlib.contextmanager
def channel(binary, link, loopback=False):
    with subprocess.Popen([str(binary), *(['--loopback'] if loopback else [])], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8') as proc:
        def exchange(line):
            if '\n' in line or '\r' in line:
                raise Closed
            proc.stdin.write(line + '\n')
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 16)[0]:
                raise Closed
            frame = proc.stdout.readline()
            if not frame:
                raise Closed
            return json.loads(frame)

        try:
            info = exchange(link)
            prefix = 'loopback' if loopback else 'wwwave.dev'
            peer = f"wave:{prefix}:{info['connection']}:{info['role']}"
            yield peer, lambda **request: exchange(json.dumps(request, ensure_ascii=False))
        finally:
            proc.kill()


class Bridge:
    """The owner selects a single recipient. A relay message cannot select a session or an operation."""

    def __init__(self, db, sid, peer, request):
        self.db, self.sid, self.peer, self.request = db, sid, peer, request
        self.remaining = 10
        self.until = time.monotonic() + 1800
        db.execute('''CREATE TABLE IF NOT EXISTS wave_events (
            sid TEXT, peer TEXT, n INTEGER, mid INTEGER UNIQUE, PRIMARY KEY(sid,peer,n))''')

    def live(self):
        if time.monotonic() >= self.until:
            raise Closed

    def lookup(self, n):
        row = self.db.execute('SELECT mid FROM wave_events WHERE sid=? AND peer=? AND n=?',
                              (self.sid, self.peer, n)).fetchone()
        return row[0] if row else None

    def remember(self, n, mid):
        self.db.execute('INSERT INTO wave_events VALUES(?,?,?,?)', (self.sid, self.peer, n, mid))

    def receive(self):
        self.live()
        for event in self.request(op='poll')['messages'] or []:
            self.live()
            if event['DroppedFiles']:
                continue
            try:
                mail.check_text(event['Text'])
            except mail.MailError:
                continue
            self.db.execute('BEGIN IMMEDIATE')
            with self.db:
                if self.lookup(event['N']):
                    continue
                parent = self.lookup(event['ReplyTo'])
                if event['ReplyTo'] and not parent:
                    continue
                cur = self.db.execute('INSERT INTO mail(sender,recipient,text,reply_to) VALUES(?,?,?,?)',
                                      (self.peer, self.sid, event['Text'], parent))
                self.remember(event['N'], cur.lastrowid)
            yield cur.lastrowid

    def outbound(self, command):
        # Present the very same immutable string that will be sent. Nothing in the queue is pre-authorized.
        verb, _, value = command.partition(' ')
        if verb == 'send':
            mail.check_text(value)
            return value, 0, None
        if verb == 'review':
            mid = mail.number(value)
            draft = self.db.execute('''SELECT m.text, w.n FROM mail m JOIN wave_events w ON w.mid=m.reply_to
                WHERE m.id=? AND m.sender=? AND m.recipient=? AND w.sid=? AND w.peer=?
                AND NOT EXISTS (SELECT 1 FROM wave_events WHERE mid=m.id)''',
                                    (mid, self.sid, self.peer, self.sid, self.peer)).fetchone()
            if draft:
                mail.check_text(draft['text'])
                return draft['text'], draft['n'], mid
        raise mail.MailError('Use send TEXT, review DRAFT_NUMBER, or quit. Only unsent replies here are eligible.')

    def send(self, command, confirm):
        self.live()
        if not self.remaining:
            raise Closed
        text, reply, mid = self.outbound(command)
        if not confirm(self.peer, text, reply):
            return None
        self.live()
        self.remaining -= 1
        key = 'draft-' + str(mid) if mid else uuid.uuid4().hex
        receipt = self.request(op='send', text=text, reply=reply, id=key)
        self.db.execute('BEGIN IMMEDIATE')
        with self.db:
            if mid is None:
                cur = self.db.execute('INSERT INTO mail(sender,recipient,text) VALUES(?,?,?)',
                                      (self.sid, self.peer, text))
                mid = cur.lastrowid
            self.remember(receipt['n'], mid)
        return mid


def confirm(peer, text, reply):
    print(f'External destination: {peer} · reply to event {reply or "(new)"}')
    print(json.dumps(text, ensure_ascii=True))
    return input('Type SEND to send exactly this text: ') == 'SEND'


def command(argv):
    parser = argparse.ArgumentParser(prog='firmhand wave')
    parser.add_argument('session')
    parser.add_argument('--loopback', action='store_true', help='only a local development server')
    args = parser.parse_args(argv)
    if os.name != 'posix':
        parser.error('The interactive WWWave adapter needs a POSIX terminal.')
    if not sys.stdin.isatty() or not sys.stdout.isatty() or os.environ.get('FIRMHAND_SESSION'):
        parser.error('Open a separate interactive terminal outside the agent to manage a link.')
    try:
        sid = mail.address(args.session)
        binary = Path.home() / '.local/bin/wwwave-mail'
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error('Install the WWWave adapter at ~/.local/bin/wwwave-mail before connecting.')
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            link = getpass.getpass('Paste a WWWave source or agent link (hidden): ')
        with channel(binary, link, args.loopback) as (peer, request), mail.mailbox() as db:
            print(f'{peer} → {sid}. Unverified peer; role shown is yours. Use a new, dedicated link.')
            print('Import text including earlier peer messages; no files, model wake or automatic replies.')
            if input('Type CONNECT for up to 30 minutes and 10 manual sends: ') != 'CONNECT':
                return 0
            bridge = Bridge(db, sid, peer, request)
            print('send TEXT · review DRAFT_NUMBER · quit. Stopping does not revoke a link.')
            while True:
                for mid in bridge.receive():
                    print(f'Incoming #{mid} · see /inbox in Firmhand')
                if select.select([sys.stdin], [], [], 2)[0]:
                    line = input()
                    if line == 'quit':
                        return 0
                    try:
                        mid = bridge.send(line, confirm)
                        print(f'Submitted #{mid}' if mid else 'Not sent.')
                    except mail.MailError as exc:
                        print(exc)
    except (OSError, ValueError, sqlite3.Error, getpass.GetPassWarning, Closed, EOFError, KeyboardInterrupt):
        parser.exit(1, 'Wave stopped. If a send was interrupted, verify delivery before retrying.\n')
