from types import SimpleNamespace
import threading

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
import pytest

from firmhand.host import driver
from firmhand.host.terminal import Terminal
from repl_driver import wait_until


@pytest.mark.parametrize('finish', ['answer', 'cancel', 'switch', 'failure'])
def test_side_question_uses_checkpoint_not_queue(launch, tmp_path, monkeypatch, finish):
    server, _ = launch
    ready, release = threading.Event(), threading.Event()
    captured = []

    def ask(cfg, prompt, text, cancelled, *, mail_target):
        captured.append((cfg, text, cancelled, mail_target))
        ready.set()
        release.wait(4)
        if finish == 'failure':
            raise RuntimeError('private detail')
        return 'independent response'

    monkeypatch.setattr(driver, 'auxiliary', ask)
    with (create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()),
          Terminal(list) as screen):
        def shown():
            return '\n'.join(screen.log.plain(i) for i in range(len(screen.log.lines)))

        def submit(text, expected):
            keys.send_text('/btw ' + text + '\r')
            wait_until(lambda: expected in shown(), timeout=3, what=expected)

        target = SimpleNamespace(cfg={'model': 'test'})
        screen.mail_target = lambda: target
        screen.directory = tmp_path
        submit('before', 'checkpoint')
        path = tmp_path / 'edit.json'
        path.write_text('[{"role":"user","content":"pending"}]')
        items = [{'role': 'user', 'content': 'first'}, {'role': 'assistant', 'content': 'a' * 33000},
                 {'role': 'user', 'content': [{'type': 'input_text', 'text': 'recent question'}]},
                 {'role': 'assistant', 'type': 'reasoning', 'content': 'hidden'},
                 {'type': 'function_call_output', 'output': 'tool detail'}]
        screen.event('working', dict(items=items, path=path, saved='', tail=0))
        screen.busy = finish != 'failure'
        try:
            submit('which one?', 'asking about recent')
            assert ready.wait(2)
            cfg, text, cancelled, original = captured[0]
            assert original is target and cfg == target.cfg
            assert 'recent question' in text and 'which one?' in text and len(text) < 32200
            assert all(word not in text for word in ('first', 'hidden', 'pending', 'tool detail'))
            submit('duplicate', 'question is running')
            if finish == 'cancel':
                submit('cancel', 'cancelled')
                assert cancelled.is_set()
            if finish == 'switch':
                target = SimpleNamespace(cfg={'model': 'other'})
        finally:
            release.set()
        wait_until(lambda: screen.aside is None, timeout=3, what='aside completion')
        assert ('independent response' in shown()) == (finish == 'answer')
        assert ('No answer' in shown()) == (finish == 'failure')
        assert 'private detail' not in shown() and len(captured) == 1
        assert not screen.queued and screen.messages.empty() and not screen.editor.buffer.history.get_strings()
        screen.busy = False
    assert not server.requests


def test_auxiliary_pins_account_and_sends_no_tools(launch, agent_mlld):
    import fakes

    server, store = launch
    server.script = [[fakes.say('Only an aside')]]
    target = driver.Connection.select(store, binary=agent_mlld)
    target.pin()
    assert driver.auxiliary(target.cfg, 'No tools', 'aside', mail_target=target) == 'Only an aside'
    assert len(server.requests) == 1
    assert not server.requests[0].get('tools') and not server.requests[0].get('previous_response_id')
    store.load.return_value['active'] = 'different'
    with pytest.raises(driver.Stop, match='Account changed'):
        driver.auxiliary(target.cfg, 'No tools', 'do not send', mail_target=target)
    assert len(server.requests) == 1
