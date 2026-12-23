from pathlib import Path

import fakes
from firmhand.host import driver


def test_nested_workdir_with_ancestor_policy(launch, monkeypatch):
    server, _ = launch
    root = Path.cwd()
    (root / 'mlld-config.json').write_text('{"policy":{"import":["./rules.mld"]}}')
    (root / 'rules.mld').write_text("""policy @rules = {
  * { llm: { influence_from: [.untrusted] } }
  .influenced { deny: [.op:tool:w] }
}
export { @rules }
""")
    (root / 'where.txt').write_text('project-copy')
    inner = root / 'inner'
    inner.mkdir()
    (inner / 'where.txt').write_text('nested-copy')
    monkeypatch.chdir(inner)
    monkeypatch.setenv('FIRMHAND_LAB_COMMAND_CWD', 'invocation')
    script = """show @root
show <where.txt>
run cmd { cat where.txt }
run cmd { touch marker }
const .untrusted @x = "untrusted"
show @x
"""
    server.script = [[fakes.call('mlld', 1, source=script), fakes.call('mlld', 2, source='run cmd { touch wrong }')],
                     [fakes.say('Done.')]]
    assert driver.main() == 0
    first, second = [i['output'] for i in server.requests[-1]['input'] if i.get('type') == 'function_call_output']
    assert str(root) in first and first.count('nested-copy') == 2 and 'project-copy' not in first, first
    assert (inner / 'marker').exists() and not (root / 'marker').exists()
    assert 'project policy denied' in second, second
    assert not (inner / 'wrong').exists() and not (root / 'wrong').exists()
    assert 'untrusted' in first
