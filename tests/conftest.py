import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
import warnings

import pytest


def shard(value):
    try:
        index, count = (int(part) for part in value.split("/"))
        if 1 <= index <= count:
            return index, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("shard must be INDEX/COUNT with 1 <= INDEX <= COUNT")


def pytest_addoption(parser):
    parser.addoption("--suite", choices=("all", "core", "browser"), default="all",
                     help="Run all tests, non-browser tests, or real-browser tests")
    parser.addoption("--shard", type=shard, help="Run one deterministic shard, e.g. 1/3")
    parser.addoption("--real-mlld", action="store_true", help="Run the tool fixtures with the installed mlld")
    parser.addoption("--require-browser", action="store_true", help="Fail instead of skipping missing browser tests")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    suite, partition = config.getoption("--suite"), config.getoption("--shard")
    selected, deselected = [], []
    for item in items:
        if "chrome_binary" in item.fixturenames:
            item.add_marker(pytest.mark.browser)
        browser = item.get_closest_marker("browser") is not None
        keep = suite == "all" or browser == (suite == "browser")
        if keep and partition:
            index, count = partition
            bucket = int.from_bytes(hashlib.sha256(item.nodeid.encode()).digest()[:8], "big") % count
            keep = bucket == index - 1
        (selected if keep else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


@pytest.fixture
def chrome_binary():
    # The dependency follows a page fixture when another module imports or renames it.
    from test_web_e2e import _find_chrome
    chrome = _find_chrome()
    if not chrome:
        pytest.skip("Chrome/Chromium not installed")
    return chrome


def pytest_sessionstart(session):
    # A shell without job control starts a background job (`pytest &`) with SIGINT ignored, and every process the
    # tests start would inherit that: the tests that interrupt one would then wait for an exit that never comes.
    import signal
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if session.config.getoption("--require-browser"):
        from test_web_e2e import _find_chrome
        if not _find_chrome():
            raise pytest.UsageError("UI tests require Chrome/Chromium. Install it or set FIRMHAND_CHROME.")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    directory = os.environ.get("FIRMHAND_UI_ARTIFACTS")
    if report.failed and directory:
        from test_web_e2e import CDPPage
        for index, page in enumerate(CDPPage.live):
            try:
                page.capture_failure(directory, f"{item.nodeid}-{index}")
            except Exception as error:
                warnings.warn(f"Could not capture UI failure artifacts: {type(error).__name__}")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never read or write the real ~/.firmhand (a real sign-in must not reach the fake servers)."""
    home = tmp_path / "firmhand-home"
    monkeypatch.setenv("FIRMHAND_HOME", str(home))
    monkeypatch.delenv("FIRMHAND_AUTH_BASE", raising=False)
    for key in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "FIRMHAND_COPILOT_PYTHON"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)      # tests talk to fake servers only
    # naming a session takes a model call of its own, which scripted fake servers do not expect; tests of it turn it on
    monkeypatch.setattr("firmhand.session.auto_titles", lambda: False)
    # nor a model list fetched ahead of a picker (the tests of it turn it on); each test starts with none kept
    monkeypatch.setattr("firmhand.ui.WARM", False)
    monkeypatch.setattr("firmhand.ui._models_seen", {})
    return home


@pytest.fixture(scope="session")
def installed_mlld():
    return shutil.which("mlld")


@pytest.fixture(scope="session")
def mlld_bin_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("live-server")
    server = folder / "mlld"
    server.write_text(f"#!{sys.executable}\n" + Path(__file__).with_name("fake_mlld.py").read_text())
    server.chmod(0o755)
    return folder


@pytest.fixture(autouse=True)
def offline_mlld(request, monkeypatch, mlld_bin_dir, installed_mlld):
    # Subprocess tests (e.g. the container runner and ACP) need the same executable as in-process agents.
    # The workspace fake does not implement the agent language. Only scripts run on it.
    if installed_mlld:
        monkeypatch.setenv("FIRMHAND_MLLD_BIN", installed_mlld)
    if request.config.getoption("--real-mlld"):
        if not installed_mlld:
            pytest.fail("--real-mlld requires mlld on PATH")
    else:
        monkeypatch.setenv("PATH", str(mlld_bin_dir) + os.pathsep + os.environ["PATH"])
