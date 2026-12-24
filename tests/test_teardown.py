"""No server we started outlives its run; a server we only attached to is left alone."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from experiments.common.llama_server import ServeSpec, free_port, llama_server
from experiments.translation.run import Endpoint, serving

from tests.test_pipeline import fake_bin  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]

# A run that starts a server and then hangs, either once it is healthy or while it "loads".
RUN = """
import sys, time
from experiments.common import llama_server as ls
if sys.argv[1] == "loading":
    def hang(proc, *a):
        print(proc.pid, flush=True)
        time.sleep(60)
    ls._wait_healthy = hang
with ls.llama_server(ls.ServeSpec(hf="x", startup_timeout=20)) as srv:
    print(srv.pid, flush=True)
    time.sleep(60)
"""


def _running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"  # a zombie holds no memory or port


def _gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while _running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.parametrize("phase", ["loading", "healthy"])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGKILL])
def test_killed_run_leaves_no_server(fake_bin: Path, sig: signal.Signals, phase: str) -> None:  # noqa: F811
    run = subprocess.Popen(
        [sys.executable, "-c", RUN, phase], cwd=ROOT, stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    assert run.stdout
    pid = int(run.stdout.readline())
    try:
        assert _running(pid)
        os.killpg(run.pid, sig)  # the whole group, as a terminal or `timeout` would
        run.wait(timeout=30)
        assert _gone(pid)
    finally:
        run.kill()
        if _running(pid):
            os.killpg(pid, signal.SIGKILL)


def test_children_are_stopped_after_the_leader_exits(fake_bin: Path, tmp_path: Path) -> None:  # noqa: F811
    wrapper, child_pid = tmp_path / "wrapper", tmp_path / "child.pid"
    wrapper.write_text(
        f'#!/bin/sh\n[ "$1" = --version ] && exit 0\n"{fake_bin}" "$@" &\necho $! > "{child_pid}"\nwait\n'
    )
    wrapper.chmod(0o755)
    with llama_server(ServeSpec(hf="x", bin=str(wrapper), startup_timeout=20)) as srv:
        child = int(child_pid.read_text())
        os.kill(srv.pid, signal.SIGKILL)
        assert _gone(srv.pid)
    try:
        assert _gone(child)
    finally:
        if _running(child):
            os.kill(child, signal.SIGKILL)


def test_attached_server_is_not_stopped(fake_bin: Path) -> None:  # noqa: F811
    port = free_port()
    other = subprocess.Popen([str(fake_bin), "-hf", "x", "--port", str(port)], stdout=subprocess.DEVNULL)
    try:
        with serving(Endpoint(name="a", base_url=f"http://127.0.0.1:{port}/v1"), None):
            pass
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
