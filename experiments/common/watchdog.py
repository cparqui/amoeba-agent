"""Stop a server's process group if the process that started it dies.

A `finally` block does not run when Python is killed (SIGTERM, SIGHUP, SIGKILL,
crash), and servers run in their own session so no signal reaches them. This
script holds the read end of a pipe from its parent: it gets the process group
id, then either "done" (the parent stopped the server) or end-of-file (the
parent died), in which case it stops the group itself. Standard library only.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def stop_group(pgid: int, grace: float = 20.0, leader: subprocess.Popen | None = None) -> None:
    """SIGTERM the whole group, then SIGKILL whatever is left after `grace` seconds."""
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(pgid, sig)
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                if leader:
                    leader.poll()  # reap, or the zombie keeps the group alive
                os.killpg(pgid, 0)
                time.sleep(0.05)
        except (ProcessLookupError, PermissionError):
            return


def main() -> None:
    line = sys.stdin.readline()
    if line and sys.stdin.readline() != "done\n":
        stop_group(int(line))


if __name__ == "__main__":
    main()
