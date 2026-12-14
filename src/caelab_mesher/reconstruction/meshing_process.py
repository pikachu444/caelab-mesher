"""Own an isolated meshing process until exit, cancellation or timeout.

Logs go to a file rather than pipes, so a verbose native kernel cannot block
waiting for its output to be consumed. Only a bounded tail is returned.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .worker_limits import alarm_deadline_expired


_OPERATION_CANCEL = ContextVar('owned_meshing_cancel', default=None)


@contextmanager
def meshing_cancellation_scope(cancel):
    """Carry the owner's cancellation into nested source/native inspections."""
    token = _OPERATION_CANCEL.set(cancel)
    try:
        yield
    finally:
        _OPERATION_CANCEL.reset(token)


def current_cancellation(explicit=None):
    return _OPERATION_CANCEL.get() if explicit is None else explicit


def check_cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("Meshing cancelled.")


def cancellable_iter(values, cancel=None):
    """Check an explicitly owned operation between bounded batches of rows.

    No implicit context is read here: low-level document restoration and undo
    must remain unaffected unless their caller explicitly passes a token.
    """
    if cancel is None:
        yield from values
        return
    for index, value in enumerate(values):
        if index % 4096 == 0:
            check_cancelled(cancel)
        yield value
    check_cancelled(cancel)


class OwnedMeshingProcess:
    """One subprocess and its descendants, with cooperative owner cancellation."""

    def __init__(self, command, *, env=None, cancel=None, timeout=None, cwd=None):
        self.command = list(map(str, command))
        self.env = env
        self.cancel = cancel
        self.timeout = timeout
        self.cwd = cwd
        self.elapsed_seconds = 0.0

    def run(self, *, log_path=None):
        check_cancelled(self.cancel)
        stream = (Path(log_path).open("w+b") if log_path is not None
                  else tempfile.TemporaryFile(mode="w+b"))
        started = time.monotonic()
        process = group = None
        try:
            with stream as log:
                process = subprocess.Popen(
                    self.command, env=self.env, cwd=self.cwd, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt",
                    creationflags=0x00000004 if os.name == "nt" else 0,
                )
                try:
                    if os.name == "nt":
                        from .runner._windows import _WindowsRunGroup, _resume_owned_windows_process
                        group = _WindowsRunGroup(process)
                        _resume_owned_windows_process(process)
                    while True:
                        check_cancelled(self.cancel)
                        if process.poll() is not None:
                            if alarm_deadline_expired(process.returncode, self.env if self.env is not None else os.environ):
                                raise subprocess.TimeoutExpired(self.command, self.timeout)
                            break
                        if self.timeout is not None and time.monotonic() - started >= self.timeout:
                            raise subprocess.TimeoutExpired(self.command, self.timeout)
                        if self.cancel is None:
                            time.sleep(.05)
                        else:
                            self.cancel.wait(.05)
                    check_cancelled(self.cancel)
                    log.flush()
                    log.seek(max(0, log.seek(0, 2) - 12000))
                    tail = log.read().decode("utf-8", "replace")
                    return subprocess.CompletedProcess(self.command, process.returncode, tail, "")
                finally:
                    self._reap(process, group)
        finally:
            self.elapsed_seconds = time.monotonic() - started

    @staticmethod
    def _reap(process, group):
        try:
            if group is not None:
                try:
                    group.finish(grace=.1, timeout=3)
                finally:
                    if group.handle:
                        group.terminate()
            elif os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                if process.poll() is None:
                    try:
                        process.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        pass
                # Also reap descendants that outlive the immediate worker.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                process.kill()
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
