"""Self-enforced limits for explicitly isolated mesh worker entry points.

This module uses only the standard library. Importing it does not change the
host process. Each worker arms its own deadline before loading a native SDK;
children receive the same absolute monotonic deadline, never a fresh budget.
"""
from __future__ import annotations

import math
import os
import signal
import time


DEADLINE_ENV = "CAELAB_MESHER_DEADLINE_MONOTONIC"
MEMORY_ENV = "CAELAB_MESHER_MEMORY_LIMIT_MIB"


def environment_deadline(environment):
    value = environment.get(DEADLINE_ENV)
    if value is None:
        return None
    try:
        deadline = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("The mesh worker deadline must be finite and positive") from error
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("The mesh worker deadline must be finite and positive")
    return deadline


def with_worker_deadline(environment, timeout):
    """Return a private environment with the earlier inherited/new deadline."""
    result = dict(environment)
    inherited = environment_deadline(result)
    if timeout is None:
        return result
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The mesh worker time budget must be finite and positive")
    deadline = time.monotonic() + timeout
    if inherited is not None:
        deadline = min(deadline, inherited)
    result[DEADLINE_ENV] = repr(deadline)
    return result


def alarm_deadline_expired(returncode, environment):
    """Distinguish an owned POSIX deadline from another native failure."""
    if os.name == "nt" or returncode != -signal.SIGALRM:
        return False
    deadline = environment_deadline(environment)
    return deadline is not None and time.monotonic() >= deadline


def arm_worker_limits(environment=None):
    """Arm this disposable worker, preserving any stricter existing limits.

    POSIX timers survive exec but not fork, so every Python worker entry point
    calls this function itself. Windows ownership remains with the parent's
    existing job object; no POSIX memory/timer guarantee is claimed there.
    """
    environment = os.environ if environment is None else environment
    deadline = environment_deadline(environment)
    memory = environment.get(MEMORY_ENV)
    memory_bytes = None
    if memory is not None:
        try:
            memory_bytes = int(memory) * 1024**2
        except (TypeError, ValueError) as error:
            raise ValueError("The mesh worker memory limit must be a positive integer MiB") from error
        if memory_bytes <= 0:
            raise ValueError("The mesh worker memory limit must be a positive integer MiB")
    if os.name == "nt":
        return
    if memory_bytes is not None:
        import resource
        old = resource.getrlimit(resource.RLIMIT_AS)
        limit = min([memory_bytes] + [v for v in old if v != resource.RLIM_INFINITY])
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if deadline is not None:
        remaining = deadline - time.monotonic()
        previous, _ = signal.getitimer(signal.ITIMER_REAL)
        if previous > 0:
            remaining = min(remaining, previous)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        if remaining <= 0:
            os.kill(os.getpid(), signal.SIGALRM)
        signal.setitimer(signal.ITIMER_REAL, remaining)
