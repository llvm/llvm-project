# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The active trace and errors reported by the DSL authoring layer."""

import contextlib
import contextvars
import os
from collections.abc import Generator
from typing import Any

from .diagnostics import DiagId


# ===----------------------------------------------------------------------===
# Active Trace
# ===----------------------------------------------------------------------===

# The DSL that is tracing now. A decorated function called inside a trace
# reads it to inline itself. A context variable keeps it per Python thread.
_active_dsl: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "active_dsl", default=None
)


def get_current_dsl() -> Any:
    """Return the DSL whose function is being traced, or None."""
    return _active_dsl.get()


def in_trace() -> bool:
    """Whether a decorated call should inline into an existing trace."""
    return get_current_dsl() is not None


@contextlib.contextmanager
def activate_dsl(dsl: Any) -> Generator[None, None, None]:
    token = _active_dsl.set(dsl)
    try:
        yield
    finally:
        _active_dsl.reset(token)


# ===----------------------------------------------------------------------===
# DSL Errors
# ===----------------------------------------------------------------------===


class DSLBaseError(Exception):
    """Base exception for DSL configuration and user program errors."""


class DSLRuntimeError(DSLBaseError):
    """A malformed DSL configuration or unsupported authoring request."""


class _Fields(dict):
    """Template fields; a missing one renders as ``{name}``."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class DSLUserCodeError(DSLBaseError):
    """An invalid decorated function or call, with a stable diagnostic ID."""

    def __init__(self, diag_id: DiagId, **fields: Any) -> None:
        super().__init__(diag_id)
        self.diag_id = diag_id
        self.fields = fields

    def __str__(self) -> str:
        return self.diag_id.value.format_map(_Fields(self.fields))


# ===----------------------------------------------------------------------===
# Environment Switches
# ===----------------------------------------------------------------------===

_TRUE_VALUES = ("1", "true", "yes", "on")
_FALSE_VALUES = ("0", "false", "no", "off")


def get_bool_env_var(name: str, default: bool = False) -> bool:
    """Read a boolean environment switch, case-insensitive; unset or empty
    is ``default``."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise DSLRuntimeError(
        f"{name}={os.environ[name]!r} is not a boolean: use one of "
        f"{', '.join(_TRUE_VALUES + _FALSE_VALUES)}"
    )
