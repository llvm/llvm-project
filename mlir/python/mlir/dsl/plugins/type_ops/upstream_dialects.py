# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The ``type_ops`` plugin over MLIR's upstream dialects.

``UpstreamDialectTypeOps(scalars=arith)`` has no dialect of its own: it routes
each hook to a module that emits the ops of one dialect (``arith.py`` beside
this file). Any module with the same functions can take that module's place.
"""

from collections.abc import Callable
from types import ModuleType
from typing import Any

from ...core.common import DSLUserCodeError
from ...core.diagnostics import DiagId
from ...core.plugin import TypeOpsPlugin


def _forward(group: str, hook: str) -> Callable[..., Any]:
    """The method that calls the function ``hook`` of the module of ``group``."""

    def method(self: "UpstreamDialectTypeOps", *args: Any, **kwargs: Any) -> Any:
        return getattr(self._part(group, hook), hook)(*args, **kwargs)

    return method


class UpstreamDialectTypeOps(TypeOpsPlugin):
    """Scalar operators over one dialect module (``scalars``)."""

    def __init__(self, *, scalars: ModuleType | None = None) -> None:
        self._scalars = scalars

    def _part(self, group: str, what: str) -> ModuleType:
        """The module of ``group``; an error when the DSL names none."""
        module = getattr(self, f"_{group}")
        if module is None:
            raise DSLUserCodeError(
                DiagId.CALL_PLUGIN_REQUIRED,
                name=f"`{what}`",
                plugin=f"a `{group}` module in the type ops",
                fix=f"UpstreamDialectTypeOps({group}=...)",
            )
        return module

    const = _forward("scalars", "const")
    binary = _forward("scalars", "binary")
    cmp = _forward("scalars", "cmp")
    cvtf = _forward("scalars", "cvtf")
    fptoi = _forward("scalars", "fptoi")
    itofp = _forward("scalars", "itofp")
    int_to_int = _forward("scalars", "int_to_int")
