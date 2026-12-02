# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The ``type_ops`` plugin over MLIR's upstream dialects.

``UpstreamDialectTypeOps(scalars=arith)`` has no dialect of its own: it routes
each hook to a module that emits the ops of one dialect (``arith.py`` beside
this file). Any module with the same functions can take that module's place.
"""

from types import ModuleType
from typing import Any

from ...core.common import DSLUserCodeError
from ...core.diagnostics import DiagId
from ...core.plugin import TypeOpsPlugin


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

    def const(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "const").const(*args, **kwargs)

    def add(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "add").add(*args, **kwargs)

    def sub(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "sub").sub(*args, **kwargs)

    def mul(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "mul").mul(*args, **kwargs)

    def cmp(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "cmp").cmp(*args, **kwargs)

    def cvtf(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "cvtf").cvtf(*args, **kwargs)

    def fptoi(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "fptoi").fptoi(*args, **kwargs)

    def itofp(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "itofp").itofp(*args, **kwargs)

    def int_to_int(self, *args: Any, **kwargs: Any) -> Any:
        return self._part("scalars", "int_to_int").int_to_int(*args, **kwargs)
