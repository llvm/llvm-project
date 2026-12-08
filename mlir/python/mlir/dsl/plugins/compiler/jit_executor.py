# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Call a compiled function through its packed entry.

The ``ExecutionEngine`` defines a packed ``_mlir_<name>(void**)`` wrapper for
every public function: slot ``i`` points at argument ``i`` and, when the
function returns a value, the last slot points at the result storage.
"""

import ctypes
from collections.abc import Sequence
from typing import Any

from ...core.common import DSLRuntimeError
from ...types import typing as t


def lookup_packed_function(engine: Any, function_name: str) -> Any:
    """The packed wrapper of ``function_name`` as a ``ctypes`` callable;
    ``raw_lookup`` prepends the ``_mlir_`` prefix itself."""
    address = engine.raw_lookup(function_name)
    if not address:
        raise DSLRuntimeError(
            f"function `{function_name}` was not found in the JIT engine"
        )
    return ctypes.CFUNCTYPE(None, ctypes.c_void_p)(address)


class JitCompiledFunction:
    """A compiled function: the packed entry and the engine that owns its code."""

    def __init__(
        self, engine: Any, capi_func: Any, *, result_ctype: type | None = None
    ) -> None:
        self.engine = engine
        self.capi_func = capi_func
        self.result_ctype = result_ctype

    def generate_execution_args(self, *args: Any, **kwargs: Any) -> list[Any]:
        """One ``ctypes`` value per DSL scalar, in the order of the function
        arguments; a Python value has none (the trace specialized on it)."""
        return [
            type(arg).ctype(arg.value)
            for arg in (*args, *kwargs.values())
            if isinstance(arg, t.Numeric)
        ]

    def run_compiled_program(self, exe_args: Sequence[Any]) -> Any:
        """Call the packed entry; return the stored result or None."""
        result = self.result_ctype() if self.result_ctype is not None else None
        slots = [*exe_args] if result is None else [*exe_args, result]
        packed_args = (ctypes.c_void_p * len(slots))(*map(ctypes.addressof, slots))
        self.capi_func(packed_args)
        return None if result is None else result.value

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Marshal the arguments and call the compiled function."""
        return self.run_compiled_program(self.generate_execution_args(*args, **kwargs))
