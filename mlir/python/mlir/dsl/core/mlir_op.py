# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The hooks behind the DSL types, implemented by the ``type_ops`` plugin.

``a + b`` is the same program in every DSL. The ``type_ops`` plugin of the
tracing DSL decides the SSA type of a DSL type and the op behind an operator.
"""

from typing import Any

from ... import ir
from .common import DSLRuntimeError, DSLUserCodeError, get_current_dsl
from .diagnostics import DiagId


class OpEmitter:
    """The hooks a ``type_ops`` plugin implements for the scalar types.

    Operands and results are ``ir.Value``; ``plugins/type_ops/arith.py`` has
    the signatures. A mixin of ``TypeOpsPlugin``, whose ``_unsupported``
    reports a hook the plugin lacks.
    """

    def mlir_type(self, dtype: Any) -> ir.Type:
        """Runs when a trace asks the type of the scalar ``dtype``. Return its
        SSA type; the builtin MLIR type by default."""
        return dtype.scalar_mlir_type

    def const(self, *args: Any, **kwargs: Any) -> Any:
        """Runs when a trace needs the SSA value of a Python scalar ``value``.
        Return an ``ir.Value`` of the dtype ``ty``; pass an ``ir.Value`` through."""
        return self._unsupported("const")

    def add(self, *args: Any, **kwargs: Any) -> Any:
        """Runs for ``lhs + rhs`` when an operand is traced; both have one type.
        Return the ``ir.Value`` of the sum."""
        return self._unsupported("add")

    def sub(self, *args: Any, **kwargs: Any) -> Any:
        """Runs for ``lhs - rhs``, as ``add``. Return the difference."""
        return self._unsupported("sub")

    def mul(self, *args: Any, **kwargs: Any) -> Any:
        """Runs for ``lhs * rhs``, as ``add``. Return the product."""
        return self._unsupported("mul")

    def cmp(self, *args: Any, **kwargs: Any) -> Any:
        """Runs for a comparison, as ``add``; ``pred`` is ``lt``, ``le``, ``gt``,
        ``ge``, ``eq`` or ``ne``. Return the ``ir.Value`` of the truth value."""
        return self._unsupported("cmp")

    def cvtf(self, *args: Any, **kwargs: Any) -> Any:
        """Runs when a traced float converts to a float type of another width.
        Return ``src`` converted to ``res_elem_type``."""
        return self._unsupported("cvtf")

    def fptoi(self, *args: Any, **kwargs: Any) -> Any:
        """Runs when a traced float converts to an integer type. Return
        ``src`` converted to ``res_elem_type``."""
        return self._unsupported("fptoi")

    def itofp(self, *args: Any, **kwargs: Any) -> Any:
        """Runs when a traced integer converts to a float type. Return
        ``src`` converted to ``res_elem_type``."""
        return self._unsupported("itofp")

    def int_to_int(self, *args: Any, **kwargs: Any) -> Any:
        """Runs when a traced integer converts to an integer dtype of another
        width. Return ``a`` converted to the type of ``dst_elem_type``."""
        return self._unsupported("int_to_int")


def current_emitter() -> OpEmitter:
    """The ``type_ops`` plugin of the tracing DSL."""
    dsl = get_current_dsl()
    if dsl is None:
        raise DSLUserCodeError(
            DiagId.CALL_OUTSIDE_JIT,
            api="The MLIR type or op of a DSL type",
            decorator="@jit",
        )
    emitter = dsl.plugins.type_ops
    if emitter is None:
        raise DSLRuntimeError(
            f"`{type(dsl).__name__}` uses the DSL types but names no `type_ops` "
            "plugin: `plugins = PluginSet(type_ops=...)`"
        )
    return emitter
