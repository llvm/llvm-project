# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Plugin lifecycle, the type-ops and compiler roles and the decorator entry
protocol.

A DSL names its type ops, its compiler and the decorators it provides in a
PluginSet. The type-ops plugin answers the MLIR type of a DSL type and the op
behind each operator. The entry plugin creates a function op and its
terminator; BaseDSL traces the Python body inside that function. The compiler
plugin lowers and runs the traced module; without one a call only traces. This
layer has no dependency on a particular dialect.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from ... import ir
from .common import DSLRuntimeError, in_trace
from .mlir_op import OpEmitter

if TYPE_CHECKING:
    from .dsl import BaseDSL


# ===----------------------------------------------------------------------===
# Plugin Base Class
# ===----------------------------------------------------------------------===


class Plugin:
    """Base class of the plugins a DSL lists in its ``PluginSet``."""

    role: ClassVar[str] = ""

    def _unsupported(self, what: str) -> Any:
        raise DSLRuntimeError(
            f"`{type(self).__name__}` ({self.role or 'plugin'}) does not implement `{what}`"
        )


class TypeOpsPlugin(Plugin, OpEmitter):
    """The MLIR types of the DSL types and the ops behind their operators."""

    role: ClassVar[str] = "type_ops"


class CompilerPlugin(Plugin):
    """Lowering and invocation of a traced module."""

    role: ClassVar[str] = "compiler"

    def compile_and_jit(self, module: ir.Module, pipeline: str) -> Any:
        """Lower ``module`` in place and build its engine."""
        return self._unsupported("compile_and_jit")

    def load(
        self, engine: Any, function_name: str, *, result_ctype: type | None = None
    ) -> Any:
        """A callable over the compiled entry ``function_name``: it takes the
        arguments of the call and returns the ``result_ctype`` scalar."""
        return self._unsupported("load")


class DecoratorPlugin(Plugin):
    """A decorator and the function-entry operations its Python body uses."""

    role: ClassVar[str] = "decorators"
    decorator_name: ClassVar[str] = "jit"

    def decorators(self, dsl_cls: type) -> dict[str, Callable[..., Any]]:
        """Map the plugin's decorator name to a class-bound decorator."""
        return {self.decorator_name: dsl_cls.make_decorator(self.decorator_name)}

    def _dispatch(self, dsl: BaseDSL, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Dispatch to ``launch`` inside a trace, or ``call`` outside one."""
        if in_trace():
            return self.launch(dsl, func, *args, **kwargs)
        return self.call(dsl, func, *args, **kwargs)

    def call(self, dsl: BaseDSL, func: Any, *args: Any, **kwargs: Any) -> Any:
        return dsl.run(self, func, *args, **kwargs)

    def launch(self, dsl: BaseDSL, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Inline a decorated helper into the active trace."""
        return func(*args, **kwargs)

    def generate_func_op(
        self, name: str, arg_types: list[Any], arg_attrs: list[Any], loc: Any = None
    ) -> tuple[Any, ir.Block]:
        return self._unsupported("generate_func_op")

    def generate_return(self, op: Any, values: list[Any], loc: Any = None) -> None:
        self._unsupported("generate_return")


# ===----------------------------------------------------------------------===
# Plugin Configuration
# ===----------------------------------------------------------------------===


@dataclass(frozen=True)
class PluginSet:
    """The plugins of a DSL: its type ops, its compiler and its decorators."""

    type_ops: TypeOpsPlugin | None = None
    compiler: CompilerPlugin | None = None
    decorators: Sequence[DecoratorPlugin] = ()

    def __post_init__(self) -> None:
        if self.type_ops is not None and not isinstance(self.type_ops, TypeOpsPlugin):
            raise DSLRuntimeError("PluginSet.type_ops takes a TypeOpsPlugin instance")
        if self.compiler is not None and not isinstance(self.compiler, CompilerPlugin):
            raise DSLRuntimeError("PluginSet.compiler takes a CompilerPlugin instance")
        if isinstance(self.decorators, (str, bytes)) or not isinstance(
            self.decorators, Sequence
        ):
            raise DSLRuntimeError("PluginSet.decorators takes a sequence of plugins")
        plugins = tuple(self.decorators)
        seen_decorator_names: set[str] = set()
        for plugin in plugins:
            if not isinstance(plugin, DecoratorPlugin):
                raise DSLRuntimeError(
                    "PluginSet.decorators takes DecoratorPlugin instances"
                )
            kind = plugin.decorator_name
            if not kind:
                raise DSLRuntimeError("a decorator plugin needs a decorator_name")
            if kind in seen_decorator_names:
                raise DSLRuntimeError(f"a record has more than one @{kind} decorator")
            seen_decorator_names.add(kind)
        object.__setattr__(self, "decorators", plugins)

    def decorator(self, decorator_name: str) -> DecoratorPlugin | None:
        return next(
            (p for p in self.decorators if p.decorator_name == decorator_name), None
        )
