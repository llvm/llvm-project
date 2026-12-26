# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Trace Python functions into verified modules and hand them to a compiler.

A parameter annotated with a DSL type, or given a DSL value, is a function
argument: the body receives a DSL value over the block argument. Any other
argument is a Python value that specializes IR construction. The body returns
None or one DSL scalar. A decorator plugin supplies the function op and
terminator; builders in the body use the normal MLIR bindings and active
insertion point. A compiler plugin lowers the module through the passes of
``BaseDSL.pipeline`` and runs it; without one a call only traces.
"""

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, ClassVar

from ... import ir
from ..types import typing as t
from .common import (
    DSLRuntimeError,
    DSLUserCodeError,
    activate_dsl,
    get_bool_env_var,
    in_trace,
)
from .diagnostics import DiagId
from .plugin import DecoratorPlugin, PluginSet

# ===----------------------------------------------------------------------===
# DSL Class Construction
# ===----------------------------------------------------------------------===


@dataclass(frozen=True)
class DSLLocation:
    """Python source location of DSL code, used to annotate the generated IR."""

    filename: str
    lineno: int
    col_offset: int
    function_name: str


# ===----------------------------------------------------------------------===
# DSL Implementation
# ===----------------------------------------------------------------------===


class BaseDSL:
    """A DSL's decorator lifecycle and dialect-independent tracing services."""

    plugins: ClassVar[PluginSet] = PluginSet()
    _name_mangling_prefix: ClassVar[str] = ""
    # Mangled symbols are cut to this length.
    _max_symbol_length: ClassVar[int] = 180

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Install the decorators of the ``PluginSet`` of this class.

        A subclass without its own ``PluginSet`` inherits its parent's. A
        ``PluginSet`` on a subclass lists every decorator of its parents; to
        add one: ``PluginSet(decorators=(*Parent.plugins.decorators, Foo()))``.
        A plugin of the same ``decorator_name`` overrides the parent's.
        A ``PluginSet`` on a subclass replaces the parent's whole set, so it
        has to repeat ``type_ops`` and ``compiler`` too.
        """
        super().__init_subclass__(**kwargs)
        plugins = cls.plugins
        if not isinstance(plugins, PluginSet):
            raise DSLRuntimeError(
                f"`{cls.__name__}.plugins` must be a `PluginSet`, not a "
                f"`{type(plugins).__name__}`: write "
                "`plugins = PluginSet(decorators=(Foo(),))`"
            )
        cls._check_inherited_decorators()
        for plugin in plugins.decorators:
            name = plugin.decorator_name
            if hasattr(BaseDSL, name) or name == "_dsl":
                raise DSLRuntimeError(
                    f"`{type(plugin).__name__}` adds a decorator `@{name}`, but "
                    f"`{name}` is already a `BaseDSL` attribute; pick another "
                    "`decorator_name`"
                )
            if not hasattr(cls, name):  # an existing decorator is kept
                setattr(cls, name, cls._decorator_classmethod(name))

    @classmethod
    def _check_inherited_decorators(cls) -> None:
        """Reject a ``PluginSet`` that drops a decorator of a base class; a
        base holds the decorators of its own bases."""
        for parent in cls.__bases__:
            inherited = getattr(parent, "plugins", None)
            if not isinstance(inherited, PluginSet):
                continue
            for plugin in inherited.decorators:
                name = plugin.decorator_name
                if cls.plugins.decorator(name) is None:
                    raise DSLRuntimeError(
                        f"`{cls.__name__}.plugins` does not list `@{name}` of "
                        f"`{parent.__name__}`: write `plugins = PluginSet("
                        f"decorators=(*{parent.__name__}.plugins.decorators, ...))`"
                    )

    def __init__(self, *, name: str | None = None) -> None:
        """``name`` prefixes the environment switches (``<NAME>_PRINT_IR``); by
        default it is the class name in UPPER_SNAKE (``PrintDSL``: ``PRINT_DSL``).
        """
        if name is None:
            name = re.sub(
                r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])",
                "_",
                type(self).__name__,
            ).upper()
        if not name:
            raise DSLRuntimeError("a DSL needs a name: its environment prefix")
        self.name = name

    @classmethod
    def _get_dsl(cls) -> "BaseDSL":
        """The instance behind the decorators of ``cls``, created on first use."""
        if "_dsl" not in cls.__dict__:
            cls._dsl = cls()
        return cls._dsl

    def pipeline(self) -> list[str]:
        """The passes that lower what the plugins of this DSL emit, in order."""
        return []

    # ===------------------------------------------------------------------===
    # Decorator Lifecycle
    # ===------------------------------------------------------------------===

    @classmethod
    def _make_decorator(
        cls,
        kind: str,
        location: DSLLocation,
        *decorator_args: Any,
        **decorator_kwargs: Any,
    ) -> Any:
        """Validate and wrap a function. A call resolves the DSL instance and
        dispatches to its decorator plugin.

        Capture the decorator's source location, not its frame: the wrapper
        outlives the decorating call.
        """
        if decorator_kwargs:
            unknown = sorted(decorator_kwargs)
            raise DSLUserCodeError(
                DiagId.CALL_ARGUMENTS,
                function_name=f"@{kind}",
                detail=f"no option is named `{unknown[0]}`",
            )

        def decorate(func: Any) -> Any:
            if not inspect.isfunction(func):
                raise DSLUserCodeError(
                    DiagId.CALL_NOT_CALLABLE,
                    decorator=f"@{kind}",
                    got=f"a `{type(func).__name__}`",
                )
            func._decorator_kind = kind
            func._decorator_location = location

            @wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return cls._dispatch_decorated(func, *args, **kwargs)

            return wrapper

        if len(decorator_args) == 1 and callable(decorator_args[0]):
            return decorate(decorator_args[0])  # bare `@jit`
        if decorator_args:
            # Decorator options must be keyword arguments.
            raise DSLUserCodeError(
                DiagId.CALL_ARGUMENTS,
                function_name=f"@{kind}",
                detail=f"it takes no option, but {len(decorator_args)} positional "
                "value(s) were given",
            )
        return decorate  # `@jit()`

    @classmethod
    def _decorator_classmethod(cls, kind: str) -> Any:
        """The ``@kind`` decorator of a decorator plugin: a classmethod, so it
        binds the class it is accessed through, a subclass included."""

        def decorator(dsl_cls: type["BaseDSL"], *args: Any, **kwargs: Any) -> Any:
            location = dsl_cls.get_location_from_frame(inspect.currentframe().f_back)
            return dsl_cls._make_decorator(kind, location, *args, **kwargs)

        decorator.__name__ = kind
        return classmethod(decorator)

    @classmethod
    def _dispatch_decorated(cls, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Dispatch to the decorator plugin: ``call_in_trace`` inside a trace,
        ``call`` outside one. A missing plugin is diagnosed."""
        dsl = cls._get_dsl()
        kind = func._decorator_kind
        plugin = dsl.plugins.decorator(kind)
        if plugin is None:
            raise DSLUserCodeError(
                DiagId.CALL_PLUGIN_REQUIRED,
                name=f"@{kind}",
                plugin=f"a decorator plugin named `{kind}`",
                fix=f"List it in `{cls.__name__}.plugins`.",
            )
        if in_trace():
            return plugin.call_in_trace(dsl, func, *args, **kwargs)
        return plugin.call(dsl, func, *args, **kwargs)

    # ===------------------------------------------------------------------===
    # Source Locations
    # ===------------------------------------------------------------------===

    @staticmethod
    def get_location_from_frame(frame: Any) -> DSLLocation:
        """The :class:`DSLLocation` of the Python ``frame`` (a decorator's call site)."""
        return DSLLocation(
            filename=inspect.getsourcefile(frame) or "<unknown>",
            lineno=frame.f_lineno,
            col_offset=0,
            function_name=frame.f_code.co_name,
        )

    def get_ir_location(self, location: DSLLocation | None = None) -> Any:
        """Convert a Python source location to a named MLIR location."""
        if location is None:
            return ir.Location.unknown()

        file_loc = ir.Location.file(
            location.filename, location.lineno, location.col_offset
        )
        return ir.Location.name(location.function_name, childLoc=file_loc)

    # ===------------------------------------------------------------------===
    # Argument Binding
    # ===------------------------------------------------------------------===

    def _get_function_bound_args(
        self, sig: inspect.Signature, function_name: str, *args: Any, **kwargs: Any
    ) -> inspect.BoundArguments:
        """Bind the call's arguments to the signature and apply defaults."""
        try:
            bound_args = sig.bind(*args, **kwargs)
        except TypeError as e:
            raise DSLUserCodeError(
                DiagId.CALL_ARGUMENTS,
                function_name=function_name,
                detail=str(e),
            ) from e
        bound_args.apply_defaults()
        return bound_args

    def _convert_annotated_args(
        self, sig: inspect.Signature, bound_args: inspect.BoundArguments
    ) -> None:
        """Convert the value of each parameter annotated with a DSL type to
        that type, so that every function argument is a DSL value. The
        annotation of ``*args`` or ``**kwargs`` applies to each value."""
        for name, arg in bound_args.arguments.items():
            param = sig.parameters[name]
            dtype = param.annotation
            if not isinstance(dtype, t.NumericMeta):
                # TODO: support containers that hold runtime values.
                continue
            if param.kind is param.VAR_POSITIONAL:
                arg = tuple(self.convert_annotated_arg(name, dtype, a) for a in arg)
            elif param.kind is param.VAR_KEYWORD:
                arg = {
                    key: self.convert_annotated_arg(key, dtype, a)
                    for key, a in arg.items()
                }
            else:
                arg = self.convert_annotated_arg(name, dtype, arg)
            bound_args.arguments[name] = arg

    def convert_annotated_arg(self, name: str, dtype: Any, arg: Any) -> Any:
        """Convert ``arg`` to the DSL type ``dtype`` of its annotation. A DSL
        overrides this to change the rule, such as to truncate a float."""
        if isinstance(arg, dtype):
            return arg  # the caller passed a DSL value
        cause = None
        # A family (`Integer`) names no dtype to convert a number to, and a
        # Python float is not an integer: only an explicit `Int32(2.5)`
        # truncates. A Boolean truncates nothing (a number is true when not zero).
        truncates = (
            isinstance(arg, float) and issubclass(dtype, t.Integer) and dtype.width > 1
        )
        if not dtype.is_abstract and not truncates:
            try:
                value = dtype(arg)
            except (DSLUserCodeError, ValueError, OverflowError) as e:
                cause = e
            else:
                # A Python int must fit an integer dtype other than Boolean;
                # only an explicit `Int32(2**40)` wraps.
                changed = isinstance(arg, int) and value.value != arg
                if changed and issubclass(dtype, t.Integer) and dtype.width > 1:
                    raise DSLUserCodeError(
                        DiagId.TYPE_INT_LITERAL_OUT_OF_RANGE,
                        value=arg,
                        type=dtype.__name__,
                    )
                return value
        raise DSLUserCodeError(
            DiagId.ARG_ANNOTATION_MISMATCH,
            arg_name=name,
            expected=f"a `{dtype.__name__}`",
            got=f"a `{type(arg).__name__}`",
        ) from cause

    def _canonicalize_args(
        self, bound_args: inspect.BoundArguments
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Separate bound arguments into positional and keyword arguments."""
        return bound_args.args, bound_args.kwargs

    def _get_signature(self, func: Callable[..., Any]) -> inspect.Signature:
        """Read the function signature and resolve string annotations."""
        try:
            return inspect.signature(func, eval_str=True)
        except NameError as e:
            raise DSLUserCodeError(
                DiagId.SCOPE_UNBOUND_NAME_IN_TRACE,
                var=getattr(e, "name", None) or "<annotation>",
                function_name=getattr(func, "__name__", "<function>"),
            ) from e

    def mangle_name(self, function_name: str, bound: inspect.BoundArguments) -> str:
        """Append each Python argument to the function symbol, in signature
        order: every ``*args`` value, then each ``**kwargs`` key and value in
        call order, the order the body reads them in."""
        values: list[Any] = []
        for name, arg in bound.arguments.items():
            kind = bound.signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_POSITIONAL:
                values.extend(arg)
            elif kind is inspect.Parameter.VAR_KEYWORD:
                for key, value in arg.items():
                    if not isinstance(value, t.Numeric):
                        values.extend((key, value))
            else:
                values.append(arg)
        for arg in values:
            if isinstance(arg, t.Numeric):
                continue  # a function argument, not a specialization
            if isinstance(arg, type):
                function_name = f"{function_name}_{arg.__name__}"
            elif isinstance(arg, (list, tuple)):
                function_name = f"{function_name}_{'_'.join(map(str, arg))}"
            else:
                function_name = f"{function_name}_{arg}"
        function_name = re.sub(r"0x[a-fA-F0-9]{8,16}", "", function_name)
        function_name = re.sub(r"[^a-zA-Z0-9_$.-]", "_", function_name)
        return self._name_mangling_prefix + function_name[: self._max_symbol_length]

    # ===------------------------------------------------------------------===
    # Function Arguments and Results
    # ===------------------------------------------------------------------===

    def generate_mlir_function_types(
        self, args: tuple[Any, ...], kwonlyargs: dict[str, Any]
    ) -> list[ir.Type]:
        """The MLIR type of each function argument: one per DSL value."""
        return [
            type(arg).plugin_mlir_type
            for arg in (*args, *kwonlyargs.values())
            if isinstance(arg, t.Numeric)
        ]

    def generate_execution_arguments(
        self, args: tuple[Any, ...], kwonlyargs: dict[str, Any], block: ir.Block
    ) -> tuple[list[Any], dict[str, Any]]:
        """The arguments of the traced body: each DSL value is rebuilt over
        its block argument, each Python value is passed as is."""
        block_args = iter(block.arguments)

        def exec_arg(arg: Any) -> Any:
            if not isinstance(arg, t.Numeric):
                return arg
            # `Int32(5)` at the call is `Int32(%arg0)` in the body.
            dtype = type(arg)
            return dtype(next(block_args))

        return (
            [exec_arg(arg) for arg in args],
            {name: exec_arg(arg) for name, arg in kwonlyargs.items()},
        )

    def _return_values(self, result: Any, sig: inspect.Signature) -> list[ir.Value]:
        """The values the function returns for the body's result: None or one
        DSL scalar, of the DSL type the function declares if it declares one."""
        declared = sig.return_annotation
        if result is None:
            if declared not in (inspect.Signature.empty, None, type(None)):
                raise DSLUserCodeError(
                    DiagId.TYPE_RETURN_MISMATCH,
                    got="`None` while it declares the return type "
                    f"`{inspect.formatannotation(declared)}`",
                )
            return []
        if not isinstance(result, t.Numeric):
            raise DSLUserCodeError(
                DiagId.TYPE_RETURN_MISMATCH,
                got=f"a `{type(result).__name__}` from the body",
            )
        if isinstance(declared, t.NumericMeta) and not isinstance(result, declared):
            raise DSLUserCodeError(
                DiagId.TYPE_RETURN_MISMATCH,
                got=f"a `{type(result).__name__}` while it declares the return "
                f"type `{declared.__name__}`",
            )
        return [result.ir_value()]

    # ===------------------------------------------------------------------===
    # IR Tracing
    # ===------------------------------------------------------------------===

    def trace_body(
        self,
        entry: DecoratorPlugin,
        name: str,
        func: Callable[..., Any],
        args: tuple[Any, ...],
        kwonlyargs: dict[str, Any],
        arg_types: list[ir.Type],
        *,
        loc: Any = None,
    ) -> tuple[Any, ir.Block, Any]:
        """Build the entry op and run the Python body at its insertion point."""
        func_op, entry_block = entry.generate_func_op(name, arg_types, loc=loc)
        with ir.InsertionPoint(entry_block):
            ir_args, ir_kwargs = self.generate_execution_arguments(
                args, kwonlyargs, entry_block
            )
            result = func(*ir_args, **ir_kwargs)
        return func_op, entry_block, result

    def generate_original_ir(
        self,
        entry: DecoratorPlugin,
        func: Callable[..., Any],
        function_name: str,
        args: tuple[Any, ...],
        kwonlyargs: dict[str, Any],
        sig: inspect.Signature,
        loc: ir.Location | None = None,
    ) -> tuple[ir.Module, Any]:
        """Trace one function into a fresh verified module; return it and the
        trace's Python result."""
        module = ir.Module.create(loc=loc)
        with ir.InsertionPoint(module.body):
            types = self.generate_mlir_function_types(args, kwonlyargs)
            func_op, entry_block, result = self.trace_body(
                entry, function_name, func, args, kwonlyargs, types, loc=loc
            )
            with ir.InsertionPoint(entry_block):
                ret_values = self._return_values(result, sig)
                entry.generate_return(func_op, ret_values, loc=loc)
        module.operation.verify()
        return module, result

    def run(
        self,
        entry: DecoratorPlugin,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Bind the arguments, trace the function, optionally print its IR,
        then compile and run it through the compiler plugin. The result is a
        DSL value holding a Python scalar; None without a compiler plugin."""
        sig = self._get_signature(func)
        bound = self._get_function_bound_args(sig, func.__name__, *args, **kwargs)
        self._convert_annotated_args(sig, bound)
        args, kwargs = self._canonicalize_args(bound)
        # An SSA value from another context is not a Python specialization.
        # SSA operands passed between helpers inside a trace bypass this entry.
        if any(isinstance(arg, ir.Value) for arg in (*args, *kwargs.values())):
            raise DSLUserCodeError(
                DiagId.CALL_ARGUMENTS,
                function_name=func.__name__,
                detail="an SSA value of another trace cannot be an argument",
            )
        function_name = self.mangle_name(func.__name__, bound)
        with activate_dsl(self), ir.Context() as ctx:
            ctx.enable_multithreading(False)
            with self.get_ir_location(func._decorator_location) as loc:
                module, result = self.generate_original_ir(
                    entry,
                    func,
                    function_name,
                    args,
                    kwargs,
                    sig,
                    loc=loc,
                )
                if get_bool_env_var(f"{self.name}_PRINT_IR"):
                    print(module)
                compiler = self.plugins.compiler
                if compiler is None:
                    return None  # the call only traces
                result_type = None if result is None else type(result)
                pipeline = "builtin.module(" + ",".join(self.pipeline()) + ")"
                engine = compiler.compile_and_jit(module, pipeline)
                jit_function = compiler.load(
                    engine=engine,
                    function_name=function_name,
                    result_ctype=None if result_type is None else result_type.ctype,
                )
                raw = jit_function(*args, **kwargs)
                return None if result_type is None else result_type(raw)
