# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Trace Python functions containing MLIR builders into verified modules.

Python arguments specialize IR construction: the body receives them unchanged
and returns None. A decorator plugin supplies the function op and terminator;
builders in the body use the normal MLIR bindings and active insertion point.
"""

import inspect
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, ClassVar

from ... import ir
from .common import DSLRuntimeError, DSLUserCodeError, active_dsl, in_trace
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


def _is_plugin_decorator(attr: Any) -> bool:
    """Whether a class attribute was installed for a decorator plugin."""
    return getattr(getattr(attr, "__func__", attr), "_plugin_decorator", False)


class _RemovedDecorator:
    """Hides a parent's decorator that the record of a subclass does not list."""

    _plugin_decorator = True

    def __init__(self, owner: str, name: str) -> None:
        self.owner = owner
        self.name = name

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        raise AttributeError(
            f"`{self.owner}` has no `@{self.name}` decorator: its `plugins` record "
            "replaces the parent's and does not list one"
        )


class BaseDSL:
    """A DSL's decorator lifecycle and dialect-independent tracing services."""

    plugins: ClassVar[PluginSet] = PluginSet()
    _name_mangling_prefix: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Install the decorators of a record defined on this class.

        A subclass without its own record inherits the parent's record and
        decorators. A record defined on a subclass replaces the parent's: a
        parent's decorator it does not list is removed from the subclass. To
        add to the parent's set, list it:
        ``PluginSet(decorators=[*Parent.plugins.decorators, Foo()])``.
        """
        super().__init_subclass__(**kwargs)
        record = cls.__dict__.get("plugins")
        if record is None:
            return
        if not isinstance(record, PluginSet):
            raise DSLRuntimeError(
                f"`{cls.__name__}.plugins` must be a `PluginSet`, not a "
                f"`{type(record).__name__}`: write "
                "`plugins = PluginSet(decorators=[func.Jit()])`"
            )
        parents = cls.__mro__[1:]

        def inherited(name: str) -> Any:
            return next((k.__dict__[name] for k in parents if name in k.__dict__), None)

        listed = {plugin.decorator_name: plugin for plugin in record.decorators}
        for name, plugin in listed.items():
            if name in cls.__dict__:
                continue  # the class defines its own on purpose
            attr = inherited(name)
            if attr is not None and not _is_plugin_decorator(attr):
                raise DSLRuntimeError(
                    f"`{type(plugin).__name__}` adds a decorator `@{name}`, but "
                    f"`{name}` is already a `BaseDSL` attribute; pick another "
                    "`decorator_name`"
                )
            setattr(cls, name, cls.make_decorator(name))
        for parent in parents:
            replaced = parent.__dict__.get("plugins")
            for plugin in replaced.decorators if replaced else ():
                name = plugin.decorator_name
                if (
                    name not in listed
                    and name not in cls.__dict__
                    and _is_plugin_decorator(inherited(name))
                ):
                    setattr(cls, name, _RemovedDecorator(cls.__name__, name))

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

    # ===------------------------------------------------------------------===
    # Decorator Lifecycle
    # ===------------------------------------------------------------------===

    @staticmethod
    def jit_runner(
        cls: type["BaseDSL"],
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

        def jit_runner_decorator(func: Any) -> Any:
            if not inspect.isfunction(func):
                raise DSLUserCodeError(
                    DiagId.CALL_NOT_CALLABLE,
                    decorator=f"@{kind}",
                    got=f"a `{type(func).__name__}`",
                )
            func._decorator_kind = kind
            func._decorator_location = location

            @wraps(func)
            def jit_wrapper(*args: Any, **kwargs: Any) -> Any:
                return cls._dispatch_decorated(func, *args, **kwargs)

            return jit_wrapper

        if len(decorator_args) == 1 and callable(decorator_args[0]):
            return jit_runner_decorator(decorator_args[0])  # bare `@jit`
        if decorator_args:
            # Decorator options must be keyword arguments.
            raise DSLUserCodeError(
                DiagId.CALL_ARGUMENTS,
                function_name=f"@{kind}",
                detail=f"it takes no option, but {len(decorator_args)} positional "
                "value(s) were given",
            )
        return jit_runner_decorator  # `@jit()`

    @classmethod
    def make_decorator(cls, kind: str) -> Any:
        """The ``@kind`` decorator of a decorator plugin. As a classmethod it
        binds the class it is accessed through, a subclass included."""

        def decorator(dsl_cls: type["BaseDSL"], *args: Any, **kwargs: Any) -> Any:
            location = dsl_cls.get_location_from_frame(inspect.currentframe().f_back)
            return dsl_cls.jit_runner(dsl_cls, kind, location, *args, **kwargs)

        decorator.__name__ = kind
        decorator._plugin_decorator = True
        return classmethod(decorator)

    @classmethod
    def _decorator_plugin(cls, kind: str) -> DecoratorPlugin | None:
        """Find a decorator in the class records before an instance exists."""
        for klass in cls.__mro__:
            record = klass.__dict__.get("plugins")
            if isinstance(record, PluginSet):
                plugin = record.decorator(kind)
                if plugin is not None:
                    return plugin
        return None

    @classmethod
    def _dispatch_decorated(cls, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Dispatch to the decorator plugin: ``launch`` inside a trace, ``call``
        outside one. A missing plugin is diagnosed."""
        dsl = cls._get_dsl()
        kind = func._decorator_kind
        plugin = dsl.plugins.decorator(kind)
        if plugin is None:
            installed = cls._decorator_plugin(kind)
            plugin_name = (
                "DecoratorPlugin" if installed is None else type(installed).__name__
            )
            raise DSLUserCodeError(
                DiagId.CALL_PLUGIN_REQUIRED,
                name=f"@{kind}",
                plugin=f"the `{plugin_name}` plugin",
                fix=f"plugins = PluginSet(decorators=[{plugin_name}()])",
            )
        if in_trace():
            return plugin.launch(dsl, func, *args, **kwargs)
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
        order: every ``*args`` value, then ``**kwargs`` as sorted key and value."""
        values: list[Any] = []
        for name, arg in bound.arguments.items():
            kind = bound.signature.parameters[name].kind
            if kind is inspect.Parameter.VAR_POSITIONAL:
                values.extend(arg)
            elif kind is inspect.Parameter.VAR_KEYWORD:
                for key in sorted(arg):
                    values.extend((key, arg[key]))
            else:
                values.append(arg)
        for arg in values:
            if isinstance(arg, type):
                function_name = f"{function_name}_{arg.__name__}"
            elif isinstance(arg, (list, tuple)):
                function_name = f"{function_name}_{'_'.join(map(str, arg))}"
            else:
                function_name = f"{function_name}_{arg}"
        function_name = re.sub(r"0x[a-fA-F0-9]{8,16}", "", function_name)
        function_name = re.sub(r"[^a-zA-Z0-9_$.-]", "_", function_name)[:180]
        return self._name_mangling_prefix + function_name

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
        *,
        loc: Any = None,
    ) -> tuple[Any, ir.Block, Any]:
        """Build the entry op and run the Python body at its insertion point."""
        func_op, entry_block = entry.generate_func_op(name, [], loc=loc)
        with ir.InsertionPoint(entry_block):
            result = func(*args, **kwonlyargs)
        return func_op, entry_block, result

    def generate_original_ir(
        self,
        entry: DecoratorPlugin,
        func: Callable[..., Any],
        function_name: str,
        args: tuple[Any, ...],
        kwonlyargs: dict[str, Any],
        sig: inspect.Signature,
        location: DSLLocation | None = None,
    ) -> ir.Module:
        """Trace one function into a fresh module and verify the completed IR."""
        declared = sig.return_annotation
        if declared not in (inspect.Signature.empty, None):
            raise DSLUserCodeError(
                DiagId.TYPE_RETURN_MISMATCH,
                got=f"the declared return type `{getattr(declared, '__name__', declared)}`",
                detail="",
            )
        loc = self.get_ir_location(location)
        module = ir.Module.create(loc=loc)
        with ir.InsertionPoint(module.body):
            func_op, entry_block, result = self.trace_body(
                entry, function_name, func, args, kwonlyargs, loc=loc
            )
            if result is not None:
                raise DSLUserCodeError(
                    DiagId.TYPE_RETURN_MISMATCH,
                    got=f"a `{type(result).__name__}` from the body",
                    detail="",
                )
            with ir.InsertionPoint(entry_block):
                entry.generate_return(func_op, [], loc=loc)
        module.operation.verify()
        return module

    def run(
        self,
        entry: DecoratorPlugin,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Bind Python arguments, trace the function, and optionally print its IR."""
        sig = self._get_signature(func)
        bound = self._get_function_bound_args(sig, func.__name__, *args, **kwargs)
        args, kwargs = self._canonicalize_args(bound)
        # An SSA value from another context is not a Python specialization.
        # SSA operands passed between helpers inside a trace bypass this entry.
        if any(isinstance(arg, ir.Value) for arg in (*args, *kwargs.values())):
            raise DSLUserCodeError(
                DiagId.CALL_ARGUMENTS,
                function_name=func.__name__,
                detail="the host entry accepts only compile-time Python arguments",
            )
        function_name = self.mangle_name(func.__name__, bound)
        with active_dsl(self), ir.Context() as ctx:
            ctx.enable_multithreading(False)
            with self.get_ir_location(func._decorator_location):
                module = self.generate_original_ir(
                    entry,
                    func,
                    function_name,
                    args,
                    kwargs,
                    sig,
                    location=func._decorator_location,
                )
                if os.environ.get(f"{self.name}_PRINT_IR", "0") == "1":
                    print(module)
