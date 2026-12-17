# RUN: env TRACE_PRINT_IR=1 MY_HTTP_DSL_PRINT_IR=1 %PYTHON %s 2>&1 | FileCheck %s
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The `PluginSet` of a DSL class and the decorators it installs."""

import inspect

from mlir.dsl import (
    BaseDSL,
    DecoratorPlugin,
    DSLRuntimeError,
    DSLUserCodeError,
    PluginSet,
)
from mlir.dsl.plugins.decorators.jit import func


def expect_error(label, fn):
    try:
        fn()
    except (DSLRuntimeError, DSLUserCodeError) as exc:
        print(f"{label} {type(exc).__name__}: {exc}")
    else:
        raise AssertionError(f"{label}: expected an error")


# ===----------------------------------------------------------------------===
# ===----               Plugin Hooks                               ====----===
# ===----------------------------------------------------------------------===


# A decorator plugin without the function-entry hooks.
class NoHooksDSL(BaseDSL):
    plugins = PluginSet(decorators=(DecoratorPlugin(),))


@NoHooksDSL.jit
def no_hooks():
    pass


expect_error("NO_HOOKS", no_hooks)
# CHECK: NO_HOOKS DSLRuntimeError: `DecoratorPlugin` (a `decorators` plugin) does not implement `generate_func_op`


# ===----------------------------------------------------------------------===
# ===----               Decorator Names                            ====----===
# ===----------------------------------------------------------------------===


class Keyword(func.Jit):
    decorator_name = "lambda"


class NotIdentifier(func.Jit):
    decorator_name = "my-jit"


class NotString(func.Jit):
    decorator_name = None


expect_error("KEYWORD", lambda: PluginSet(decorators=(Keyword(),)))
expect_error("NOT_IDENTIFIER", lambda: PluginSet(decorators=(NotIdentifier(),)))
expect_error("NOT_STRING", lambda: PluginSet(decorators=(NotString(),)))
# CHECK: KEYWORD DSLRuntimeError: `Keyword.decorator_name` must be a Python identifier, not 'lambda'
# CHECK-NEXT: NOT_IDENTIFIER DSLRuntimeError: `NotIdentifier.decorator_name` must be a Python identifier, not 'my-jit'
# CHECK-NEXT: NOT_STRING DSLRuntimeError: `NotString.decorator_name` must be a Python identifier, not None


# A decorator cannot take the name of a core attribute.
class Reserved(func.Jit):
    decorator_name = "plugins"


def reserved():
    class ReservedDSL(BaseDSL):
        plugins = PluginSet(decorators=(Reserved(),))


expect_error("RESERVED", reserved)
# CHECK-NEXT: RESERVED DSLRuntimeError: `Reserved` adds a decorator `@plugins`, but `plugins` is already a `BaseDSL` attribute; pick another `decorator_name`


# ===----------------------------------------------------------------------===
# ===----               DSL Names                                  ====----===
# ===----------------------------------------------------------------------===


# The name is derived from the class name: the prefix of `<NAME>_PRINT_IR`.
class MyHTTPDsl(BaseDSL):
    plugins = PluginSet(decorators=(func.Jit(),))


class NamedDSL(MyHTTPDsl):
    def __init__(self):
        super().__init__(name="TRACE")


class QuietDSL(MyHTTPDsl):
    pass


@MyHTTPDsl.jit
def derived_name():
    pass


@NamedDSL.jit
def explicit_name():
    pass


@QuietDSL.jit
def not_printed():
    pass


# CHECK-LABEL: func.func @derived_name()
derived_name()
# CHECK-LABEL: func.func @explicit_name()
explicit_name()
# CHECK-NOT: @not_printed
not_printed()
print("NAMES", MyHTTPDsl().name, NamedDSL().name, QuietDSL().name)
expect_error("EMPTY_NAME", lambda: BaseDSL(name=""))
# CHECK: NAMES MY_HTTP_DSL TRACE QUIET_DSL
# CHECK-NEXT: EMPTY_NAME DSLRuntimeError: a DSL needs a name: its environment prefix


# ===----------------------------------------------------------------------===
# ===----               Plugin Inheritance                         ====----===
# ===----------------------------------------------------------------------===


class Kernel(func.Jit):
    decorator_name = "kernel"


class ParentDSL(BaseDSL):
    plugins = PluginSet(decorators=(func.Jit(),))


class InheritDSL(ParentDSL):
    pass


# Listing the parent's decorators adds to them.
class AddDSL(ParentDSL):
    plugins = PluginSet(decorators=(*ParentDSL.plugins.decorators, Kernel()))


class KernelDSL(BaseDSL):
    plugins = PluginSet(decorators=(Kernel(),))


class BothDSL(ParentDSL, KernelDSL):
    plugins = PluginSet(decorators=(func.Jit(), Kernel()))


def decorators(cls):
    names = [name for name in ("jit", "kernel") if hasattr(cls, name)]
    for name in names:
        assert getattr(cls, name)(lambda: None)() is None  # the call traces
    return f"{cls.__name__}: {' '.join(names)}"


# A `PluginSet` cannot drop a decorator of a parent.
def dropped():
    class DropDSL(ParentDSL):
        plugins = PluginSet(decorators=(Kernel(),))


# Without its own `PluginSet` the first parent's is used, and it drops `kernel`.
def first_parent():
    class FirstParentDSL(ParentDSL, KernelDSL):
        pass


for cls in (ParentDSL, InheritDSL, AddDSL, BothDSL):
    print(decorators(cls))
expect_error("DROPPED", dropped)
expect_error("FIRST_PARENT", first_parent)
# CHECK: ParentDSL: jit
# CHECK-NEXT: InheritDSL: jit
# CHECK-NEXT: AddDSL: jit kernel
# CHECK-NEXT: BothDSL: jit kernel
# CHECK-NEXT: DROPPED DSLRuntimeError: `DropDSL.plugins` does not list `@jit` of `ParentDSL`: write `plugins = PluginSet(decorators=(*ParentDSL.plugins.decorators, ...))`
# CHECK-NEXT: FIRST_PARENT DSLRuntimeError: `FirstParentDSL.plugins` does not list `@kernel` of `KernelDSL`: write `plugins = PluginSet(decorators=(*KernelDSL.plugins.decorators, ...))`


# A decorator a class defines itself is kept.
class OwnDSL(ParentDSL):
    plugins = PluginSet(decorators=(func.Jit(),))

    @classmethod
    def jit(cls, fn):
        return "own"


class OwnAddDSL(OwnDSL):
    plugins = PluginSet(decorators=(*OwnDSL.plugins.decorators, Kernel()))


print("OWN", OwnDSL.jit(None), OwnAddDSL.jit(None), hasattr(OwnAddDSL, "kernel"))
# CHECK: OWN own own True


# A plugin of the same `decorator_name` overrides the parent's, which keeps
# its own.
class Override(func.Jit):
    def call(self, dsl, fn, *args, **kwargs):
        return f"override in {type(dsl).__name__}"


class OverrideDSL(ParentDSL):
    plugins = PluginSet(decorators=(Override(),))


print("OVERRIDE", OverrideDSL.jit(lambda: None)(), ParentDSL.jit(lambda: None)())
# CHECK: OVERRIDE override in OverrideDSL None


def not_a_plugin_set():
    class ListDSL(BaseDSL):
        plugins = [func.Jit()]


expect_error("NOT_A_SET", not_a_plugin_set)
expect_error("NOT_A_TUPLE", lambda: PluginSet(decorators=[func.Jit()]))
# CHECK: NOT_A_SET DSLRuntimeError: `ListDSL.plugins` must be a `PluginSet`, not a `list`: write `plugins = PluginSet(decorators=(Foo(),))`
# CHECK-NEXT: NOT_A_TUPLE DSLRuntimeError: PluginSet.decorators takes a tuple of plugins, not a `list`: write `decorators=(Foo(),)`


# A hand-written decorator needs its plugin in the `PluginSet`.
class HandWrittenDSL(BaseDSL):
    @classmethod
    def custom(cls, fn):
        location = cls.get_location_from_frame(inspect.currentframe())
        return cls._make_decorator("custom", location, fn)


expect_error("NO_PLUGIN", HandWrittenDSL.custom(lambda: None))
# CHECK: NO_PLUGIN DSLUserCodeError: @custom needs a decorator plugin named `custom`. List it in `HandWrittenDSL.plugins`.
