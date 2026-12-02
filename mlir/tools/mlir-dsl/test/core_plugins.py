# RUN: env TRACE_PRINT_IR=1 MY_HTTP_DSL_PRINT_IR=1 %PYTHON %s 2>&1 | FileCheck %s
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The plugin record of a DSL class and the decorators it installs."""

from mlir.dsl import BaseDSL, DecoratorPlugin, DSLRuntimeError, PluginSet
from mlir.dsl.plugins.decorators.jit import func


def expect_error(label, fn):
    try:
        fn()
    except (DSLRuntimeError, AttributeError) as exc:
        print(f"{label} {type(exc).__name__}: {exc}")
    else:
        raise AssertionError(f"{label}: expected an error")


# ===----------------------------------------------------------------------===
# ===----               Plugin Hooks                               ====----===
# ===----------------------------------------------------------------------===


# A decorator plugin without the function-entry hooks.
class NoHooksDSL(BaseDSL):
    plugins = PluginSet(decorators=[DecoratorPlugin()])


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


expect_error("KEYWORD", lambda: PluginSet(decorators=[Keyword()]))
expect_error("NOT_IDENTIFIER", lambda: PluginSet(decorators=[NotIdentifier()]))
expect_error("NOT_STRING", lambda: PluginSet(decorators=[NotString()]))
# CHECK: KEYWORD DSLRuntimeError: `Keyword.decorator_name` must be a Python identifier, not 'lambda'
# CHECK-NEXT: NOT_IDENTIFIER DSLRuntimeError: `NotIdentifier.decorator_name` must be a Python identifier, not 'my-jit'
# CHECK-NEXT: NOT_STRING DSLRuntimeError: `NotString.decorator_name` must be a Python identifier, not None


# A decorator cannot take the name of a core attribute.
class Reserved(func.Jit):
    decorator_name = "plugins"


def reserved():
    class ReservedDSL(BaseDSL):
        plugins = PluginSet(decorators=[Reserved()])


expect_error("RESERVED", reserved)
# CHECK-NEXT: RESERVED DSLRuntimeError: `Reserved` adds a decorator `@plugins`, but `plugins` is already a `BaseDSL` attribute; pick another `decorator_name`


# ===----------------------------------------------------------------------===
# ===----               DSL Names                                  ====----===
# ===----------------------------------------------------------------------===


# The name is derived from the class name: the prefix of `<NAME>_PRINT_IR`.
class MyHTTPDsl(BaseDSL):
    plugins = PluginSet(decorators=[func.Jit()])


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
    plugins = PluginSet(decorators=[func.Jit()])


class InheritDSL(ParentDSL):
    pass


# A record on a subclass replaces the parent's: `jit` is not listed.
class ReplaceDSL(ParentDSL):
    plugins = PluginSet(decorators=[Kernel()])


# Listing the parent's decorators adds to them.
class AddDSL(ParentDSL):
    plugins = PluginSet(decorators=[*ParentDSL.plugins.decorators, Kernel()])


class RelistDSL(ReplaceDSL):
    plugins = PluginSet(decorators=[func.Jit()])


def decorators(cls):
    names = [name for name in ("jit", "kernel") if hasattr(cls, name)]
    for name in names:
        assert getattr(cls, name)(lambda: None)() is None  # the call traces
    return f"{cls.__name__}: {' '.join(names)}"


class KernelDSL(BaseDSL):
    plugins = PluginSet(decorators=[Kernel()])


# Without a record, the nearest record of the parents decides.
class FirstParentDSL(ParentDSL, KernelDSL):
    pass


for cls in (ParentDSL, InheritDSL, ReplaceDSL, AddDSL, RelistDSL, FirstParentDSL):
    print(decorators(cls))
expect_error("REPLACED", lambda: ReplaceDSL.jit)
expect_error("FIRST_PARENT", lambda: FirstParentDSL.kernel)
# CHECK: ParentDSL: jit
# CHECK-NEXT: InheritDSL: jit
# CHECK-NEXT: ReplaceDSL: kernel
# CHECK-NEXT: AddDSL: jit kernel
# CHECK-NEXT: RelistDSL: jit
# CHECK-NEXT: FirstParentDSL: jit
# CHECK-NEXT: REPLACED AttributeError: `ReplaceDSL` has no `@jit` decorator: its `plugins` record does not list one
# CHECK-NEXT: FIRST_PARENT AttributeError: `FirstParentDSL` has no `@kernel` decorator: its `plugins` record does not list one


# A decorator a class defines itself is not a plugin's: it is never removed.
class OwnDSL(ParentDSL):
    plugins = PluginSet(decorators=[func.Jit()])

    @classmethod
    def jit(cls, fn):
        return "own"


class OwnChildDSL(OwnDSL):
    plugins = PluginSet(decorators=[Kernel()])


# The additive spelling keeps a hand-written decorator of the parent.
class OwnAddDSL(OwnDSL):
    plugins = PluginSet(decorators=[*OwnDSL.plugins.decorators, Kernel()])


print("OWN", OwnChildDSL.jit(None), OwnAddDSL.jit(None), hasattr(OwnAddDSL, "kernel"))
# CHECK: OWN own own True
