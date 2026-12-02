# RUN: %PYTHON %s 2>&1 | FileCheck %s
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

    def __init__(self):
        super().__init__(name="NO_HOOKS_DSL")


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
