# RUN: env PRINT_DSL_PRINT_IR=1 CHILD_DSL_PRINT_IR=on %PYTHON %s 2>&1 | FileCheck %s
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Trace existing MLIR builders without DSL types or a compiler."""

import os

from mlir import ir
from mlir.dialects import arith, gpu
from mlir.dsl import BaseDSL, DSLRuntimeError, DSLUserCodeError, PluginSet
from mlir.dsl.core.common import get_bool_env_var, get_current_dsl
from mlir.dsl.core.diagnostics import DiagId
from mlir.dsl.plugins.decorators.jit import func


# ===----------------------------------------------------------------------===
# ===----           sub-DSL Implementation                         ====----===
# ===----------------------------------------------------------------------===


# Example DSL: PrintDSL
class PrintDSL(BaseDSL):
    plugins = PluginSet(decorators=(func.Jit(),))


# ===----------------------------------------------------------------------===
# ===----               DSL Test Cases                             ====----===
# ===----------------------------------------------------------------------===


@PrintDSL.jit
def hello():
    gpu.printf("hello\n")


# CHECK-LABEL: func.func @hello()
# CHECK: gpu.printf "hello
# CHECK: return
assert hello() is None


@PrintDSL.jit()
def repeat(count, *, text="hello"):
    for _ in range(count):
        gpu.printf(text)


# CHECK-LABEL: func.func @repeat_2_again()
# CHECK: gpu.printf "again"
# CHECK-NEXT: gpu.printf "again"
# CHECK-NEXT: return
repeat(2, text="again")


@PrintDSL.jit
def print_parts(*texts, **named):
    for text in texts:
        gpu.printf(text)
    for text in named.values():
        gpu.printf(text)


# CHECK-LABEL: func.func @print_parts_left_right_end_last()
# CHECK: gpu.printf "left"
# CHECK-NEXT: gpu.printf "right"
# CHECK-NEXT: gpu.printf "last"
# CHECK-NEXT: return
print_parts("left", "right", end="last")


@PrintDSL.jit
def symbol(*values, flag=False, **named):
    pass


# Every argument is part of the symbol, in signature order; `**named` keeps
# the order of the call.
# CHECK-LABEL: func.func @symbol_1_2_False()
symbol(1, 2)
# CHECK-LABEL: func.func @symbol_1_3_True_b_5_a_4()
symbol(1, 3, flag=True, b=5, a=4)


@PrintDSL.jit
def print_value(value):
    gpu.printf("value=%d\n", value)


@PrintDSL.jit
def nested():
    value = arith.constant(ir.IntegerType.get_signless(32), 7)
    print_value(value)


# CHECK-LABEL: func.func @nested()
# CHECK: %[[VALUE:.+]] = arith.constant 7 : i32
# CHECK-NEXT: gpu.printf "value=%d{{.*}}", %[[VALUE]] : i32
# CHECK-NEXT: return
nested()


def expect_error(label, fn):
    try:
        fn()
    except (DSLUserCodeError, DSLRuntimeError) as exc:
        print(f"{label} {type(exc).__name__}: {exc}")
    else:
        raise AssertionError(f"{label}: expected an error")
    assert get_current_dsl() is None


@PrintDSL.jit
def invalid_result():
    return object()


@PrintDSL.jit
def declared_result() -> int:
    return None


expect_error("NOT_FUNCTION", lambda: PrintDSL.jit()(7))
expect_error("MISSING_ARGUMENT", repeat)
expect_error("EXTRA_ARGUMENT", lambda: hello(7))
expect_error("RESULT", invalid_result)
expect_error("RETURN_TYPE", declared_result)
expect_error("DUPLICATE", lambda: PluginSet(decorators=(func.Jit(), func.Jit())))
# CHECK: NOT_FUNCTION DSLUserCodeError: @jit requires a Python function, got a `int`
# CHECK-NEXT: MISSING_ARGUMENT DSLUserCodeError: repeat: missing a required argument
# CHECK-NEXT: EXTRA_ARGUMENT DSLUserCodeError: hello: too many positional arguments
# CHECK-NEXT: RESULT DSLUserCodeError: A traced function returns one DSL scalar or None, got a `object` from the body
# CHECK-NEXT: RETURN_TYPE DSLUserCodeError: A traced function returns one DSL scalar or None, got `None` while it declares the return type `int`
# CHECK-NEXT: DUPLICATE DSLRuntimeError: a `PluginSet` has more than one @jit decorator

# A missing template field prints as the field name.
print("MISSING_FIELD:", DSLUserCodeError(DiagId.CALL_ARGUMENTS, function_name="f"))
# CHECK: MISSING_FIELD: f: {detail}


# `on` enables the switch as `1` does.
class ChildDSL(PrintDSL):
    _max_symbol_length = 12


@ChildDSL.jit
def child():
    gpu.printf("child\n")


# CHECK-LABEL: func.func @child()
# CHECK: gpu.printf "child
child()
# A DSL sets the length its symbols are cut to.
# CHECK-LABEL: func.func @symbol_1_2_F()
ChildDSL.jit(symbol)(1, 2)
os.environ["BAD_SWITCH"] = "maybe"
expect_error("SWITCH", lambda: get_bool_env_var("BAD_SWITCH"))
# CHECK: SWITCH DSLRuntimeError: BAD_SWITCH='maybe' is not a boolean: use one of 1, true, yes, on, 0, false, no, off
# A subclass inherits the decorators; each class owns one instance, named
# after the class.
assert PrintDSL._get_dsl() is PrintDSL._get_dsl()
assert type(ChildDSL._get_dsl()) is ChildDSL
assert PrintDSL._get_dsl().name == "PRINT_DSL"
assert ChildDSL._get_dsl().name == "CHILD_DSL"
print("TRACE RESTORED", get_current_dsl() is None)
# CHECK: TRACE RESTORED True
