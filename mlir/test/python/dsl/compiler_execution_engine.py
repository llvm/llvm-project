# REQUIRES: host-supports-jit
# RUN: env EXEC_DSL_PRINT_IR=1 %PYTHON %s | FileCheck %s
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile traced functions and run them on the CPU through a compiler plugin."""

from mlir.dsl import BaseDSL, CompilerPlugin, DSLRuntimeError, PluginSet
from mlir.dsl.plugins.compiler import execution_engine
from mlir.dsl.plugins.decorators.jit import func
from mlir.dsl.plugins.type_ops import UpstreamDialectTypeOps, arith
from mlir.dsl.types.typing import Boolean, Float32, Float64, Int32, Int64


# ===----------------------------------------------------------------------===
# ===----           sub-DSL Implementation                         ====----===
# ===----------------------------------------------------------------------===


# Example DSL: scalars over the arith dialect, executed on the CPU.
class ExecDSL(BaseDSL):
    plugins = PluginSet(
        type_ops=UpstreamDialectTypeOps(scalars=arith),
        compiler=execution_engine.Compiler(),
        decorators=(func.Jit(),),
    )

    def pipeline(self):
        return [
            "convert-arith-to-llvm",
            "convert-func-to-llvm",
            "reconcile-unrealized-casts",
        ]


jit = ExecDSL.jit


# ===----------------------------------------------------------------------===
# ===----               DSL Test Cases                             ====----===
# ===----------------------------------------------------------------------===


@jit
def add(a: Int32, b: Int32) -> Int32:
    return a + b


# The printed module is the traced one, before the pipeline lowers it.
# CHECK-LABEL: func.func @add(
# CHECK: arith.addi
# The result is a DSL value holding the Python scalar the function returned.
# CHECK: ADD: 5 Int32(5)
result = add(2, 3)
print("ADD:", result, repr(result))
# Every call traces and compiles again.
# CHECK-LABEL: func.func @add(
# CHECK: ADD AGAIN: 42
print("ADD AGAIN:", add(40, 2))
# A result is a DSL value, so it is a function argument of the next call.
# CHECK-LABEL: func.func @add(
# CHECK-LABEL: func.func @add(
# CHECK: ADD RESULT: 10
print("ADD RESULT:", add(add(1, 2), 7))


@jit
def float_ops(x: Float32, y: Float32) -> Float32:
    return x * y + 0.25


# CHECK-LABEL: func.func @float_ops(
# CHECK: FLOAT: 3.25 Float32
result = float_ops(1.5, 2)
print("FLOAT:", result, type(result).__name__)


@jit
def affine(a: Int32, factor, *, bias: Int64):
    return a * factor + bias


# A Python argument specializes the trace, the result type included; the typed
# ones are marshalled in the order of the function arguments, a keyword-only
# one included.
# CHECK-LABEL: func.func @"affine_-3"(%{{.+}}: i32, %{{.+}}: i64) -> i64
# CHECK: AFFINE: 88
print("AFFINE:", affine(4, -3, bias=100))
# CHECK-LABEL: func.func @affine_2.5(%{{.+}}: i32, %{{.+}}: i64) -> f64
# CHECK: AFFINE FLOAT: 110.0 Float64
result = affine(4, 2.5, bias=100)
print("AFFINE FLOAT:", result, type(result).__name__)


@jit
def compare(x: Float64, flag: Boolean) -> Boolean:
    return (x < 1.5) > flag


# Two Boolean order as 0 and 1.
# CHECK-LABEL: func.func @compare(
# CHECK: COMPARE: False True
results = compare(1.25, True), compare(1.25, False)
print("COMPARE:", *results)


@jit
def convert(x: Float64, w: Int64) -> Int32:
    return Int32(x) + Int32(w)


# A float truncates toward zero; an integer wraps to the width.
# CHECK-LABEL: func.func @convert(
# CHECK: CONVERT: -1
print("CONVERT:", convert(-2.75, 2**32 + 1))


@jit
def unannotated(x):
    return x * x


# A DSL value at the call makes the parameter a function argument.
# CHECK-LABEL: func.func @unannotated(%{{.+}}: i64) -> i64
# CHECK: UNANNOTATED: 1099511627776
print("UNANNOTATED:", unannotated(Int64(2**20)))


@jit
def folded() -> Int32:
    return Int32(3) + 4


# CHECK-LABEL: func.func @folded() -> i32
# CHECK: FOLDED: 7
print("FOLDED:", folded())


@jit
def no_result(a: Int32):
    a + 1


# CHECK-LABEL: func.func @no_result(
# CHECK: NO RESULT: None
print("NO RESULT:", no_result(1))


# ===----------------------------------------------------------------------===
# ===----               Error Cases                                ====----===
# ===----------------------------------------------------------------------===


# The base `pipeline()` has no pass: the module never reaches the LLVM dialect.
class NoPipelineDSL(BaseDSL):
    plugins = ExecDSL.plugins


class BadPipelineDSL(NoPipelineDSL):
    def pipeline(self):
        return ["no-such-pass"]


class NoCompilerHooksDSL(NoPipelineDSL):
    plugins = PluginSet(
        type_ops=UpstreamDialectTypeOps(scalars=arith),
        compiler=CompilerPlugin(),
        decorators=(func.Jit(),),
    )


def one() -> Int32:
    return Int32(1)


# A `PluginSet` on a subclass replaces the parent's: without a compiler in it the
# call only traces.
class TraceOnlyDSL(ExecDSL):
    plugins = PluginSet(
        type_ops=UpstreamDialectTypeOps(scalars=arith), decorators=(func.Jit(),)
    )


# CHECK: TRACE ONLY: None
print("TRACE ONLY:", TraceOnlyDSL.jit(one)())


def expect_error(label, fn):
    try:
        fn()
    except DSLRuntimeError as exc:
        print(label, exc)
    else:
        raise AssertionError(f"{label}: expected an error")


expect_error("NO_PIPELINE:", lambda: NoPipelineDSL.jit(one)())
expect_error("BAD_PIPELINE:", lambda: BadPipelineDSL.jit(one)())
expect_error("NO_HOOKS:", lambda: NoCompilerHooksDSL.jit(one)())
expect_error("NOT_COMPILER:", lambda: PluginSet(compiler=func.Jit()))
# CHECK: NO_PIPELINE: failed to create the execution engine: the passes of `pipeline()` must lower the module to the LLVM dialect
# CHECK: BAD_PIPELINE: the pass pipeline `builtin.module(no-such-pass)` failed
# CHECK: NO_HOOKS: `CompilerPlugin` (a `compiler` plugin) does not implement `compile_and_jit`
# CHECK: NOT_COMPILER: PluginSet.compiler takes a CompilerPlugin instance
