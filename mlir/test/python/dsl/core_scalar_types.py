# RUN: env ARITH_DSL_PRINT_IR=1 EMIT_C_ADD_DSL_PRINT_IR=1 %PYTHON %s 2>&1 | FileCheck %s
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Trace typed scalar parameters and results through a type_ops plugin."""

from mlir import ir
from mlir.dialects import arith as arith_dialect
from mlir.dialects import emitc
from mlir.extras import types as T
from mlir.dsl import (
    BaseDSL,
    DSLRuntimeError,
    DSLUserCodeError,
    PluginSet,
    TypeOpsPlugin,
)
from mlir.dsl.plugins.decorators.jit import func
from mlir.dsl.plugins.type_ops import UpstreamDialectTypeOps, arith
from mlir.dsl.types.typing import Boolean, Float32, Float64, Int32, Int64, Integer

# ===----------------------------------------------------------------------===
# ===----           sub-DSL Implementation                         ====----===
# ===----------------------------------------------------------------------===


# Example DSL: scalars over the arith dialect, no compiler.
class ArithDSL(BaseDSL):
    plugins = PluginSet(
        type_ops=UpstreamDialectTypeOps(scalars=arith), decorators=(func.Jit(),)
    )


jit = ArithDSL.jit


# ===----------------------------------------------------------------------===
# ===----               DSL Test Cases                             ====----===
# ===----------------------------------------------------------------------===


@jit
def int_ops(a: Int32, b: Int32) -> Int32:
    return a + b * a - b


# CHECK-LABEL: func.func @int_ops(
# CHECK-SAME: %[[A:.+]]: i32, %[[B:.+]]: i32) -> i32
# CHECK: %[[MUL:.+]] = arith.muli %[[B]], %[[A]] : i32
# CHECK: %[[ADD:.+]] = arith.addi %[[A]], %[[MUL]] : i32
# CHECK: %[[SUB:.+]] = arith.subi %[[ADD]], %[[B]] : i32
# CHECK: return %[[SUB]] : i32
# Without a compiler a call only traces.
print("TRACE RESULT:", int_ops(2, 3))
# CHECK: TRACE RESULT: None


@jit
def float_ops(x: Float32, y: Float32) -> Float32:
    return x * y + x - y


# CHECK-LABEL: func.func @float_ops(
# CHECK-SAME: %[[X:.+]]: f32, %[[Y:.+]]: f32) -> f32
# CHECK: %[[MUL:.+]] = arith.mulf %[[X]], %[[Y]] : f32
# CHECK: %[[ADD:.+]] = arith.addf %[[MUL]], %[[X]] : f32
# CHECK: %[[SUB:.+]] = arith.subf %[[ADD]], %[[Y]] : f32
# CHECK: return %[[SUB]] : f32
float_ops(1.5, 2)


@jit
def compare(a: Int32, b: Int32, x: Float64) -> Boolean:
    return (a < b) <= (x != 1.5)


# The Float32 literal widens to the Float64 operand. Two `i1` order unsigned.
# CHECK-LABEL: func.func @compare(
# CHECK-SAME: %[[A:.+]]: i32, %[[B:.+]]: i32, %[[X:.+]]: f64) -> i1
# CHECK: %[[LT:.+]] = arith.cmpi slt, %[[A]], %[[B]] : i32
# CHECK: %[[C:.+]] = arith.constant 1.500000e+00 : f64
# CHECK: %[[NE:.+]] = arith.cmpf une, %[[X]], %[[C]] : f64
# CHECK: %[[LE:.+]] = arith.cmpi ule, %[[LT]], %[[NE]] : i1
# CHECK: return %[[LE]] : i1
compare(1, 2, 3.0)


@jit
def reflected(a: Int32, x: Float32) -> Boolean:
    return (1 + a <= 2 * a) == ((x >= 0.5) == (x > 2 * x))


# CHECK-LABEL: func.func @reflected(
# CHECK-SAME: %[[A:.+]]: i32, %[[X:.+]]: f32) -> i1
# CHECK: %[[ADD:.+]] = arith.addi %[[A]], %{{.+}} : i32
# CHECK: %[[MUL:.+]] = arith.muli %[[A]], %{{.+}} : i32
# CHECK: arith.cmpi sle, %[[ADD]], %[[MUL]] : i32
# CHECK: arith.cmpf oge, %[[X]], %{{.+}} : f32
# CHECK: %[[MULF:.+]] = arith.mulf %[[X]], %{{.+}} : f32
# CHECK: arith.cmpf ogt, %[[X]], %[[MULF]] : f32
# CHECK: arith.cmpi eq, %{{.+}}, %{{.+}} : i1
reflected(1, 2.0)


@jit
def promote(a: Int32, w: Int64, x: Float32) -> Float64:
    return (2 - a) + w + x


# CHECK-LABEL: func.func @promote(
# CHECK-SAME: %[[A:.+]]: i32, %[[W:.+]]: i64, %[[X:.+]]: f32) -> f64
# CHECK: %[[C:.+]] = arith.constant 2 : i32
# CHECK: %[[SUB:.+]] = arith.subi %[[C]], %[[A]] : i32
# CHECK: %[[EXT:.+]] = arith.extsi %[[SUB]] : i32 to i64
# CHECK: %[[ADD:.+]] = arith.addi %[[EXT]], %[[W]] : i64
# CHECK: %[[LHS:.+]] = arith.sitofp %[[ADD]] : i64 to f64
# CHECK: %[[RHS:.+]] = arith.extf %[[X]] : f32 to f64
# CHECK: %[[SUM:.+]] = arith.addf %[[LHS]], %[[RHS]] : f64
# CHECK: return %[[SUM]] : f64
promote(1, 2, 3.0)


@jit
def casts(a: Int32, w: Int64, x: Float64) -> Float32:
    flag = Boolean(a) + Boolean(x)
    n = Int64(flag) + Int32(w) + x.to(Int32)
    return Float32(n) + Float32(flag) + Float32(x)


# CHECK-LABEL: func.func @casts(
# CHECK-SAME: %[[A:.+]]: i32, %[[W:.+]]: i64, %[[X:.+]]: f64) -> f32
# CHECK: %[[ZI:.+]] = arith.constant 0 : i32
# CHECK: %[[BA:.+]] = arith.cmpi ne, %[[A]], %[[ZI]] : i32
# CHECK: %[[ZF:.+]] = arith.constant 0.000000e+00 : f64
# CHECK: %[[BX:.+]] = arith.cmpf une, %[[X]], %[[ZF]] : f64
# Two Boolean add as Int32, and the sum is a Boolean again.
# CHECK: %[[IA:.+]] = arith.extui %[[BA]] : i1 to i32
# CHECK: %[[IX:.+]] = arith.extui %[[BX]] : i1 to i32
# CHECK: %[[SUM:.+]] = arith.addi %[[IA]], %[[IX]] : i32
# CHECK: %[[FLAG:.+]] = arith.cmpi ne, %[[SUM]], %{{.+}} : i32
# CHECK: arith.extui %[[FLAG]] : i1 to i64
# CHECK: %[[T:.+]] = arith.trunci %[[W]] : i64 to i32
# CHECK: arith.extsi %[[T]] : i32 to i64
# CHECK: %[[I:.+]] = arith.fptosi %[[X]] : f64 to i32
# CHECK: arith.extsi %[[I]] : i32 to i64
# CHECK: %[[N:.+]] = arith.addi
# CHECK: arith.sitofp %[[N]] : i64 to f32
# CHECK: arith.uitofp %[[FLAG]] : i1 to f32
# CHECK: arith.truncf %[[X]] : f64 to f32
# CHECK: return %{{.+}} : f32
casts(1, 2, 3.0)


# The result of an MLIR op is a raw `ir.Value`: a constructor converts it, and an
# operator gives it the DSL type of its MLIR type.
@jit
def raw_values(a: Int32, x: Float32) -> Int64:
    i, f = arith_dialect.addi(a.value, a.value), arith_dialect.negf(x.value)
    n = Int32(f) + i
    n = n + Boolean(i)
    n = i - n
    n = n + (x * i < f) + (n == i)
    return Int64(i) + n


# CHECK-LABEL: func.func @raw_values(
# CHECK-SAME: %[[A:.+]]: i32, %[[X:.+]]: f32) -> i64
# CHECK: %[[I:.+]] = arith.addi %[[A]], %[[A]] : i32
# CHECK: %[[F:.+]] = arith.negf %[[X]] : f32
# CHECK: %[[N0:.+]] = arith.fptosi %[[F]] : f32 to i32
# CHECK: %[[N1:.+]] = arith.addi %[[N0]], %[[I]] : i32
# CHECK: %[[B:.+]] = arith.cmpi ne, %[[I]], %{{.+}} : i32
# CHECK: %[[BI:.+]] = arith.extui %[[B]] : i1 to i32
# CHECK: %[[N2:.+]] = arith.addi %[[N1]], %[[BI]] : i32
# CHECK: %[[N3:.+]] = arith.subi %[[I]], %[[N2]] : i32
# CHECK: %[[XI:.+]] = arith.sitofp %[[I]] : i32 to f32
# CHECK: %[[MUL:.+]] = arith.mulf %[[X]], %[[XI]] : f32
# CHECK: arith.cmpf olt, %[[MUL]], %[[F]] : f32
# CHECK: arith.cmpi eq, %[[N3]], %[[I]] : i32
# CHECK: arith.extsi %[[I]] : i32 to i64
raw_values(1, 2.0)


# The class of any other `ir.Value` may define the operator.
class Pair(ir.Value):
    def __radd__(self, other):
        return "reflected"


@jit
def other_value(a: Int32):
    pair = ir.VectorType.get([2], T.f32())
    zero = ir.DenseElementsAttr.get_splat(pair, ir.FloatAttr.get(T.f32(), 0.0))
    print("PAIR:", a + Pair(arith_dialect.constant(pair, zero)))


# CHECK: PAIR: reflected
other_value(1)


class Bit(Integer, width=1, mlir_type=T.bool): ...


@jit
def truth(flag: Boolean, bit: Bit, x: Float64):
    flag < bit
    Float32(bit)
    Bit(x)
    return Int32(flag) + Int32(bit)


# A float for a Boolean is its truth; the ops read `i1` as unsigned (true is
# 1), also for a one-bit dtype declared signed.
# CHECK-LABEL: func.func @truth(
# CHECK-SAME: %[[FLAG:.+]]: i1, %[[BIT:.+]]: i1, %[[X:.+]]: f64) -> i32
# CHECK: arith.cmpi ult, %[[FLAG]], %[[BIT]] : i1
# CHECK: arith.uitofp %[[BIT]] : i1 to f32
# CHECK: arith.fptoui %[[X]] : f64 to i1
# CHECK: arith.extui %[[FLAG]] : i1 to i32
# CHECK: arith.extui %[[BIT]] : i1 to i32
truth(0.5, 1, 2.0)


@jit
def unsigned(a: Int32, x: Float64):
    arith.cmp("lt", a.value, a.value, signed=False)
    arith.fptoi(x.value, False, Int32.mlir_type)
    arith.itofp(a.value, False, Float32.mlir_type)
    arith.int_to_int(a.value, Int64, src_signed=False)


# The type ops emit the unsigned op for an unsigned operand.
# CHECK-LABEL: func.func @unsigned(
# CHECK-SAME: %[[A:.+]]: i32, %[[X:.+]]: f64)
# CHECK: arith.cmpi ult, %[[A]], %[[A]] : i32
# CHECK: arith.fptoui %[[X]] : f64 to i32
# CHECK: arith.uitofp %[[A]] : i32 to f32
# CHECK: arith.extui %[[A]] : i32 to i64
unsigned(1, 2.0)


@jit
def scale(a: Int32, factor, *, bias: Float32, offset=1):
    return (a * factor + offset) * bias + Float32(a)


# A Python value specializes the trace and is in the symbol, a default too.
# CHECK-LABEL: func.func @scale_3_1(
# CHECK-SAME: %[[A:.+]]: i32, %[[BIAS:.+]]: f32) -> f32
# CHECK: %[[C3:.+]] = arith.constant 3 : i32
# CHECK: %[[MUL:.+]] = arith.muli %[[A]], %[[C3]] : i32
# CHECK: %[[C1:.+]] = arith.constant 1 : i32
# CHECK: %[[ADD:.+]] = arith.addi %[[MUL]], %[[C1]] : i32
# CHECK: %[[F:.+]] = arith.sitofp %[[ADD]] : i32 to f32
# CHECK: arith.mulf %[[F]], %[[BIAS]] : f32
# CHECK: arith.sitofp %[[A]] : i32 to f32
scale(4, 3, bias=0.5)


@jit
def untyped(x, n):
    return x * n


# A DSL value at the call makes a function argument of its type.
# CHECK-LABEL: func.func @untyped_2(
# CHECK-SAME: %[[X:.+]]: f32) -> f32
# CHECK: %[[C:.+]] = arith.constant 2.000000e+00 : f32
# CHECK: arith.mulf %[[X]], %[[C]] : f32
untyped(Float32(1.5), 2)
# CHECK-LABEL: func.func @untyped_5(
# CHECK-SAME: %[[X:.+]]: i64) -> i64
untyped(Int64(1), 5)


@jit
def variadic(*xs: Int64, scale: Int32 = 2, **named: Float32):
    return xs[0] * scale + named["bias"]


# DSL values in `*args` and `**kwargs` are function arguments too; a default
# takes the annotated type.
# CHECK-LABEL: func.func @variadic(
# CHECK-SAME: %[[X:.+]]: i64, %[[SCALE:.+]]: i32, %[[BIAS:.+]]: f32) -> f64
# CHECK: %[[EXT:.+]] = arith.extsi %[[SCALE]] : i32 to i64
# CHECK: %[[MUL:.+]] = arith.muli %[[X]], %[[EXT]] : i64
# CHECK: arith.sitofp %[[MUL]] : i64 to f64
# CHECK: arith.extf %[[BIAS]] : f32 to f64
variadic(Int64(1), bias=Float32(0.5))
# The annotation of `*args` and `**kwargs` converts each Python value.
# CHECK-LABEL: func.func @variadic(
# CHECK-SAME: %{{.+}}: i64, %{{.+}}: i32, %{{.+}}: f32) -> f64
variadic(1, bias=0.5)


@jit
def family(a: Integer) -> Integer:
    return a + 1


# CHECK-LABEL: func.func @family(
# CHECK-SAME: %[[A:.+]]: i64) -> i64
# CHECK: arith.constant 1 : i64
family(Int64(1))


@jit
def inlined(a: Int32):
    return float_ops(a, 2)


# A decorated function called inside a trace is inlined with its arguments
# unchanged: the Float32 annotations of `float_ops` convert nothing.
# CHECK-LABEL: func.func @inlined(
# CHECK-SAME: %[[A:.+]]: i32) -> i32
# CHECK: arith.muli %[[A]], %{{.+}} : i32
inlined(1)


@jit
def folded(a: Int32) -> Int32:
    return a + Int32(2) * 3


# Python values fold; the result is one constant.
# CHECK-LABEL: func.func @folded(
# CHECK-SAME: %[[A:.+]]: i32) -> i32
# CHECK-NEXT: %[[C:.+]] = arith.constant 6 : i32
# CHECK-NEXT: %[[R:.+]] = arith.addi %[[A]], %[[C]] : i32
# CHECK-NEXT: return %[[R]] : i32
folded(1)


@jit
def constant(n) -> Int64:
    return Int64(n) * 2


# CHECK-LABEL: func.func @constant_21() -> i64
# CHECK-NEXT: %[[C:.+]] = arith.constant 42 : i64
# CHECK-NEXT: return %[[C]] : i64
constant(21)

print(
    "FOLD:",
    (Int32(5) + 3).value,
    (Int32(2**31 - 1) + 1).value,
    (Int32(1) + 2.5).value,
    (2 - Int64(5)).value,
    (Boolean(True) + Boolean(True)).value,
    type(Boolean(True) + True).__name__,
    (Boolean(True) + True).value,
    type(Int32(1) + 2**40).__name__,
    type(Int64(1) + 2.5).__name__,
    bool(Int32(5) > Float64(2.5)),
    Int32(Float64(-3.7)).value,
    Int32(1) == "one",
)
# CHECK: FOLD: 8 -2147483648 3.5 -3 True Int32 2 Int64 Float64 True -3 False


# ===----------------------------------------------------------------------===
# ===----           A DSL With Its Own Type Ops                    ====----===
# ===----------------------------------------------------------------------===


# The core names no dialect: this DSL's `+` is an emitc op.
class EmitCAdd(UpstreamDialectTypeOps):
    def binary(self, op, lhs, rhs, *, signed=None):
        if op == "add":
            return emitc.add(lhs.type, lhs, rhs)
        return super().binary(op, lhs, rhs, signed=signed)


class EmitCAddDSL(BaseDSL):
    plugins = PluginSet(type_ops=EmitCAdd(scalars=arith), decorators=(func.Jit(),))


@EmitCAddDSL.jit
def other_add(a: Int32, b: Int32) -> Int32:
    return a + b * 2


# CHECK-LABEL: func.func @other_add(
# CHECK-SAME: %[[A:.+]]: i32, %[[B:.+]]: i32) -> i32
# CHECK: %[[MUL:.+]] = arith.muli %[[B]], %{{.+}} : i32
# CHECK: %[[ADD:.+]] = emitc.add %[[A]], %[[MUL]] : (i32, i32) -> i32
# CHECK: return %[[ADD]] : i32
other_add(1, 2)


# A plugin also chooses the type of the runtime values.
class TensorValues(TypeOpsPlugin):
    def mlir_type(self, dtype):
        return ir.RankedTensorType.get([], dtype.mlir_type)


class TensorDSL(BaseDSL):
    plugins = PluginSet(type_ops=TensorValues(), decorators=(func.Jit(),))


@TensorDSL.jit
def tensor_value(a: Int32):
    print("TYPES:", Int32.mlir_type, Int32.plugin_mlir_type, a.value.type)


# CHECK: TYPES: i32 tensor<i32> tensor<i32>
tensor_value(1)


# ===----------------------------------------------------------------------===
# ===----               Error Cases                                ====----===
# ===----------------------------------------------------------------------===


class NoTypeOpsDSL(BaseDSL):
    plugins = PluginSet(decorators=(func.Jit(),))


class NoScalarsDSL(NoTypeOpsDSL):
    plugins = PluginSet(type_ops=UpstreamDialectTypeOps(), decorators=(func.Jit(),))


class NoOpsDSL(NoTypeOpsDSL):
    plugins = PluginSet(type_ops=TypeOpsPlugin(), decorators=(func.Jit(),))


# A `PluginSet` on a subclass replaces the parent's: the type ops are gone.
class ReplacedDSL(ArithDSL):
    plugins = PluginSet(decorators=(func.Jit(),))


def add(a: Int32, b: Int32) -> Int32:
    return a + b


@jit
def branch(a: Int32):
    if a > 0:
        return a


@jit
def no_result(a: Int32) -> Int32:
    a + 1


@jit
def raw_integer_to_float(a: Int32):
    Float32(a.value)


@jit
def raw_index(a: Int32):
    a == arith_dialect.constant(T.index(), 1)


@jit
def python_result(a: Int32):
    return 7


@jit
def wrong_result(a: Int32) -> Int64:
    return a


def expect_error(label, fn):
    try:
        fn()
    except DSLUserCodeError as exc:
        print(label, exc.diag_id.name)
    except DSLRuntimeError as exc:
        print(label, type(exc).__name__)
    else:
        raise AssertionError(f"{label}: expected an error")


expect_error("ANNOTATION", lambda: int_ops("2", 3))
expect_error("FAMILY", lambda: family(1))
expect_error("NAN", lambda: int_ops(float("nan"), 3))
expect_error("FLOAT_TO_INT", lambda: int_ops(2.5, 3))
expect_error("VARIADIC", lambda: variadic("1", bias=0.5))
expect_error("VARIADIC_KEYWORD", lambda: variadic(1, bias="0.5"))
expect_error("ABSTRACT", lambda: Integer(1))
expect_error("ARG_RANGE", lambda: int_ops(2**31, 3))
expect_error("LITERAL_RANGE", lambda: Int32(1) + 2**64)
expect_error("NOT_NUMERIC", lambda: Int32("2"))
expect_error("BRANCH", lambda: branch(1))
expect_error("NO_RESULT", lambda: no_result(1))
expect_error("RAW_INTEGER_TO_FLOAT", lambda: raw_integer_to_float(1))
expect_error("RAW_INDEX", lambda: raw_index(1))
expect_error("PYTHON_RESULT", lambda: python_result(1))
expect_error("WRONG_RESULT", lambda: wrong_result(1))
expect_error("OUTSIDE", lambda: Int32.plugin_mlir_type)
expect_error("NO_TYPE_OPS", lambda: NoTypeOpsDSL.jit(add)(2, 3))
expect_error("REPLACED", lambda: ReplacedDSL.jit(add)(2, 3))
expect_error("NO_SCALARS", lambda: NoScalarsDSL.jit(add)(2, 3))
expect_error("NO_OPS", lambda: NoOpsDSL.jit(add)(2, 3))
expect_error("NOT_TYPE_OPS", lambda: PluginSet(type_ops=func.Jit()))
# CHECK: ANNOTATION ARG_ANNOTATION_MISMATCH
# CHECK-NEXT: FAMILY ARG_ANNOTATION_MISMATCH
# CHECK-NEXT: NAN ARG_ANNOTATION_MISMATCH
# CHECK-NEXT: FLOAT_TO_INT ARG_ANNOTATION_MISMATCH
# CHECK-NEXT: VARIADIC ARG_ANNOTATION_MISMATCH
# CHECK-NEXT: VARIADIC_KEYWORD ARG_ANNOTATION_MISMATCH
# CHECK-NEXT: ABSTRACT DSLRuntimeError
# CHECK-NEXT: ARG_RANGE TYPE_INT_LITERAL_OUT_OF_RANGE
# CHECK-NEXT: LITERAL_RANGE TYPE_INT_LITERAL_OUT_OF_RANGE
# CHECK-NEXT: NOT_NUMERIC ARG_NOT_NUMERIC
# CHECK-NEXT: BRANCH PHASE_DYNAMIC_TO_STATIC_BOOL
# CHECK-NEXT: NO_RESULT TYPE_RETURN_MISMATCH
# CHECK-NEXT: RAW_INTEGER_TO_FLOAT TYPE_SIGNLESS_TO_FLOAT
# CHECK-NEXT: RAW_INDEX TYPE_NO_DTYPE
# CHECK-NEXT: PYTHON_RESULT TYPE_RETURN_MISMATCH
# CHECK-NEXT: WRONG_RESULT TYPE_RETURN_MISMATCH
# CHECK-NEXT: OUTSIDE CALL_OUTSIDE_JIT
# CHECK-NEXT: NO_TYPE_OPS DSLRuntimeError
# CHECK-NEXT: REPLACED DSLRuntimeError
# CHECK-NEXT: NO_SCALARS CALL_PLUGIN_REQUIRED
# CHECK-NEXT: NO_OPS DSLRuntimeError
# CHECK-NEXT: NOT_TYPE_OPS DSLRuntimeError
