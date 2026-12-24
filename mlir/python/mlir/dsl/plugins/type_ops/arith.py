# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The ``arith`` dialect: the ops behind the scalar types.

The functions take ``ir.Value`` operands of one type, since type promotion
runs in ``types/typing.py`` before the call, and return the ``ir.Value`` of
the op they emit. Values carry no signedness, so the caller passes that of
the dtype as ``signed``; ``None`` (a float, or unknown) reads as signed.
``i1`` is unsigned whatever ``signed`` says: arith reads its 1 as -1.
"""

from typing import Any

from .... import ir
from ....dialects import arith, builtin
from ....extras import types as T


def _is_float_value(v: ir.Value) -> bool:
    return isinstance(v.type, ir.FloatType)


def _is_unsigned(signed: bool | None, int_type: ir.Type) -> bool:
    return signed is False or int_type.width == 1


def const(value: Any, ty: Any) -> ir.Value:
    """``arith.constant`` of a Python scalar in the dtype ``ty``; an
    ``ir.Value`` passes through."""
    if isinstance(value, ir.Value):
        return value
    mlir_type = ty.plugin_mlir_type
    if isinstance(mlir_type, ir.FloatType):
        return arith.constant(mlir_type, float(value))
    value = int(value)
    if value >= 1 << (ty.width - 1):  # the bindings read 64 bits as signed
        value -= 1 << ty.width
    return arith.constant(mlir_type, value)


# Operator name -> (float, signed integer, unsigned integer) op.
_BINARY_OPS = {
    "add": (arith.addf, arith.addi, arith.addi),
    "sub": (arith.subf, arith.subi, arith.subi),
    "mul": (arith.mulf, arith.muli, arith.muli),
}


def _select(row: tuple, lhs: ir.Value, signed: bool | None) -> Any:
    """The entry of a table row for the type of ``lhs``."""
    if _is_float_value(lhs):
        return row[0]
    return row[2] if _is_unsigned(signed, lhs.type) else row[1]


def binary(
    op: str, lhs: ir.Value, rhs: ir.Value, *, signed: bool | None = None
) -> ir.Value:
    """The arithmetic operator ``op``, a key of ``_BINARY_OPS``."""
    return _select(_BINARY_OPS[op], lhs, signed)(lhs, rhs)


# Predicate name -> (cmpf, signed cmpi, unsigned cmpi). Float comparisons are
# ordered except `ne`: NaN != NaN is true in Python.
_CMP_PREDICATES = {
    "lt": (arith.CmpFPredicate.OLT, arith.CmpIPredicate.slt, arith.CmpIPredicate.ult),
    "le": (arith.CmpFPredicate.OLE, arith.CmpIPredicate.sle, arith.CmpIPredicate.ule),
    "gt": (arith.CmpFPredicate.OGT, arith.CmpIPredicate.sgt, arith.CmpIPredicate.ugt),
    "ge": (arith.CmpFPredicate.OGE, arith.CmpIPredicate.sge, arith.CmpIPredicate.uge),
    "eq": (arith.CmpFPredicate.OEQ, arith.CmpIPredicate.eq, arith.CmpIPredicate.eq),
    "ne": (arith.CmpFPredicate.UNE, arith.CmpIPredicate.ne, arith.CmpIPredicate.ne),
}


def cmp(
    pred: str, lhs: ir.Value, rhs: ir.Value, *, signed: bool | None = None
) -> ir.Value:
    """Compare two values into ``i1``; ``pred`` is a key of ``_CMP_PREDICATES``."""
    compare = arith.cmpf if _is_float_value(lhs) else arith.cmpi
    return compare(_select(_CMP_PREDICATES[pred], lhs, signed), lhs, rhs)


def cvtf(src: ir.Value, res_elem_type: ir.Type) -> ir.Value:
    """Convert a float to another float type."""
    if res_elem_type == src.type:
        return src
    # A tf32 is the f32 of the same bits: LLVM has no such type.
    if src.type == T.tf32():
        bits = builtin.unrealized_conversion_cast([T.i32()], [src])
        return cvtf(arith.bitcast(T.f32(), bits), res_elem_type)
    if res_elem_type == T.tf32():
        bits = arith.bitcast(T.i32(), cvtf(src, T.f32()))
        return builtin.unrealized_conversion_cast([res_elem_type], [bits])
    if res_elem_type.width > src.type.width:
        return arith.extf(res_elem_type, src)
    if res_elem_type.width == src.type.width:
        src = arith.extf(T.f32(), src)  # truncf only narrows
    # f8E8M0FNU has no mantissa: a scale rounds up.
    upward = arith.RoundingMode.upward if res_elem_type == T.f8E8M0FNU() else None
    return arith.truncf(res_elem_type, src, roundingmode=upward)


def fptoi(src: ir.Value, signed: bool | None, res_elem_type: ir.Type) -> ir.Value:
    """Convert a float to an integer type of the signedness ``signed``."""
    if src.type in (T.bf16(), T.tf32()):
        src = cvtf(src, T.f32())
    if _is_unsigned(signed, res_elem_type):
        return arith.fptoui(res_elem_type, src)
    return arith.fptosi(res_elem_type, src)


def itofp(src: ir.Value, signed: bool | None, res_elem_type: ir.Type) -> ir.Value:
    """Convert an integer of the signedness ``signed`` to a float type."""
    if res_elem_type in (T.bf16(), T.tf32()):
        return cvtf(itofp(src, signed, T.f32()), res_elem_type)
    if _is_unsigned(signed, src.type):
        return arith.uitofp(res_elem_type, src)
    return arith.sitofp(res_elem_type, src)


def int_to_int(
    a: ir.Value, dst_elem_type: Any, *, src_signed: bool | None = None
) -> ir.Value:
    """Convert an integer of the signedness ``src_signed`` to the integer
    dtype ``dst_elem_type``. Only signed to signed extends the sign."""
    dst_mlir_type = dst_elem_type.plugin_mlir_type
    if dst_elem_type.width == a.type.width:
        return a
    if dst_elem_type.width < a.type.width:
        return arith.trunci(dst_mlir_type, a)
    if _is_unsigned(src_signed, a.type) or not dst_elem_type.signed:
        return arith.extui(dst_mlir_type, a)
    return arith.extsi(dst_mlir_type, a)
