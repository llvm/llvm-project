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
from ....dialects import arith


def _is_float_value(v: ir.Value) -> bool:
    return isinstance(v.type, ir.FloatType)


def _is_unsigned(signed: bool | None, int_type: ir.Type) -> bool:
    return signed is False or int_type.width == 1


def const(value: Any, ty: Any) -> ir.Value:
    """``arith.constant`` of a Python scalar in the dtype ``ty``; an
    ``ir.Value`` passes through."""
    if isinstance(value, ir.Value):
        return value
    mlir_type = ty.mlir_type
    if isinstance(mlir_type, ir.FloatType):
        return arith.constant(mlir_type, float(value))
    return arith.constant(mlir_type, int(value))


def add(lhs: ir.Value, rhs: ir.Value, *, signed: bool | None = None) -> ir.Value:
    if _is_float_value(lhs):
        return arith.addf(lhs, rhs)
    return arith.addi(lhs, rhs)


def sub(lhs: ir.Value, rhs: ir.Value, *, signed: bool | None = None) -> ir.Value:
    if _is_float_value(lhs):
        return arith.subf(lhs, rhs)
    return arith.subi(lhs, rhs)


def mul(lhs: ir.Value, rhs: ir.Value, *, signed: bool | None = None) -> ir.Value:
    if _is_float_value(lhs):
        return arith.mulf(lhs, rhs)
    return arith.muli(lhs, rhs)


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
    fpred, spred, upred = _CMP_PREDICATES[pred]
    if _is_float_value(lhs):
        return arith.cmpf(fpred, lhs, rhs)
    return arith.cmpi(upred if _is_unsigned(signed, lhs.type) else spred, lhs, rhs)


def cvtf(src: ir.Value, res_elem_type: ir.Type) -> ir.Value:
    """Convert a float to a float type of another width."""
    if res_elem_type.width > src.type.width:
        return arith.extf(res_elem_type, src)
    return arith.truncf(res_elem_type, src)


def fptoi(src: ir.Value, signed: bool | None, res_elem_type: ir.Type) -> ir.Value:
    """Convert a float to an integer type of the signedness ``signed``."""
    if _is_unsigned(signed, res_elem_type):
        return arith.fptoui(res_elem_type, src)
    return arith.fptosi(res_elem_type, src)


def itofp(src: ir.Value, signed: bool | None, res_elem_type: ir.Type) -> ir.Value:
    """Convert an integer of the signedness ``signed`` to a float type."""
    if _is_unsigned(signed, src.type):
        return arith.uitofp(res_elem_type, src)
    return arith.sitofp(res_elem_type, src)


def int_to_int(
    a: ir.Value, dst_elem_type: Any, *, src_signed: bool | None = None
) -> ir.Value:
    """Convert an integer of the signedness ``src_signed`` to the integer
    dtype ``dst_elem_type``."""
    dst_mlir_type = dst_elem_type.mlir_type
    if dst_elem_type.width == a.type.width:
        return a
    if dst_elem_type.width < a.type.width:
        return arith.trunci(dst_mlir_type, a)
    if _is_unsigned(src_signed, a.type):
        return arith.extui(dst_mlir_type, a)
    return arith.extsi(dst_mlir_type, a)
