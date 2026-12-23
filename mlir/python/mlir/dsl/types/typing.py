# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The scalar types: ``Boolean``, ``Int8``, ``Uint32``, ``Float16``, ...

A ``Numeric`` holds a Python value, known while tracing, or a runtime value,
an ``ir.Value``. Its operators promote the operands, fold Python values in
Python and emit the rest through the ``type_ops`` plugin of the tracing DSL,
which also answers every SSA type: this module imports no dialect.
"""

import ctypes
import math
import operator
import struct
from collections.abc import Callable
from typing import Any

from ... import ir
from ...extras import types as T
from ..core.common import DSLRuntimeError, DSLUserCodeError
from ..core.diagnostics import DiagId
from ..core.mlir_op import current_emitter as _emitter

# =============================================================================
# Metaclasses
# =============================================================================


class DslType(type):
    """Metaclass of the DSL types; ``is_abstract`` marks a family, not a dtype."""

    def __new__(
        cls, name: str, bases: tuple, attrs: dict, is_abstract: bool = False
    ) -> Any:
        new_cls = super().__new__(cls, name, bases, attrs)
        new_cls.is_abstract = is_abstract
        return new_cls

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls.is_abstract:
            raise DSLRuntimeError(
                f"`{cls.__name__}` is a family of types: use one of its types"
            )
        return super().__call__(*args, **kwargs)


class NumericMeta(DslType):
    """Metaclass of the scalar types: the bit width, the MLIR type and the
    ``ctypes`` type a value crosses into compiled code as."""

    def __new__(
        cls,
        name: str,
        bases: tuple,
        attrs: dict,
        width: int = 8,
        mlir_type: Callable[[], ir.Type] | None = None,
        is_abstract: bool = False,
        ctype: type | None = None,
    ) -> Any:
        new_cls = super().__new__(cls, name, bases, attrs, is_abstract=is_abstract)
        new_cls.width = width
        new_cls._ctype = ctype
        new_cls._mlir_type = staticmethod(mlir_type) if mlir_type else None
        return new_cls

    @property
    def scalar_mlir_type(cls) -> ir.Type:
        """The builtin MLIR type (``i32``, ``f32``); needs an ``ir.Context``."""
        return cls._mlir_type()

    @property
    def mlir_type(cls) -> ir.Type:
        """The SSA type under the ``type_ops`` plugin of the tracing DSL."""
        return _emitter().mlir_type(cls)

    @property
    def ctype(cls) -> type:
        """The ``ctypes`` type; an error for a dtype without one."""
        if cls._ctype is None:
            raise DSLUserCodeError(DiagId.TYPE_NO_CTYPE, type=cls.__name__)
        return cls._ctype


class IntegerMeta(NumericMeta):
    """Metaclass of the integer types: the signedness."""

    def __new__(
        cls,
        name: str,
        bases: tuple,
        attrs: dict,
        width: int = 32,
        signed: bool = True,
        mlir_type: Callable[[], ir.Type] | None = None,
        is_abstract: bool = False,
    ) -> Any:
        ctype = (
            ctypes.c_bool
            if width == 1
            else getattr(ctypes, f"c_{'' if signed else 'u'}int{width}", None)
        )
        new_cls = super().__new__(
            cls, name, bases, attrs, width, mlir_type, is_abstract, ctype=ctype
        )
        new_cls.signed = signed
        return new_cls


# =============================================================================
# Type promotion and the binary operators
# =============================================================================


def _common_dtype(a: type["Numeric"], b: type["Numeric"]) -> type["Numeric"]:
    """The dtype two operands of different dtypes convert to.

    Two integers: the wider one, or the unsigned one at equal width. With a
    float: the wider operand if it is a float of 16 bits or more, else the IEEE
    float of that width, an error if there is none. Two other floats of one
    width have no common dtype.
    """
    wide, narrow = (a, b) if a.width >= b.width else (b, a)
    wide_is_float, narrow_is_float = issubclass(wide, Float), issubclass(narrow, Float)
    if not wide_is_float and not narrow_is_float:
        same_width = wide.width == narrow.width
        return narrow if same_width and wide.signed else wide
    if wide_is_float and wide.width > narrow.width and wide.width >= 16:
        return wide
    ieee = {16: Float16, 32: Float32, 64: Float64}.get(wide.width)
    both_floats = wide_is_float and narrow_is_float
    if ieee is None or (both_floats and ieee not in (wide, narrow)):
        raise DSLUserCodeError(
            DiagId.TYPE_IMPLICIT_PROMOTION_UNSUPPORTED,
            lhs=a.__name__,
            rhs=b.__name__,
        )
    return ieee


def _binary_op_type_promote(
    a: "Numeric", b: "Numeric", promote_bool: bool = False
) -> tuple["Numeric", "Numeric"]:
    """Convert two operands to one dtype. Two ``Boolean`` become ``Int32``
    under ``promote_bool``."""
    a_type, b_type = a.dtype, b.dtype
    if a_type is Boolean and b_type is Boolean:
        if not promote_bool:
            return a, b
        res_type = Int32
    elif a_type is b_type:
        return a, b
    else:
        res_type = _common_dtype(a_type, b_type)
    return a.to(res_type), b.to(res_type)


# Python operator -> the emitter hook, resolved per call.
_OPERATOR_EMITTERS: dict = {
    operator.add: lambda *a, **k: _emitter().add(*a, **k),
    operator.sub: lambda *a, **k: _emitter().sub(*a, **k),
    operator.mul: lambda *a, **k: _emitter().mul(*a, **k),
    operator.lt: lambda *a, **k: _emitter().cmp("lt", *a, **k),
    operator.le: lambda *a, **k: _emitter().cmp("le", *a, **k),
    operator.gt: lambda *a, **k: _emitter().cmp("gt", *a, **k),
    operator.ge: lambda *a, **k: _emitter().cmp("ge", *a, **k),
    operator.eq: lambda *a, **k: _emitter().cmp("eq", *a, **k),
    operator.ne: lambda *a, **k: _emitter().cmp("ne", *a, **k),
}

_COMPARISON_OPS = (
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
    operator.eq,
    operator.ne,
)


def _binary_op(
    op: Callable[..., Any], promote_bool: bool = False, flip: bool = False
) -> Callable[..., Any]:
    """A binary operator of ``Numeric``: promote the operands, then fold two
    Python values through ``op`` or emit through the type ops."""

    def wrapper(lhs: "Numeric", rhs: Any) -> Any:
        if not isinstance(rhs, (bool, int, float, Numeric)):
            return NotImplemented  # the other class may reflect the operator
        rhs = as_numeric(rhs)
        both_boolean = type(lhs) is Boolean and type(rhs) is Boolean
        lhs, rhs = _binary_op_type_promote(lhs, rhs, promote_bool)
        operand_type = lhs.dtype
        lhs_val, rhs_val = (rhs.value, lhs.value) if flip else (lhs.value, rhs.value)
        if isinstance(lhs_val, ir.Value) or isinstance(rhs_val, ir.Value):
            # A Python value becomes a constant of the promoted dtype.
            lhs_val = _emitter().const(lhs_val, operand_type)
            rhs_val = _emitter().const(rhs_val, operand_type)
            signed = getattr(operand_type, "signed", None)
            res_val = _OPERATOR_EMITTERS[op](lhs_val, rhs_val, signed=signed)
        else:
            res_val = op(lhs_val, rhs_val)
        if op in _COMPARISON_OPS:
            return Boolean(res_val)
        res = operand_type(res_val)
        return res.to(Boolean) if both_boolean else res

    return wrapper


# =============================================================================
# Numeric
# =============================================================================


class Numeric(metaclass=NumericMeta, is_abstract=True):
    """Base of the scalar types.

    :ivar value: A Python value or a runtime value (an ``ir.Value``)
    """

    def __init__(self, value: Any) -> None:
        self.value = value

    def __str__(self) -> str:
        """The Python value, or ``?`` for a runtime value."""
        return "?" if isinstance(self.value, ir.Value) else str(self.value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self})"

    @property
    def dtype(self) -> type["Numeric"]:
        return type(self)

    def to(self, dtype: type["Numeric"]) -> "Numeric":
        """Convert to another scalar type."""
        return self if dtype is type(self) else dtype(self)

    def ir_value(self) -> ir.Value:
        """The SSA value; a Python value becomes a constant."""
        if isinstance(self.value, ir.Value):
            return self.value
        return _emitter().const(self.value, type(self))

    def __bool__(self) -> bool:
        if isinstance(self.value, ir.Value):
            raise DSLUserCodeError(DiagId.PHASE_DYNAMIC_TO_STATIC_BOOL)
        return bool(self.value)

    def __add__(self, other: Any) -> "Numeric":
        return _binary_op(operator.add, promote_bool=True)(self, other)

    def __radd__(self, other: Any) -> "Numeric":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Numeric":
        return _binary_op(operator.sub, promote_bool=True)(self, other)

    def __rsub__(self, other: Any) -> "Numeric":
        return _binary_op(operator.sub, promote_bool=True, flip=True)(self, other)

    def __mul__(self, other: Any) -> "Numeric":
        return _binary_op(operator.mul, promote_bool=True)(self, other)

    def __rmul__(self, other: Any) -> "Numeric":
        return self.__mul__(other)

    def __eq__(self, other: Any) -> "Boolean":  # type: ignore[override]
        return _binary_op(operator.eq)(self, other)

    def __ne__(self, other: Any) -> "Boolean":  # type: ignore[override]
        return _binary_op(operator.ne)(self, other)

    def __lt__(self, other: Any) -> "Boolean":
        return _binary_op(operator.lt)(self, other)

    def __le__(self, other: Any) -> "Boolean":
        return _binary_op(operator.le)(self, other)

    def __gt__(self, other: Any) -> "Boolean":
        return _binary_op(operator.gt)(self, other)

    def __ge__(self, other: Any) -> "Boolean":
        return _binary_op(operator.ge)(self, other)


def as_numeric(obj: Any) -> Numeric:
    """Wrap a Python literal: a ``bool`` is a ``Boolean``, an ``int`` an
    ``Int32`` (``Int64`` when it does not fit, 64 unsigned bits wrap), a
    ``float`` a ``Float32``."""
    if isinstance(obj, Numeric):
        return obj
    if isinstance(obj, bool):
        return Boolean(obj)
    if isinstance(obj, int):
        if not -(2**63) <= obj < 2**64:
            raise DSLUserCodeError(
                DiagId.TYPE_INT_LITERAL_OUT_OF_RANGE, value=obj, type="Int64"
            )
        return Int32(obj) if -(2**31) <= obj < 2**31 else Int64(obj)
    return Float32(obj)


def _payload(x: Any, ty: type) -> Any:
    """The operand of the constructor of ``ty``: what a ``ty`` or a scalar with
    a Python value holds, else ``x`` itself (a Python number, a runtime value
    of another dtype, or an ``ir.Value`` already of the type of ``ty``)."""
    if isinstance(x, Numeric) and (type(x) is ty or not isinstance(x.value, ir.Value)):
        return x.value
    if not isinstance(x, (bool, int, float, ir.Value, Numeric)):
        raise DSLUserCodeError(
            DiagId.ARG_NOT_NUMERIC,
            arg_name=f"{ty.__name__}(...)",
            arg_type=type(x).__name__,
        )
    return x


# =============================================================================
# Integer / Float / Boolean
# =============================================================================


class Integer(Numeric, metaclass=IntegerMeta, is_abstract=True):
    """An integer. ``signed`` chooses the ops of a runtime value and the range
    of a Python value; one bit is always 0 or 1. A Python number truncates
    toward zero and wraps to the range; a runtime value converts through the
    type ops."""

    def __init__(self, x: Any) -> None:
        ty = type(self)
        # Without a C type there is no cast: an integer keeps its Python value.
        kept = isinstance(x, Integer) and ty._ctype is None
        x = _payload(x, ty)
        if isinstance(x, Float):
            x = _emitter().fptoi(x.value, ty.signed, ty.mlir_type)
        elif isinstance(x, Numeric):
            x = _emitter().int_to_int(x.value, ty, src_signed=type(x).signed)
        elif not isinstance(x, ir.Value):
            # TODO: warn when the value does not fit the range.
            x = int(x)
            if not kept:
                x %= 1 << ty.width
                if ty.signed and ty.width > 1 and x >> (ty.width - 1):
                    x -= 1 << ty.width
        super().__init__(x)


class Float(Numeric, is_abstract=True):
    """A float. A Python number keeps its precision until it is emitted; a
    runtime value converts through the type ops."""

    def __init__(self, x: Any) -> None:
        ty = type(self)
        x = _payload(x, ty)
        if isinstance(x, Float):
            x = _emitter().cvtf(x.value, ty.mlir_type)
        elif isinstance(x, Numeric):
            x = _emitter().itofp(x.value, type(x).signed, ty.mlir_type)
        elif not isinstance(x, ir.Value):
            # TODO: warn when the value overflows or underflows the dtype.
            x = float(x)
        super().__init__(x)


class Boolean(Integer, width=1, signed=False, mlir_type=T.bool):
    """A truth value, unsigned (true is 1): a number is true when it is not
    zero."""

    def __init__(self, a: Any) -> None:
        a = _payload(a, Boolean)
        if isinstance(a, Numeric):
            zero = _emitter().const(0, type(a))
            signed = getattr(type(a), "signed", None)
            a = _emitter().cmp("ne", a.value, zero, signed=signed)
        elif not isinstance(a, ir.Value):
            a = bool(a)
        Numeric.__init__(self, a)


# =============================================================================
# 16-bit floats at the boundary
# =============================================================================


class _CFloat16(ctypes.Structure):
    """The IEEE half that ``ctypes`` lacks; a value too large is infinity."""

    _fields_ = [("bits", ctypes.c_uint16)]

    def __init__(self, value: float = 0.0) -> None:
        if math.isnan(value):  # `struct` drops the payload
            (bits,) = struct.unpack("=Q", struct.pack("=d", value))
            bits = bits >> 48 & 0x8000 | 0x7C00 | (bits >> 42 & 0x3FF or 1)
        else:
            try:
                raw = struct.pack("=e", value)
            except OverflowError:
                raw = struct.pack("=e", math.copysign(math.inf, value))
            (bits,) = struct.unpack("=H", raw)
        super().__init__(bits)

    @property
    def value(self) -> float:
        return struct.unpack("=e", struct.pack("=H", self.bits))[0]


class _CBFloat16(ctypes.Structure):
    """The bfloat16 that ``ctypes`` lacks: the upper half of a ``c_float``."""

    _fields_ = [("bits", ctypes.c_uint16)]

    def __init__(self, value: float = 0.0) -> None:
        bits = ctypes.c_uint32.from_buffer(ctypes.c_float(value)).value
        super().__init__(bits >> 16)

    @property
    def value(self) -> float:
        return ctypes.c_float.from_buffer(ctypes.c_uint32(self.bits << 16)).value


# =============================================================================
# Scalar dtypes
# =============================================================================


class Int2(Integer, width=2, mlir_type=lambda: T.i(2)): ...


class Int4(Integer, width=4, mlir_type=lambda: T.i(4)): ...


class Int8(Integer, width=8, mlir_type=T.i8): ...


class Int16(Integer, width=16, mlir_type=T.i16): ...


class Int32(Integer, width=32, mlir_type=T.i32): ...


class Int64(Integer, width=64, mlir_type=T.i64): ...


class Int128(Integer, width=128, mlir_type=lambda: T.i(128)): ...


class Uint8(Integer, width=8, signed=False, mlir_type=T.i8): ...


class Uint16(Integer, width=16, signed=False, mlir_type=T.i16): ...


class Uint32(Integer, width=32, signed=False, mlir_type=T.i32): ...


class Uint64(Integer, width=64, signed=False, mlir_type=T.i64): ...


class Uint128(Integer, width=128, signed=False, mlir_type=lambda: T.i(128)): ...


class Float16(Float, width=16, mlir_type=T.f16, ctype=_CFloat16): ...


class BFloat16(Float, width=16, mlir_type=T.bf16, ctype=_CBFloat16): ...


class TFloat32(Float, width=32, mlir_type=T.tf32, ctype=ctypes.c_float): ...


class Float32(Float, width=32, mlir_type=T.f32, ctype=ctypes.c_float): ...


class Float64(Float, width=64, mlir_type=T.f64, ctype=ctypes.c_double): ...


# The narrow formats: an operator never converts to one, only `Float8E5M2(x)`.


class Float8E5M2(Float, width=8, mlir_type=T.f8E5M2): ...


class Float8E4M3(Float, width=8, mlir_type=T.f8E4M3): ...


class Float8E4M3FN(Float, width=8, mlir_type=T.f8E4M3FN): ...


class Float8E4M3B11FNUZ(Float, width=8, mlir_type=T.f8E4M3B11FNUZ): ...


class Float8E3M4(Float, width=8, mlir_type=T.f8E3M4): ...


class Float8E8M0FNU(Float, width=8, mlir_type=T.f8E8M0FNU): ...


class Float8E5M3FNU(Float, width=8, mlir_type=T.f8E5M3FNU): ...


class Float8E5M2FNUZ(Float, width=8, mlir_type=ir.Float8E5M2FNUZType.get): ...


class Float8E4M3FNUZ(Float, width=8, mlir_type=ir.Float8E4M3FNUZType.get): ...


class Float6E2M3FN(Float, width=6, mlir_type=T.f6E2M3FN): ...


class Float6E3M2FN(Float, width=6, mlir_type=T.f6E3M2FN): ...


class Float4E2M1FN(Float, width=4, mlir_type=T.f4E2M1FN): ...
