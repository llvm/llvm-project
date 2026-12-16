# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The scalar types: ``Boolean``, ``Int32``, ``Int64``, ``Float32``, ``Float64``.

A ``Numeric`` holds a Python scalar (a compile-time value that folds) or an
``ir.Value`` (a runtime value). Its operators promote the operands, fold
Python payloads in Python and emit the rest through the ``type_ops`` plugin of
the tracing DSL, which also answers every SSA type: this module imports no
dialect.
"""

import ctypes
import operator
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
        new_cls.ctype = ctype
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
        ctype = ctypes.c_bool if width == 1 else getattr(ctypes, f"c_int{width}")
        new_cls = super().__new__(
            cls, name, bases, attrs, width, mlir_type, is_abstract, ctype=ctype
        )
        new_cls.signed = signed
        return new_cls


# =============================================================================
# Type promotion and the binary operators
# =============================================================================


def _binary_op_type_promote(
    a: "Numeric", b: "Numeric", promote_bool: bool = False
) -> tuple["Numeric", "Numeric"]:
    """Convert two operands to one dtype.

    Two ``Boolean`` become ``Int32`` under ``promote_bool``. An integer beside
    a float becomes the float of the wider operand width. Otherwise the wider
    dtype wins.
    """
    a_type, b_type = a.dtype, b.dtype
    if a_type is Boolean and b_type is Boolean:
        if not promote_bool:
            return a, b
        res_type = Int32
    elif a_type is b_type:
        return a, b
    elif issubclass(a_type, Float) or issubclass(b_type, Float):
        res_type = Float64 if max(a_type.width, b_type.width) > 32 else Float32
    else:
        res_type = a_type if a_type.width > b_type.width else b_type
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
    Python payloads through ``op`` or emit through the type ops."""

    def wrapper(lhs: "Numeric", rhs: Any) -> Any:
        if not isinstance(rhs, (bool, int, float, Numeric)):
            return NotImplemented  # the other class may reflect the operator
        rhs = as_numeric(rhs)
        both_boolean = type(lhs) is Boolean and type(rhs) is Boolean
        lhs, rhs = _binary_op_type_promote(lhs, rhs, promote_bool)
        operand_type = lhs.dtype
        lhs_val, rhs_val = (rhs.value, lhs.value) if flip else (lhs.value, rhs.value)
        if isinstance(lhs_val, ir.Value) or isinstance(rhs_val, ir.Value):
            # A Python payload becomes a constant of the promoted dtype.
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

    :ivar value: A Python scalar (a compile-time value) or an ``ir.Value``
        (a runtime value)
    """

    def __init__(self, value: Any) -> None:
        self.value = value

    def __str__(self) -> str:
        """The Python payload, or ``?`` for a runtime value."""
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
        """The SSA value; a Python payload becomes a constant."""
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
    ``Int32`` (``Int64`` when it does not fit), a ``float`` a ``Float32``."""
    if isinstance(obj, Numeric):
        return obj
    if isinstance(obj, bool):
        return Boolean(obj)
    if isinstance(obj, int):
        if not -(2**63) <= obj < 2**63:
            raise DSLUserCodeError(
                DiagId.TYPE_INT_LITERAL_OUT_OF_RANGE, value=obj, type="Int64"
            )
        return Int32(obj) if -(2**31) <= obj < 2**31 else Int64(obj)
    return Float32(obj)


def _payload(x: Any, ty: type) -> Any:
    """The operand of the constructor of ``ty``: the payload of a ``ty`` or of
    a compile-time scalar, else ``x`` itself (a Python number, a runtime scalar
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
    """An integer. ``signed`` chooses the ops of a runtime value; every dtype
    wider than one bit is signed so far, and so are a Python payload and the
    value passed to compiled code. A Python number truncates toward zero and
    wraps to the width; a runtime scalar converts through the type ops."""

    def __init__(self, x: Any) -> None:
        ty = type(self)
        x = _payload(x, ty)
        if isinstance(x, Float):
            x = _emitter().fptoi(x.value, ty.signed, ty.mlir_type)
        elif isinstance(x, Numeric):
            x = _emitter().int_to_int(x.value, ty, src_signed=type(x).signed)
        elif not isinstance(x, ir.Value):
            half = 1 << (ty.width - 1)
            x = (int(x) + half) % (2 * half) - half
        super().__init__(x)


class Float(Numeric, is_abstract=True):
    """A float. A Python number keeps its precision until it is emitted; a
    runtime scalar converts through the type ops."""

    def __init__(self, x: Any) -> None:
        ty = type(self)
        x = _payload(x, ty)
        if isinstance(x, Float):
            x = _emitter().cvtf(x.value, ty.mlir_type)
        elif isinstance(x, Numeric):
            x = _emitter().itofp(x.value, type(x).signed, ty.mlir_type)
        elif not isinstance(x, ir.Value):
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
# Scalar dtypes
# =============================================================================


class Int32(Integer, width=32, mlir_type=T.i32):
    ...


class Int64(Integer, width=64, mlir_type=T.i64):
    ...


class Float32(Float, width=32, mlir_type=T.f32, ctype=ctypes.c_float):
    ...


class Float64(Float, width=64, mlir_type=T.f64, ctype=ctypes.c_double):
    ...
