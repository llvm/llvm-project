# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The scalar types: ``Boolean``, ``Int32``, ``Int64``, ``Float32``, ``Float64``.

A type is named by its kind and its bit width, as in ``Int32``; one bit is
``Boolean``.

A ``Numeric`` holds a Python value, known while tracing, or a runtime value,
an ``ir.Value``. Its operators promote the operands, fold Python values in
Python and emit the rest through the ``type_ops`` plugin of the tracing DSL,
which also answers every SSA type: this module imports no dialect.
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
    def mlir_type(cls) -> ir.Type:
        """The MLIR type the class declares: ``i32`` for ``Int32`` in every DSL.
        Needs an ``ir.Context``."""
        return cls._mlir_type()

    @property
    def plugin_mlir_type(cls) -> ir.Type:
        """The type of a runtime value in the IR, which the ``type_ops`` plugin
        of the tracing DSL chooses: ``mlir_type``, or say ``tensor<i32>``."""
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


def _dtype_of(mlir_type: ir.Type) -> type["Numeric"] | None:
    """The dtype whose runtime values have the type ``mlir_type``."""
    for dtype in (*Integer.__subclasses__(), *Float.__subclasses__()):
        if dtype.plugin_mlir_type == mlir_type:
            return dtype
    return None


def _is_operand(x: Any) -> bool:
    """Whether an operator of ``Numeric`` takes ``x``. ``as_numeric`` reports a
    scalar ``ir.Value`` that has no dtype, such as an ``index``."""
    if isinstance(x, ir.Value):
        scalars = (ir.IntegerType, ir.FloatType, ir.IndexType)
        return isinstance(x.type, scalars) or _dtype_of(x.type) is not None
    return isinstance(x, (bool, int, float, Numeric))


def _binary_op(
    name: str, *, compare: bool = False, flip: bool = False
) -> Callable[..., Any]:
    """The method of ``Numeric`` for the Python operator ``operator.<name>``:
    promote the operands, then fold two Python values or emit through the type
    ops. ``compare`` returns a ``Boolean``; ``flip`` swaps the operands."""
    fold = getattr(operator, name)

    def method(lhs: "Numeric", rhs: Any) -> Any:
        if not _is_operand(rhs):
            return NotImplemented  # the other class may reflect the operator
        # Two Boolean give a Boolean; `Boolean(x) + True` gives an Int32.
        both_boolean = type(lhs) is Boolean and type(rhs) is Boolean
        rhs = as_numeric(rhs)
        lhs, rhs = _binary_op_type_promote(lhs, rhs, promote_bool=not compare)
        operand_type = lhs.dtype
        lhs_val, rhs_val = (rhs.value, lhs.value) if flip else (lhs.value, rhs.value)
        if isinstance(lhs_val, ir.Value) or isinstance(rhs_val, ir.Value):
            # A Python value becomes a constant of the promoted dtype.
            emitter = _emitter()
            operands = [emitter.const(v, operand_type) for v in (lhs_val, rhs_val)]
            signed = getattr(operand_type, "signed", None)
            if compare:
                res_val = emitter.cmp(name, *operands, signed=signed)
            else:
                res_val = emitter.binary(name, *operands, signed=signed)
        else:
            res_val = fold(lhs_val, rhs_val)
        if compare:
            return Boolean(res_val)
        res = operand_type(res_val)
        return res.to(Boolean) if both_boolean else res

    return method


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

    __add__ = __radd__ = _binary_op("add")
    __sub__ = _binary_op("sub")
    __rsub__ = _binary_op("sub", flip=True)
    __mul__ = __rmul__ = _binary_op("mul")

    __eq__ = _binary_op("eq", compare=True)
    __ne__ = _binary_op("ne", compare=True)
    __lt__ = _binary_op("lt", compare=True)
    __le__ = _binary_op("le", compare=True)
    __gt__ = _binary_op("gt", compare=True)
    __ge__ = _binary_op("ge", compare=True)


def as_numeric(obj: Any) -> Numeric:
    """Wrap a Python literal: a ``bool`` is a ``Boolean``, an ``int`` an
    ``Int32`` (``Int64`` when it does not fit), a ``float`` a ``Float32``. An
    ``ir.Value`` gets the dtype of its type."""
    if isinstance(obj, Numeric):
        return obj
    if isinstance(obj, ir.Value):
        dtype = _dtype_of(obj.type)
        if dtype is None:
            raise DSLUserCodeError(DiagId.TYPE_NO_DTYPE, mlir_type=obj.type)
        return dtype(obj)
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
    """The operand of the constructor of ``ty``: a Python number, an
    ``ir.Value`` of the type of ``ty``, or a runtime value of another dtype."""
    if isinstance(x, ir.Value) and x.type != ty.plugin_mlir_type:
        x = as_numeric(x)
        if issubclass(ty, Float) and isinstance(x, Integer):
            raise DSLUserCodeError(DiagId.TYPE_SIGNLESS_TO_FLOAT, type=ty.__name__)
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
    wider than one bit is signed so far, and so are a Python value and the
    value passed to compiled code. A Python number truncates toward zero and
    wraps to the width; a runtime value converts through the type ops."""

    def __init__(self, x: Any) -> None:
        ty = type(self)
        x = _payload(x, ty)
        if isinstance(x, Float):
            x = _emitter().fptoi(x.value, ty.signed, ty.plugin_mlir_type)
        elif isinstance(x, Numeric):
            x = _emitter().int_to_int(x.value, ty, src_signed=type(x).signed)
        elif not isinstance(x, ir.Value):
            half = 1 << (ty.width - 1)
            x = (int(x) + half) % (2 * half) - half
        super().__init__(x)


class Float(Numeric, is_abstract=True):
    """A float. A Python number keeps its precision until it is emitted; a
    runtime value converts through the type ops."""

    def __init__(self, x: Any) -> None:
        ty = type(self)
        x = _payload(x, ty)
        if isinstance(x, Float):
            x = _emitter().cvtf(x.value, ty.plugin_mlir_type)
        elif isinstance(x, Numeric):
            x = _emitter().itofp(x.value, type(x).signed, ty.plugin_mlir_type)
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


class Int32(Integer, width=32, mlir_type=T.i32): ...


class Int64(Integer, width=64, mlir_type=T.i64): ...


class Float32(Float, width=32, mlir_type=T.f32, ctype=ctypes.c_float): ...


class Float64(Float, width=64, mlir_type=T.f64, ctype=ctypes.c_double): ...
