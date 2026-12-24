# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Diagnostics for function authoring and tracing."""

from enum import Enum


class DiagId(Enum):
    ARG_ANNOTATION_MISMATCH = "Argument `{arg_name}` must be {expected}, got {got}"
    ARG_NOT_NUMERIC = "`{arg_name}` expects a number, got a `{arg_type}`"
    CALL_NOT_CALLABLE = "{decorator} requires a Python function, got {got}"
    CALL_ARGUMENTS = "{function_name}: {detail}"
    CALL_OUTSIDE_JIT = "{api} needs a function decorated with {decorator}"
    CALL_PLUGIN_REQUIRED = "{name} needs {plugin}. {fix}"
    PHASE_DYNAMIC_TO_STATIC_BOOL = (
        "A runtime value is used where plain Python needs a true/false answer"
    )
    SCOPE_UNBOUND_NAME_IN_TRACE = "{function_name}: unbound name {var}"
    TYPE_IMPLICIT_PROMOTION_UNSUPPORTED = (
        "`{lhs}` and `{rhs}` have no common type: convert one explicitly"
    )
    TYPE_INT_LITERAL_OUT_OF_RANGE = (
        "The Python integer {value} does not fit in `{type}`"
    )
    TYPE_NO_CTYPE = "`{type}` has no C type: compiled code cannot take or return it"
    TYPE_NO_DTYPE = "No DSL type has values of the MLIR type `{mlir_type}`"
    TYPE_RETURN_MISMATCH = "A traced function returns one DSL scalar or None, got {got}"
    TYPE_SIGNLESS_TO_FLOAT = (
        "`{type}` does not know the sign of an integer `ir.Value`: give it an "
        "integer DSL type first, such as `Int32(value)`"
    )
