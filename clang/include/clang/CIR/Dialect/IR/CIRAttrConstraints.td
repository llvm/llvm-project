//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the CIR dialect attributes constraints.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRATTRCONSTRAINTS_TD
#define CLANG_CIR_DIALECT_IR_CIRATTRCONSTRAINTS_TD

include "mlir/IR/CommonAttrConstraints.td"

class CIR_IsAttrPred<code attr> : CPred<"::mlir::isa<" # attr # ">($_self)">;

class CIR_AttrConstraint<code attr, string summary = "">
    : Attr<CIR_IsAttrPred<attr>, summary>;

//===----------------------------------------------------------------------===//
// IntAttr constraints
//===----------------------------------------------------------------------===//

def CIR_AnyIntAttr : CIR_AttrConstraint<"::cir::IntAttr", "integer attribute">;

def CIR_AnySIntAttr : Attr<And<[
  CIR_IsAttrPred<"::cir::IntAttr">,
  CPred<"::mlir::cast<::cir::IntAttr>($_self).isSigned()">
]>, "signed integer attribute">;

//===----------------------------------------------------------------------===//
// FPAttr constraints
//===----------------------------------------------------------------------===//

def CIR_AnyFPAttr : CIR_AttrConstraint<"::cir::FPAttr",
  "floating-point attribute">;

def CIR_AnyIntOrFloatAttr : AnyAttrOf<[CIR_AnyIntAttr, CIR_AnyFPAttr],
    "integer or floating point type"> {
  string cppType = "::mlir::TypedAttr";
}

//===----------------------------------------------------------------------===//
// Exceptions constraints
//===----------------------------------------------------------------------===//

def CIR_AnyCatchAllAttr
    : CIR_AttrConstraint<"::cir::CatchAllAttr", "catch all attribute">;

def CIR_AnyUnwindAttr
    : CIR_AttrConstraint<"::cir::UnwindAttr", "unwind attribute">;

def CIR_AnyEhFilterAttr
    : CIR_AttrConstraint<"::cir::EhFilterAttr", "eh filter attribute">;

def CIR_AnyEhUnexpectedAttr
    : CIR_AttrConstraint<"::cir::EhUnexpectedAttr", "eh unexpected attribute">;

//===----------------------------------------------------------------------===//
// GlobalViewAttr constraints
//===----------------------------------------------------------------------===//

def CIR_AnyGlobalViewAttr
    : CIR_AttrConstraint<"::cir::GlobalViewAttr", "GlobalView attribute">;

def CIR_AnyGlobalOffsetAttr
    : CIR_AttrConstraint<"::cir::GlobalOffsetAttr", "GlobalOffset attribute">;

def CIR_AnyIntOrGlobalAddressAttr
    : AnyAttrOf<[CIR_AnyIntAttr, CIR_AnyGlobalViewAttr,
                 CIR_AnyGlobalOffsetAttr],
                "integer, global view or global offset attribute"> {
  string cppType = "::mlir::TypedAttr";
}

def CIR_TryHandlerAttr
    : AnyAttrOf<[CIR_AnyGlobalViewAttr, CIR_AnyCatchAllAttr, CIR_AnyUnwindAttr,
                 CIR_AnyEhFilterAttr, CIR_AnyEhUnexpectedAttr],
                "catch all, unwind, eh filter, eh unexpected or global view "
                "attribute"> {
  string cppType = "::mlir::TypedAttr";
}

//===----------------------------------------------------------------------===//
// ArrayAttr constraints
//===----------------------------------------------------------------------===//

class CIR_TypedArrayAttrBase<Attr element, string summary>
    : TypedArrayAttrBase<element, summary> {
  string cppType = "::mlir::ArrayAttr";
}

class CIR_TypedArrayAttrOrNullBase<Attr element, string summary>
    : CIR_TypedArrayAttrBase<element, summary> {
  let predicate = Or<[
    CPred<"!$_self">,
    CIR_TypedArrayAttrBase<element, summary>.predicate
  ]>;
  string defaultValue = "::mlir::ArrayAttr()";
}

def CIR_SIntArrayAttr : CIR_TypedArrayAttrBase<CIR_AnySIntAttr,
   "signed integer array attribute">;

def CIR_IntOrGlobalAddressArrayAttr
    : CIR_TypedArrayAttrBase<CIR_AnyIntOrGlobalAddressAttr,
                             "integer, global view or global offset array "
                             "attribute">;

def CIR_StringArrayAttr
    : CIR_TypedArrayAttrBase<StrAttr, "string array attribute">;

def CIR_StringArrayAttrOrNull
    : CIR_TypedArrayAttrOrNullBase<StrAttr, "string array attribute or null">;

def CIR_TryHandlerArrayAttr : CIR_TypedArrayAttrBase<CIR_TryHandlerAttr,
    "catch all, unwind, eh filter, eh unexpected or global view array "
    "attribute">;

//===----------------------------------------------------------------------===//
// Alignment attribute
//===----------------------------------------------------------------------===//

// Alignment, in bytes, of memory accesses, allocations and globals. The value
// must be a positive power of 2; "alignment unspecified" is represented by the
// absence of the attribute.
defvar CIR_AlignmentAttr = IntValidAlignment<I64Attr>;

#endif // CLANG_CIR_DIALECT_IR_CIRATTRCONSTRAINTS_TD
