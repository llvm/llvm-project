//===-- OpRules.td - Declarative op rules ------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Declarative verification rules for the `rules` field of `Op`. mlir-tblgen
// resolves the names in the rules against the op at build time and generates
// the checks, error messages, and docs.
//
//===----------------------------------------------------------------------===//

#ifndef OP_RULES
#define OP_RULES

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Condition leaves
//===----------------------------------------------------------------------===//

// Leaves can be combined with `And`, `Or`, and `Neg`. They are only
// interpreted in op rules.
class RulePred<string name> : Pred {
  string argName = name;
}

// Holds if the enum or integer attribute or property `name` has one of
// `values`. `name` can also be `attr.param`, an integer parameter of an
// AttrDef attribute.
class AttrOf<string name, list<string> values> : RulePred<name> {
  list<string> allowedValues = values;
}

// Holds if `name` is a set unit or bool attribute or property, a present
// optional attribute, property, operand, or result, or a non-empty variadic
// operand or result.
class IsSet<string name> : RulePred<name>;

// Holds if the operand or result `name`, or the type attribute `name`, has
// one of `types`.
class HasType<string name, list<Type> types> : RulePred<name> {
  list<Type> allowedTypes = types;
}

// Holds if the variadic operand or result, or the array attribute, `name` has
// between `min` and `max` elements.
class SizeInRange<string name, int min, int max> : RulePred<name> {
  int minSize = min;
  int maxSize = max;
}

// A C++ predicate with a summary that is true when the predicate holds. In
// `pred` and in `{{...}}` placeholders of `errorMsg`, `$_op` is the op and
// `$name` is the getter of `name` or the method argument `name`.
class RuleLeaf<code pred, string desc, string errorMsg = ""> : RulePred<""> {
  code predicate = pred;
  string summary = desc;
  string errorMessage = errorMsg;
  // Rules that use this leaf are checked in the generated method
  // `::llvm::LogicalResult <verifyMethodName>(<verifyMethodArgs>)` instead of
  // the op verifier. Nothing calls this method automatically.
  string verifyMethodName = "";
  dag verifyMethodArgs = (ins);
}

//===----------------------------------------------------------------------===//
// Rules
//===----------------------------------------------------------------------===//

// `pred` must hold. A non-empty `msg` replaces the generated error message
// and can stream C++ values in `{{...}}` like the `errorMsg` of a `RuleLeaf`.
class Require<Pred pred, string msg = ""> : OpRule {
  Pred requirement = pred;
  string message = msg;
}

// `pred` must hold whenever `cond` holds.
class When<Pred cond, Pred pred, string msg = ""> : OpRule {
  Pred condition = cond;
  Pred requirement = pred;
  string message = msg;
}

#endif // OP_RULES
