//===- OpRule.h - Declarative op rules --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Turns the `rules` of an op (see mlir/IR/OpRules.td) into C++ checks and
// Markdown summaries.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TABLEGEN_OPRULE_H_
#define MLIR_TABLEGEN_OPRULE_H_

#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <string>
#include <utility>
#include <vector>

namespace mlir {
namespace tblgen {
class Operator;

struct OpRuleCheck {
  /// The C++ condition under which the op is invalid.
  std::string failCondition;
  /// The C++ expression that emits the error.
  std::string diagnostic;
};

/// A generated method that checks the rules using one `verifyMethodName`.
struct OpRuleMethod {
  std::string name;
  /// The (C++ type, name) pairs of the parameters.
  std::vector<std::pair<std::string, std::string>> params;
  std::vector<OpRuleCheck> checks;
};

/// The parsed `rules` of an op. Invalid rules are reported as fatal errors.
class OpRules {
public:
  explicit OpRules(const Operator &op);

  bool empty() const { return summaries.empty(); }

  /// The checks for the op verifier, in rule order.
  ArrayRef<OpRuleCheck> getChecks() const { return checks; }

  /// The methods for deferred rules, in order of first use.
  ArrayRef<OpRuleMethod> getMethods() const { return methods; }

  /// One Markdown sentence per rule.
  ArrayRef<std::string> getSummaries() const { return summaries; }

  /// The headers required by the type constraints used in the checks.
  ArrayRef<StringRef> getCppIncludes() const { return cppIncludes; }

private:
  std::vector<OpRuleCheck> checks;
  std::vector<OpRuleMethod> methods;
  std::vector<std::string> summaries;
  std::vector<StringRef> cppIncludes;
};
} // namespace tblgen
} // namespace mlir

#endif // MLIR_TABLEGEN_OPRULE_H_
