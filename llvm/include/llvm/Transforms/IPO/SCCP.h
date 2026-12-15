//===- SCCP.h - Sparse Conditional Constant Propagation ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass implements  interprocedural sparse conditional constant
// propagation and merging.
//
// Specifically, this:
//   * Assumes values are constant unless proven otherwise
//   * Assumes BasicBlocks are dead unless proven otherwise
//   * Proves values to be constant, and replaces them with constants
//   * Proves conditional branches to be unconditional
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_SCCP_H
#define LLVM_TRANSFORMS_IPO_SCCP_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class Module;

/// A set of parameters to control various transforms performed by IPSCCP pass.
/// Each of the boolean parameters can be set to:
///   true - enabling the transformation.
///   false - disabling the transformation.
/// Intended use is to create a default object, modify parameters with
/// additional setters and then pass it to IPSCCP.
struct IPSCCPOptions {
  bool AllowFuncSpec;
  /// Only do what FunctionSpecialization needs: solve, specialize and fold the
  /// new clones, the callers of removed functions and the callers of clones
  /// with a constant return value. Skip all other IR rewriting, as the module
  /// was already simplified by an earlier full IPSCCP run. Constants derived
  /// from branch conditions (PredicateInfo) are not used.
  bool FuncSpecOnly = false;

  IPSCCPOptions(bool AllowFuncSpec = true) : AllowFuncSpec(AllowFuncSpec) {}

  /// Enables or disables Specialization of Functions.
  IPSCCPOptions &setFuncSpec(bool FuncSpec) {
    AllowFuncSpec = FuncSpec;
    return *this;
  }

  /// Enables or disables the FunctionSpecialization-only mode. Enabling it
  /// also enables function specialization; disabling it leaves that setting
  /// unchanged. Results are not those of a full IPSCCP: only the new clones and
  /// the callers described at FuncSpecOnly are rewritten.
  IPSCCPOptions &setFuncSpecOnly(bool Only) {
    FuncSpecOnly = Only;
    if (Only)
      AllowFuncSpec = true;
    return *this;
  }
};

/// Pass to perform interprocedural constant propagation.
class IPSCCPPass : public OptionalPassInfoMixin<IPSCCPPass> {
  IPSCCPOptions Options;

public:
  IPSCCPPass() = default;

  IPSCCPPass(IPSCCPOptions Options) : Options(Options) {}

  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);

  bool isFuncSpecEnabled() const { return Options.AllowFuncSpec; }

  bool isFuncSpecOnly() const { return Options.FuncSpecOnly; }

  LLVM_ABI void
  printPipeline(raw_ostream &OS,
                function_ref<StringRef(StringRef)> MapClassName2PassName);
};

} // end namespace llvm

#endif // LLVM_TRANSFORMS_IPO_SCCP_H
