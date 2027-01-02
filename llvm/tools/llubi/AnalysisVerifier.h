//===--- AnalysisVerifier.h - Analysis Verification for llubi ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Pluggable static analysis result verification for llubi.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_LLUBI_ANALYSISVERIFIER_H
#define LLVM_TOOLS_LLUBI_ANALYSISVERIFIER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/DomConditionCache.h"
#include "llvm/Analysis/SimplifyQuery.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/UBAwareInterpreter/Context.h"
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace llvm::ubi {

/// Per-function lazily-constructed static analysis state shared across checks.
class FunctionAnalysisState {
  Function &F;
  const TargetLibraryInfoImpl &TLIImpl;
  std::optional<TargetLibraryInfo> TLI;
  std::optional<DominatorTree> DT;
  std::optional<AssumptionCache> AC;
  std::optional<DomConditionCache> DC;

public:
  FunctionAnalysisState(Function &F, const TargetLibraryInfoImpl &TLIImpl);

  const DataLayout &getDL() const { return F.getDataLayout(); }
  TargetLibraryInfo &getTLI();
  DominatorTree &getDT();
  AssumptionCache &getAC();
  DomConditionCache &getDC();

  /// Build a SimplifyQuery at CtxI.
  SimplifyQuery getSimplifyQuery(const Instruction *CtxI);
};

struct AnalysisViolation {
  std::string CheckName;
  const Function *Func;
  const Value *Val;
  std::string Message;
};

using ViolationReporter = function_ref<void(const Value &V, std::string Msg)>;

/// Pluggable per-analysis check interface.
class AnalysisCheck {
public:
  virtual ~AnalysisCheck() = default;
  virtual StringRef getName() const = 0;

  virtual void onFunctionEntry(Function &F, ArrayRef<AnyValue> Args,
                               CallBase *CallSite, FunctionAnalysisState &State,
                               ViolationReporter Report) {}

  virtual void verifyInstruction(Instruction &I, const AnyValue &Result,
                                 FunctionAnalysisState &State,
                                 ViolationReporter Report) {}
};

/// Single-run observer that executes registered AnalysisChecks against runtime
/// values (use one instance per Context::runFunction() call). Violations are
/// suppressed if execution ends with ProgramExitKind::Failed (covering
/// immediate UB as well as truncated runs such as --max-steps, OOM, or
/// unrecognized instructions).
class AnalysisVerifier {
  struct FrameEntry {
    const Function *Func;
    FunctionAnalysisState *State = nullptr;
  };

  Context &Ctx;
  SmallVector<std::unique_ptr<AnalysisCheck>> Checks;
  DenseMap<const Function *, std::unique_ptr<FunctionAnalysisState>> FuncStates;
  SmallVector<FrameEntry, 8> FrameStack;
  SmallVector<AnalysisViolation> Violations;
  DenseSet<std::pair<const Value *, const AnalysisCheck *>> ReportedKeys;

  FunctionAnalysisState &getOrCreateState(Function &F);
  void recordViolation(const AnalysisCheck &Check, const Function &F,
                       const Value &V, std::string Msg);

public:
  explicit AnalysisVerifier(Context &Ctx);
  AnalysisVerifier(const AnalysisVerifier &) = delete;
  AnalysisVerifier &operator=(const AnalysisVerifier &) = delete;
  ~AnalysisVerifier();

  void addCheck(std::unique_ptr<AnalysisCheck> Check);

  void onFunctionEntry(Function &F, ArrayRef<AnyValue> Args,
                       CallBase *CallSite);
  void onInstructionExecuted(Instruction &I, const AnyValue &Result);
  void onFunctionExit(Function &F, const AnyValue &RetVal);
  void onProgramExit(const ProgramExitInfo &ExitInfo);

  bool hasViolations() const;
  ArrayRef<AnalysisViolation> getViolations() const;
  void printViolations(raw_ostream &OS) const;
};

/// Create a check verifying ValueTracking computeKnownBits() results.
std::unique_ptr<AnalysisCheck> createKnownBitsCheck();

} // namespace llvm::ubi

#endif // LLVM_TOOLS_LLUBI_ANALYSISVERIFIER_H
