//===--- AnalysisVerifier.cpp - Analysis Verification for llubi -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AnalysisVerifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm::ubi {

FunctionAnalysisState::FunctionAnalysisState(
    Function &F, const TargetLibraryInfoImpl &TLIImpl)
    : F(F), TLIImpl(TLIImpl) {}

TargetLibraryInfo &FunctionAnalysisState::getTLI() {
  if (!TLI)
    TLI.emplace(TLIImpl, &F);
  return *TLI;
}

DominatorTree &FunctionAnalysisState::getDT() {
  if (!DT)
    DT.emplace(F);
  return *DT;
}

AssumptionCache &FunctionAnalysisState::getAC() {
  if (!AC)
    AC.emplace(F);
  return *AC;
}

DomConditionCache &FunctionAnalysisState::getDC() {
  if (!DC) {
    DC.emplace();
    for (BasicBlock &BB : F) {
      if (auto *BI = dyn_cast<CondBrInst>(BB.getTerminator()))
        DC->registerBranch(BI);
    }
  }
  return *DC;
}

SimplifyQuery FunctionAnalysisState::getSimplifyQuery(const Instruction *CtxI) {
  return SimplifyQuery(getDL(), &getTLI(), &getDT(), &getAC(), CtxI,
                       /*UseInstrInfo=*/true, /*CanUseUndef=*/false, &getDC());
}

AnalysisVerifier::AnalysisVerifier(Context &Ctx) : Ctx(Ctx) {}

AnalysisVerifier::~AnalysisVerifier() = default;

void AnalysisVerifier::addCheck(std::unique_ptr<AnalysisCheck> Check) {
  Checks.push_back(std::move(Check));
}

FunctionAnalysisState &AnalysisVerifier::getOrCreateState(Function &F) {
  auto [It, Inserted] = FuncStates.try_emplace(&F);
  if (Inserted)
    It->second = std::make_unique<FunctionAnalysisState>(F, Ctx.getTLIImpl());
  return *It->second;
}

void AnalysisVerifier::recordViolation(const AnalysisCheck &Check,
                                       const Function &F, const Value &V,
                                       std::string Msg) {
  assert(!FrameStack.empty());
  if (ReportedKeys.insert({&V, &Check}).second)
    Violations.push_back(AnalysisViolation{std::string(Check.getName()), &F, &V,
                                           std::move(Msg)});
}

void AnalysisVerifier::onFunctionEntry(Function &F, ArrayRef<AnyValue> Args,
                                       CallBase *CallSite) {
  assert((CallSite || FrameStack.empty()) &&
         "Unexpected entry call with non-empty FrameStack");

  if (Checks.empty())
    return;

  FunctionAnalysisState &State = getOrCreateState(F);
  FrameStack.push_back(FrameEntry{&F, &State});

  for (auto &Check : Checks) {
    auto Reporter = [&](const Value &V, std::string Msg) {
      recordViolation(*Check, F, V, std::move(Msg));
    };
    Check->onFunctionEntry(F, Args, CallSite, State, Reporter);
  }
}

void AnalysisVerifier::onInstructionExecuted(Instruction &I,
                                             const AnyValue &Result) {
  if (FrameStack.empty())
    return;
  assert(FrameStack.back().Func == I.getFunction() && "FrameStack out of sync");

  Function &F = *I.getFunction();
  FunctionAnalysisState &State = *FrameStack.back().State;
  for (auto &Check : Checks) {
    auto Reporter = [&](const Value &V, std::string Msg) {
      recordViolation(*Check, F, V, std::move(Msg));
    };
    Check->verifyInstruction(I, Result, State, Reporter);
  }
}

void AnalysisVerifier::onFunctionExit(Function &F, const AnyValue &RetVal) {
  if (!FrameStack.empty()) {
    assert(FrameStack.back().Func == &F && "FrameStack out of sync");
    FrameStack.pop_back();
  }
}

void AnalysisVerifier::onProgramExit(const ProgramExitInfo &ExitInfo) {
  FrameStack.clear();
  if (ExitInfo.Kind == ProgramExitInfo::ProgramExitKind::Failed) {
    Violations.clear();
    ReportedKeys.clear();
  }
}

bool AnalysisVerifier::hasViolations() const { return !Violations.empty(); }

ArrayRef<AnalysisViolation> AnalysisVerifier::getViolations() const {
  return Violations;
}

void AnalysisVerifier::printViolations(raw_ostream &OS) const {
  for (const AnalysisViolation &V : Violations) {
    OS << "Analysis verification failed [" << V.CheckName << "] in @"
       << V.Func->getName() << ":\n"
       << "  Value:    " << *V.Val << '\n'
       << "  " << V.Message << '\n';
  }
}

namespace {

class KnownBitsCheck final : public AnalysisCheck {
  // Keyed by Value * since each value is queried at a fixed def-site CtxI.
  DenseMap<const Value *, KnownBits> Cache;

  void verifyValue(const Value &V, const AnyValue &RuntimeVal,
                   const Instruction *CtxI, FunctionAnalysisState &State,
                   ViolationReporter Report) {
    Type *Ty = V.getType();
    if (!Ty->isIntOrIntVectorTy() && !Ty->isPtrOrPtrVectorTy())
      return;
    if (RuntimeVal.isPoison())
      return;

    auto [It, Inserted] = Cache.try_emplace(&V);
    if (Inserted)
      It->second = computeKnownBits(&V, State.getSimplifyQuery(CtxI));
    const KnownBits &Known = It->second;
    if (Known.isUnknown())
      return;

    auto CheckScalar = [&](const AnyValue &Scalar,
                           std::optional<size_t> Lane) -> bool {
      if (Scalar.isPoison())
        return false;

      const APInt *Bits = nullptr;
      bool IsPtr = false;
      if (Scalar.isInteger()) {
        Bits = &Scalar.asInteger();
      } else {
        assert(Scalar.isPointer() && "Expected integer or pointer value");
        Bits = &Scalar.asPointer().address();
        IsPtr = true;
      }

      assert(Known.getBitWidth() == Bits->getBitWidth() &&
             "KnownBits width must match runtime value width");
      if (!Bits->intersects(Known.Zero) && Known.One.isSubsetOf(*Bits))
        return false;

      std::string Msg;
      raw_string_ostream OS(Msg);
      OS << "Runtime ";
      if (Lane)
        OS << "lane " << *Lane << ' ';
      if (IsPtr)
        Scalar.asPointer().print(OS);
      else
        OS << *Ty->getScalarType() << ' ' << *Bits;
      OS << " violates KnownBits ";
      Known.print(OS);
      if (Known.hasConflict())
        OS << " (conflicting KnownBits)";
      Report(V, std::move(Msg));
      return true;
    };

    if (RuntimeVal.isAggregate()) {
      for (const auto &[Idx, Elt] : enumerate(RuntimeVal.asAggregate())) {
        if (CheckScalar(Elt, Idx))
          break;
      }
      return;
    }

    CheckScalar(RuntimeVal, std::nullopt);
  }

public:
  StringRef getName() const override { return "knownbits"; }

  void onFunctionEntry(Function &F, ArrayRef<AnyValue> Args, CallBase *CallSite,
                       FunctionAnalysisState &State,
                       ViolationReporter Report) override {
    const Instruction *CtxI = &F.getEntryBlock().front();
    for (Argument &Arg : F.args())
      verifyValue(Arg, Args[Arg.getArgNo()], CtxI, State, Report);
  }

  void verifyInstruction(Instruction &I, const AnyValue &Result,
                         FunctionAnalysisState &State,
                         ViolationReporter Report) override {
    if (!Result.isNone())
      verifyValue(I, Result, &I, State, Report);
  }
};

} // namespace

std::unique_ptr<AnalysisCheck> createKnownBitsCheck() {
  return std::make_unique<KnownBitsCheck>();
}

} // namespace llvm::ubi
