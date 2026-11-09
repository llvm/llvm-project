//===- JumpTableToSwitch.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/JumpTableToSwitch.h"
#include "ScalarOptions.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ProfileSummaryInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/ProfDataUtils.h"
#include "llvm/ProfileData/InstrProf.h"
#include "llvm/ProfileData/SampleProf.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include <limits>

using namespace llvm;

#define DEBUG_TYPE "jump-table-to-switch"

STATISTIC(NumEligibleJumpTables, "The number of jump tables seen by the pass "
                                 "that can be converted if deemed profitable.");
STATISTIC(NumJumpTablesConverted,
          "The number of jump tables converted into switches.");

namespace {
struct JumpTable {
  Value *Index;
  SmallVector<std::pair<uint64_t, Function *>, 10> Funcs;
};
} // anonymous namespace

static Function *getExpandableCallee(const ScalarOptions &Opts, Value *V,
                                     FunctionType *CallFTy) {
  auto *Func = dyn_cast<Function>(V);
  if (!Func || Func->isDeclaration() || Func->getFunctionType() != CallFTy ||
      Func->getInstructionCount() >
          Opts.jump_table_to_switch_function_size_threshold)
    return nullptr;
  return Func;
}

static std::optional<JumpTable> parseJumpTable(const ScalarOptions &Opts,
                                               GetElementPtrInst *GEP,
                                               PointerType *PtrTy,
                                               FunctionType *CallFTy) {
  Constant *Ptr = dyn_cast<Constant>(GEP->getPointerOperand());
  if (!Ptr)
    return std::nullopt;

  GlobalVariable *GV = dyn_cast<GlobalVariable>(Ptr);
  if (!GV || !GV->isConstant() || !GV->hasDefinitiveInitializer())
    return std::nullopt;

  Function &F = *GEP->getParent()->getParent();
  const DataLayout &DL = F.getDataLayout();
  const unsigned BitWidth =
      DL.getIndexSizeInBits(GEP->getPointerAddressSpace());
  SmallMapVector<Value *, APInt, 4> VariableOffsets;
  APInt ConstantOffset(BitWidth, 0);
  if (!GEP->collectOffset(DL, BitWidth, VariableOffsets, ConstantOffset))
    return std::nullopt;
  if (VariableOffsets.size() != 1)
    return std::nullopt;
  // TODO: consider supporting more general patterns
  if (!ConstantOffset.isZero())
    return std::nullopt;
  APInt StrideBytes = VariableOffsets.front().second;
  const uint64_t JumpTableSizeBytes = GV->getGlobalSize(DL);
  if (JumpTableSizeBytes % StrideBytes.getZExtValue() != 0)
    return std::nullopt;
  ++NumEligibleJumpTables;
  const uint64_t N = JumpTableSizeBytes / StrideBytes.getZExtValue();
  if (N > Opts.jump_table_to_switch_size_threshold)
    return std::nullopt;

  JumpTable JT;
  JT.Index = VariableOffsets.front().first;
  JT.Funcs.reserve(N);
  for (uint64_t Index = 0; Index < N; ++Index) {
    // ConstantOffset is zero.
    APInt Offset = Index * StrideBytes;
    Constant *C =
        ConstantFoldLoadFromConst(GV->getInitializer(), PtrTy, Offset, DL);
    if (!C)
      return std::nullopt;
    if ((isa<ConstantPointerNull>(C) &&
         !NullPointerIsDefined(&F, PtrTy->getAddressSpace())) ||
        isa<UndefValue>(C))
      continue;
    Function *Func = getExpandableCallee(Opts, C, CallFTy);
    if (!Func)
      return std::nullopt;
    JT.Funcs.push_back({Index, Func});
  }
  // Empty table, or only values that are UB when called
  if (JT.Funcs.empty())
    return std::nullopt;
  return JT;
}

static BasicBlock *
expandToSwitch(CallBase *CB, const JumpTable &JT, DomTreeUpdater &DTU,
               OptimizationRemarkEmitter &ORE,
               llvm::function_ref<GlobalValue::GUID(const Function &)>
                   GetGuidForFunction) {
  ++NumJumpTablesConverted;
  const bool IsVoid = CB->getType() == Type::getVoidTy(CB->getContext());

  SmallVector<DominatorTree::UpdateType, 8> DTUpdates;
  BasicBlock *BB = CB->getParent();
  BasicBlock *Tail = SplitBlock(BB, CB, &DTU, nullptr, nullptr,
                                BB->getName() + Twine(".tail"));
  DTUpdates.push_back({DominatorTree::Delete, BB, Tail});
  BB->getTerminator()->eraseFromParent();

  Function &F = *BB->getParent();
  BasicBlock *BBUnreachable = BasicBlock::Create(
      F.getContext(), "default.switch.case.unreachable", &F, Tail);
  IRBuilder<> BuilderUnreachable(BBUnreachable);
  BuilderUnreachable.CreateUnreachable();

  IRBuilder<> Builder(BB);
  SwitchInst *Switch = Builder.CreateSwitch(JT.Index, BBUnreachable);
  DTUpdates.push_back({DominatorTree::Insert, BB, BBUnreachable});

  IRBuilder<> BuilderTail(CB);
  PHINode *PHI =
      IsVoid ? nullptr : BuilderTail.CreatePHI(CB->getType(), JT.Funcs.size());
  const auto *ProfMD = CB->getMetadata(LLVMContext::MD_prof);

  SmallVector<uint64_t> BranchWeights;
  DenseMap<GlobalValue::GUID, uint64_t> GuidToCounter;
  const bool HadProfile = isValueProfileMD(ProfMD);
  if (HadProfile) {
    // The assumptions, coming in, are that the functions in JT.Funcs are
    // defined in this module (from parseJumpTable).
    assert(llvm::all_of(JT.Funcs, [](auto &F) {
      return F.second && !F.second->isDeclaration();
    }));
    BranchWeights.reserve(JT.Funcs.size() + 1);
    // The first is the default target, which is the unreachable block created
    // above.
    BranchWeights.push_back(0U);
    uint64_t TotalCount = 0;
    auto Targets = getValueProfDataFromInst(
        *CB, InstrProfValueKind::IPVK_IndirectCallTarget,
        std::numeric_limits<uint32_t>::max(), TotalCount);

    for (const auto &[G, C] : Targets) {
      [[maybe_unused]] auto It = GuidToCounter.insert({G, C});
      // We should always be inserting as it is verifier-enforced IR invariant
      // that VP metadata does not have duplicate values.
      assert(It.second);
    }
  }
  for (auto [Index, Func] : JT.Funcs) {
    BasicBlock *B = BasicBlock::Create(Func->getContext(),
                                       "call." + Twine(Index), &F, Tail);
    DTUpdates.push_back({DominatorTree::Insert, BB, B});
    DTUpdates.push_back({DominatorTree::Insert, B, Tail});

    CallBase *Call = cast<CallBase>(CB->clone());
    // The MD_prof metadata (VP kind), if it existed, can be dropped, it doesn't
    // make sense on a direct call. Note that the values are used for the branch
    // weights of the switch.
    Call->setMetadata(LLVMContext::MD_prof, nullptr);
    Call->setCalledFunction(Func);
    Call->insertInto(B, B->end());
    Switch->addCase(
        cast<ConstantInt>(ConstantInt::get(JT.Index->getType(), Index)), B);
    GlobalValue::GUID FctID = GetGuidForFunction(*Func);
    // It'd be OK to _not_ find target functions in GuidToCounter, e.g. suppose
    // just some of the jump targets are taken (for the given profile).
    BranchWeights.push_back(FctID == 0U ? 0U
                                        : GuidToCounter.lookup_or(FctID, 0U));
    UncondBrInst::Create(Tail, B);
    if (PHI)
      PHI->addIncoming(Call, B);
  }
  DTU.applyUpdates(DTUpdates);
  ORE.emit([&]() {
    return OptimizationRemark(DEBUG_TYPE, "ReplacedJumpTableWithSwitch", CB)
           << "expanded indirect call into switch";
  });
  auto *Select = dyn_cast<SelectInst>(CB->getCalledOperand());
  SmallVector<uint32_t, 2> SelectWeights;
  // Only set branch weights on the switch if we have non-zero branch weights.
  // We can have no non-zero branch weights while having VP metadata if for
  // example, all of the functions are external and not instrumented.
  if (HadProfile && llvm::any_of(BranchWeights, not_equal_to(0))) {
    setBranchWeights(*Switch, downscaleWeights(BranchWeights),
                     /*IsExpected=*/false);
  } else if (Select && extractBranchWeights(*Select, SelectWeights) &&
             llvm::any_of(SelectWeights, not_equal_to(0))) {
    // Switch branches:
    // - default (never taken)
    // - 0: false case (branch 1) of select
    // - 1: true case (branch 0) of select
    setBranchWeights(*Switch, {0, SelectWeights[1], SelectWeights[0]},
                     /*IsExpected=*/false);
  } else
    setExplicitlyUnknownBranchWeights(*Switch, DEBUG_TYPE);
  if (PHI)
    CB->replaceAllUsesWith(PHI);
  CB->eraseFromParent();
  return Tail;
}

PreservedAnalyses JumpTableToSwitchPass::run(Function &F,
                                             FunctionAnalysisManager &AM) {
  OptimizationRemarkEmitter &ORE =
      AM.getResult<OptimizationRemarkEmitterAnalysis>(F);
  DominatorTree *DT = AM.getCachedResult<DominatorTreeAnalysis>(F);
  PostDominatorTree *PDT = AM.getCachedResult<PostDominatorTreeAnalysis>(F);
  DomTreeUpdater DTU(DT, PDT, DomTreeUpdater::UpdateStrategy::Lazy);
  const ScalarOptions &Opts = getScalarOptions(F);
  bool Changed = false;
  // Sample profiles key functions by their canonical name, without a file name
  // prefix even for local functions, so their GUID doesn't match.
  auto &MAMProxy = AM.getResult<ModuleAnalysisManagerFunctionProxy>(F);
  auto *PSI = MAMProxy.getCachedResult<ProfileSummaryAnalysis>(*F.getParent());
  const bool SampleProfile = PSI && PSI->hasSampleProfile();
  auto FuncToGuid = [&](const Function &Fct) {
    if (SampleProfile)
      return Function::getGUIDAssumingExternalLinkage(
          sampleprof::FunctionSamples::getCanonicalFnName(Fct));
    if (const auto MaybeGUID = Fct.getGUIDIfAssigned(); MaybeGUID)
      return *MaybeGUID;

    return Function::getGUIDAssumingExternalLinkage(
        getIRPGOObjectName(Fct, InLTO));
  };

  for (BasicBlock &BB : make_early_inc_range(F)) {
    BasicBlock *CurrentBB = &BB;
    while (CurrentBB) {
      BasicBlock *SplittedOutTail = nullptr;
      for (Instruction &I : make_early_inc_range(*CurrentBB)) {
        auto *Call = dyn_cast<CallInst>(&I);
        if (!Call || Call->getCalledFunction() || Call->isMustTailCall())
          continue;
        std::optional<JumpTable> JT;
        if (auto *S = dyn_cast<SelectInst>(Call->getCalledOperand())) {
          Function *F0 = getExpandableCallee(Opts, S->getFalseValue(),
                                             Call->getFunctionType());
          if (!F0)
            continue;
          Function *F1 = getExpandableCallee(Opts, S->getTrueValue(),
                                             Call->getFunctionType());
          if (!F1)
            continue;
          JT = JumpTable();
          JT->Index = S->getCondition();
          JT->Funcs.push_back({0, F0});
          JT->Funcs.push_back({1, F1});
        } else if (auto *L = dyn_cast<LoadInst>(Call->getCalledOperand())) {
          // Skip atomic or volatile loads.
          if (!L || !L->isSimple())
            continue;
          auto *GEP = dyn_cast<GetElementPtrInst>(L->getPointerOperand());
          if (!GEP ||
              (!GEP->hasNoUnsignedWrap() && !GEP->hasNoUnsignedSignedWrap()))
            continue;
          auto *PtrTy = dyn_cast<PointerType>(L->getType());
          assert(PtrTy && "call operand must be a pointer");
          JT = parseJumpTable(Opts, GEP, PtrTy, Call->getFunctionType());
        }
        if (!JT)
          continue;
        SplittedOutTail = expandToSwitch(Call, *JT, DTU, ORE, FuncToGuid);
        Changed = true;
        break;
      }
      CurrentBB = SplittedOutTail ? SplittedOutTail : nullptr;
    }
  }

  if (!Changed)
    return PreservedAnalyses::all();

  PreservedAnalyses PA;
  if (DT)
    PA.preserve<DominatorTreeAnalysis>();
  if (PDT)
    PA.preserve<PostDominatorTreeAnalysis>();
  return PA;
}
