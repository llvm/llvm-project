//===-- InlineAsmPrepare - Prepare inline asm for code generation ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass lowers inline asm calls in LLVM IR in order to to assist
// SelectionDAG's codegen.
//
// CallBrInst:
//
//   Assists in inserting register copies for the output values of a callbr
//   along the edges leading to its successors. Though the output SSA value is
//   defined by the callbr instruction itself in the IR representation, the
//   value cannot be copied to the appropriate virtual registers right after
//   the asm: on an indirect edge, the jump occurs within the user-provided
//   assembly blob, and on the default edge, nothing may follow the
//   INLINEASM_BR, which is a terminator.
//
//   Instead, those copies must occur separately at the beginning of each
//   successor, the default destination included. That requires that we create
//   a separate SSA definition in each of them (via llvm.callbr.landingpad), and
//   may require splitting critical edges so we have a location to place the
//   intrinsic. Finally, we remap users of the original callbr output SSA value
//   to instead point to the appropriate llvm.callbr.landingpad value.
//
//   An indirect output that ISel puts in a register ("=*r", or Clang's "+rm")
//   would need a store after the asm. Such an output is made direct instead,
//   and stored through its pointer at the top of each successor.
//
//   Ideally, this could be done inside SelectionDAG, or in the
//   MachineInstruction representation, without the use of an IR-level
//   intrinsic.  But, within the current framework, it’s simpler to implement
//   as an IR pass.  (If support for callbr in GlobalISel is implemented, it’s
//   worth considering whether this is still required.)
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/InlineAsmPrepare.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/iterator.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

using namespace llvm;

namespace {

class InlineAsmPrepare : public FunctionPass {
public:
  InlineAsmPrepare() : FunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
    AU.addPreserved<DominatorTreeWrapperPass>();
  }
  bool runOnFunction(Function &F) override;

  static char ID;
};

char InlineAsmPrepare::ID = 0;

} // end anonymous namespace

INITIALIZE_PASS_BEGIN(InlineAsmPrepare, "inline-asm-prepare",
                      "Prepare inline asm insts", false, false)
INITIALIZE_PASS_DEPENDENCY(DominatorTreeWrapperPass)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(InlineAsmPrepare, "inline-asm-prepare",
                    "Prepare inline asm insts", false, false)

FunctionPass *llvm::createInlineAsmPreparePass() {
  return new InlineAsmPrepare();
}

/// Return the landingpad in \p LandingPads whose block dominates \p BB, or
/// nullptr if there's none, as at a join that several of them reach. Each
/// landingpad's block has the callbr's block as its only predecessor, so no
/// other landingpad reaches a block that one of them dominates.
static CallInst *findDominatingLandingPad(ArrayRef<CallInst *> LandingPads,
                                          const BasicBlock *BB,
                                          const DominatorTree &DT) {
  auto It = find_if(LandingPads, [&](const CallInst *LandingPad) {
    return DT.dominates(LandingPad->getParent(), BB);
  });
  return It == LandingPads.end() ? nullptr : *It;
}

/// Rewrite each use of \p CBR's output to read the llvm.callbr.landingpad that
/// reaches it, or a PHI of those that do. \p SSAUpdate must already have every
/// landingpad in \p LandingPads, so that each use is rewritten once, knowing
/// all of them. A join that a use is rewritten in, a block that no landingpad
/// dominates, gets the value read there in \p JoinValues.
static void
updateSSA(CallBrInst *CBR, ArrayRef<CallInst *> LandingPads,
          SSAUpdater &SSAUpdate, const DominatorTree &DT,
          SmallDenseMap<const BasicBlock *, Value *, 4> &JoinValues) {
  SmallVector<Use *, 4> Uses(make_pointer_range(CBR->uses()));
  for (Use *U : Uses) {
    auto *User = cast<Instruction>(U->getUser());

    // Don't rewrite the landingpads' own uses of the callbr.
    if (const auto *II = dyn_cast<IntrinsicInst>(User))
      if (II->getIntrinsicID() == Intrinsic::callbr_landingpad)
        continue;

    // Most uses are in a block that a landingpad dominates, and read it.
    // Looking for one is cheaper than SSAUpdater's walk of the CFG, which
    // crosses every block between the use and the landingpad. A PHI reads its
    // value at the end of the incoming block.
    auto *PN = dyn_cast<PHINode>(User);
    BasicBlock *UseBB = PN ? PN->getIncomingBlock(*U) : User->getParent();
    if (CallInst *LandingPad =
            findDominatingLandingPad(LandingPads, UseBB, DT)) {
      U->set(LandingPad);
      continue;
    }

    // The rest are at joins, which read a PHI of the landingpads that reach
    // them. SSAUpdater puts its PHIs at the tops of blocks, so the value read
    // here is the one throughout UseBB.
    SSAUpdate.RewriteUse(*U);
    JoinValues[UseBB] = U->get();
  }
}

static bool splitCriticalEdges(CallBrInst *CBR, DominatorTree *DT) {
  bool Changed = false;

  // Every successor, the default destination included, needs a block of its
  // own whose only predecessor edge is this one, so that the landingpad at its
  // top reads the output from exactly one edge. A destination can appear more
  // than once...
  //
  //   %0 = callbr ... to label %x [label %x, label %x]
  //
  // ...so each such edge gets its own block. Identical edges aren't merged:
  // merging would move the later edges onto the first new block, which would
  // then have several predecessor edges and be split again, leaving a chain of
  // blocks rather than one per edge. Without merging, each split moves exactly
  // one PHI entry.
  CriticalEdgeSplittingOptions Options(DT);

  for (unsigned I = 0, E = CBR->getNumSuccessors(); I != E; ++I)
    if (pred_size(CBR->getSuccessor(I)) != 1 &&
        SplitKnownCriticalEdge(CBR, I, Options))
      Changed = true;

  return Changed;
}

/// Create a separate SSA definition in each successor (via
/// llvm.callbr.landingpad), after splitCriticalEdges gave each one the callbr's
/// block as its only predecessor. Then remap users of the original callbr
/// output SSA value to instead point to the appropriate llvm.callbr.landingpad
/// value.
static void insertIntrinsicCalls(CallBrInst *CBR, const DominatorTree &DT) {
  IRBuilder<> Builder(*CBR->getModule());

  SSAUpdater SSAUpdate;
  SSAUpdate.Initialize(CBR->getType(), CBR->getName());
  SSAUpdate.AddAvailableValue(CBR->getParent(), CBR);

  // After the split, no two successors are the same block.
  SmallVector<CallInst *, 2> LandingPads;
  for (BasicBlock *Dest : CBR->successors()) {
    // After the split, Dest's only predecessor is the callbr's block, so any
    // PHI in it has a single entry. Fold them away: the landingpad must be the
    // first instruction in the block, and the PHIs' uses of the callbr then
    // get rewritten to the landingpad like any other use.
    FoldSingleEntryPHINodes(Dest);

    // Insert with the iterator form so the landingpad goes ahead of any debug
    // records attached to the first instruction, which may refer to it.
    Builder.SetInsertPoint(Dest->getFirstInsertionPt());
    CallInst *Intrinsic = Builder.CreateIntrinsicWithoutFolding(
        CBR->getType(), Intrinsic::callbr_landingpad, {CBR});
    SSAUpdate.AddAvailableValue(Dest, Intrinsic);
    LandingPads.push_back(Intrinsic);
  }

  // Rewrite the uses only once every landingpad is available. SSAUpdater
  // caches the value it finds for each block it visits, so a rewrite done
  // before a later landingpad is added can leave a block that the later one
  // reaches with the callbr's value, such as a block that two indirect targets
  // both branch to.
  SmallDenseMap<const BasicBlock *, Value *, 4> JoinValues;
  updateSSA(CBR, LandingPads, SSAUpdate, DT, JoinValues);

  // Debug records aren't uses, so they're remapped here. One at a join reads
  // the value that a use in its block was given. Without such a use, it would
  // need a PHI of its own, and adding one for debug info alone would let -g
  // change codegen, so its location is killed instead.
  SmallVector<DbgVariableRecord *, 4> DVRs;
  findDbgUsers(CBR, DVRs);
  for (DbgVariableRecord *DVR : DVRs) {
    const BasicBlock *BB = DVR->getParent();
    Value *V = findDominatingLandingPad(LandingPads, BB, DT);
    if (!V)
      V = JoinValues.lookup(BB);

    if (V)
      DVR->replaceVariableLocationOp(CBR, V);
    else
      DVR->setKillLocation();
  }
}

/// Return true if \p Codes, the codes of a constraint or of one of its
/// alternatives, are all register constraints. Only the target knows its own
/// letters, such as X86's "q" or AArch64's "w".
static bool onlyAllowsRegisters(ArrayRef<std::string> Codes,
                                const TargetLowering &TLI) {
  return !Codes.empty() && llvm::all_of(Codes, [&](StringRef Code) {
    TargetLowering::ConstraintType CT = TLI.getConstraintType(Code);
    return CT == TargetLowering::C_Register ||
           CT == TargetLowering::C_RegisterClass;
  });
}

/// Return true if \p OpInfo is an indirect output that ISel puts in a register
/// ("=*r", "=*q", "=*{eax}", or a flag output such as X86's "=*{@ccz}") and
/// stores through its pointer after the asm, which can't follow an
/// INLINEASM_BR, since it's a terminator. An indirect output that ISel puts in
/// memory ("=*m", "=*rm") is written by the asm itself and needs no store.
///
/// This sets OpInfo.ConstraintCode to the code that ISel picks.
static bool isIndirectRegisterOutput(TargetLowering::AsmOperandInfo &OpInfo,
                                     const TargetLowering &TLI) {
  if (OpInfo.Type != InlineAsm::isOutput || !OpInfo.isIndirect)
    return false;

  // Pick the code that ISel picks. It depends on more than the letters: an
  // output tied to an input can't be in memory, so Clang's "+rm" ("=*rm,0") is
  // in a register, and "X" is in a register of the class that the target picks
  // for the output's type.
  TLI.ComputeConstraintToUse(OpInfo, SDValue());

  // An output whose constraint the target defines, such as a flag output, is
  // in a register too: ISel either gets one for it, which the target reads
  // the output out of, or gives an error, whether it's indirect or not.
  if (OpInfo.ConstraintType != TargetLowering::C_Register &&
      OpInfo.ConstraintType != TargetLowering::C_RegisterClass &&
      OpInfo.ConstraintType != TargetLowering::C_Other)
    return false;

  // ISel picks an alternative ("=*q|r") by how well the operands fit each
  // one, and a direct output has no operand to fit, so ISel may pick another
  // one once the output is direct. Each one must only allow a register. A
  // label fits no alternative, so a callbr with labels gets the first one for
  // now, but one without labels can get any of them.
  return !OpInfo.isMultipleAlternative ||
         llvm::all_of(OpInfo.multipleAlternatives,
                      [&](const InlineAsm::SubConstraintInfo &Alt) {
                        return onlyAllowsRegisters(Alt.Codes, TLI);
                      });
}

/// Return the type of the direct output that replaces \p OpInfo, the indirect
/// output whose pointer is argument \p ArgNo of \p CBR, or nullptr if \p OpInfo
/// stays as it is. An aggregate gets the type that ISel gives it, an integer
/// of its size with the same bits, so the stores write what ISel's store after
/// the asm would have. An aggregate that no integer fits ([3 x i32]) stays
/// indirect and is left to ISel, as it is in a call.
static Type *getDirectOutputType(const CallBrInst *CBR, unsigned ArgNo,
                                 TargetLowering::AsmOperandInfo &OpInfo,
                                 const TargetLowering &TLI) {
  if (!isIndirectRegisterOutput(OpInfo, TLI))
    return nullptr;

  Type *Ty = CBR->getParamElementType(ArgNo);
  assert(Ty && "Indirect output without an elementtype");
  Ty = TLI.getAsmOperandType(CBR->getDataLayout(), Ty);
  return Ty->isSingleValueType() ? Ty : nullptr;
}

/// Parse \p CBR's constraints as ISel does, which also picks the alternative
/// that ISel uses, if there are any.
static TargetLowering::AsmOperandInfoVector
parseConstraints(const CallBrInst *CBR, const TargetLowering &TLI) {
  const TargetRegisterInfo *TRI = TLI.getTargetMachine()
                                      .getSubtargetImpl(*CBR->getFunction())
                                      ->getRegisterInfo();
  return TLI.ParseConstraints(CBR->getDataLayout(), TRI, *CBR);
}

/// Return true if \p CBR has an indirect output that getDirectOutputType makes
/// direct. This alone decides whether \p CBR is rewritten, so a void or unused
/// callbr, which is processed only for its rewrite, is never left with split
/// edges and no landingpads.
static bool hasIndirectRegisterOutput(const CallBrInst *CBR,
                                      const TargetLowering &TLI) {
  // A callbr can also call an intrinsic, such as llvm.amdgcn.kill, which has
  // no constraints.
  if (!CBR->isInlineAsm())
    return false;

  TargetLowering::AsmOperandInfoVector Constraints = parseConstraints(CBR, TLI);
  unsigned ArgNo = 0;

  for (TargetLowering::AsmOperandInfo &OpInfo : Constraints) {
    if (!OpInfo.hasArg())
      continue;

    if (getDirectOutputType(CBR, ArgNo, OpInfo, TLI))
      return true;

    ++ArgNo;
  }

  return false;
}

/// Return \p Piece, the constraint of \p OpInfo, an indirect output that
/// becomes direct, without its '*'. ISel picks a register class for "X" by the
/// type of the operand, which a direct output doesn't have, so "X" becomes the
/// code that ISel picked.
static std::string
getDirectConstraint(StringRef Piece,
                    const TargetLowering::AsmOperandInfo &OpInfo) {
  // The '*' always comes right after the '='.
  assert(Piece.starts_with("=*") && "Unexpected indirect output syntax");
  StringRef Rest = Piece.drop_front(2);
  if (OpInfo.Codes.size() != 1 || OpInfo.Codes.front() != "X")
    return ("=" + Rest).str();

  assert(Rest.ends_with("X") && "Unexpected \"X\" output syntax");
  return ("=" + Rest.drop_back() + OpInfo.ConstraintCode).str();
}

/// Create a callbr like \p CBR with \p Builder, but with \p CBR's indirect
/// register outputs (see getDirectOutputType) made direct. \p StoreArgNos gets
/// an entry for each element of the new result: the argument of \p CBR whose
/// pointer the element is stored through, or std::nullopt for one of \p CBR's
/// direct outputs.
///
/// The constraints stay where they are, with only the '*' dropped from the
/// rewritten ones (and "X" replaced), so a tied input ("0") and an operand
/// reference ("$0") in the asm string still name the same operand. The new
/// result has one element per direct output in constraint order, so a
/// rewritten output can sit between old ones.
static CallBrInst *createDirectOutputCallBr(
    IRBuilderBase &Builder, CallBrInst *CBR, const TargetLowering &TLI,
    SmallVectorImpl<std::optional<unsigned>> &StoreArgNos) {
  TargetLowering::AsmOperandInfoVector Constraints = parseConstraints(CBR, TLI);

  // Each piece of the constraint string goes with the AsmOperandInfo at the
  // same index.
  auto *IA = cast<InlineAsm>(CBR->getCalledOperand());
  SmallVector<StringRef, 8> Pieces;
  SplitString(IA->getConstraintString(), Pieces, ",");
  assert(Pieces.size() == Constraints.size() &&
         "Constraint string doesn't match its parsed constraints");

  const AttributeList &Attrs = CBR->getAttributes();
  Type *OldRetTy = CBR->getType();
  SmallVector<Type *, 4> RetTys;
  SmallVector<Value *, 8> Args;
  SmallVector<Type *, 8> ArgTys;
  SmallVector<AttributeSet, 8> ArgAttrs;
  SmallVector<std::string, 8> NewPieces;
  unsigned NumOldOutputs = 0;
  unsigned ArgNo = 0;

  for (auto [OpInfo, Piece] : llvm::zip_equal(Constraints, Pieces)) {
    NewPieces.push_back(Piece.str());

    // Outputs that were already direct keep their order in the new result.
    if (OpInfo.Type == InlineAsm::isOutput && !OpInfo.isIndirect) {
      RetTys.push_back(isa<StructType>(OldRetTy)
                           ? OldRetTy->getStructElementType(NumOldOutputs++)
                           : OldRetTy);
      StoreArgNos.push_back(std::nullopt);
      continue;
    }

    // Labels and clobbers take no argument. Indirect outputs and inputs do.
    if (!OpInfo.hasArg())
      continue;

    if (Type *Ty = getDirectOutputType(CBR, ArgNo, OpInfo, TLI)) {
      NewPieces.back() = getDirectConstraint(Piece, OpInfo);
      RetTys.push_back(Ty);
      StoreArgNos.push_back(ArgNo);
    } else {
      Value *Arg = CBR->getArgOperand(ArgNo);
      Args.push_back(Arg);
      ArgTys.push_back(Arg->getType());
      ArgAttrs.push_back(Attrs.getParamAttrs(ArgNo));
    }

    ++ArgNo;
  }

  assert(Args.size() < CBR->arg_size() &&
         "No indirect register output to make direct");

  LLVMContext &Ctx = CBR->getContext();
  Type *NewRetTy =
      RetTys.size() == 1 ? RetTys.front() : StructType::get(Ctx, RetTys);
  FunctionType *FTy = FunctionType::get(NewRetTy, ArgTys, /*isVarArg=*/false);
  InlineAsm *NewAsm = InlineAsm::get(
      FTy, IA->getAsmString(), join(NewPieces, ","), IA->hasSideEffects(),
      IA->isAlignStack(), IA->getDialect(), IA->canThrow());

  SmallVector<OperandBundleDef, 1> Bundles;
  CBR->getOperandBundlesAsDefs(Bundles);

  CallBrInst *NewCBR =
      Builder.CreateCallBr(FTy, NewAsm, CBR->getDefaultDest(),
                           CBR->getIndirectDests(), Args, Bundles);
  NewCBR->takeName(CBR);
  NewCBR->setCallingConv(CBR->getCallingConv());

  // The return attributes described the old result, so they're dropped. The
  // function attributes stay: the asm no longer writes through the pointers,
  // so any memory effects they state are now an over-approximation.
  NewCBR->setAttributes(
      AttributeList::get(Ctx, Attrs.getFnAttrs(), AttributeSet(), ArgAttrs));
  NewCBR->copyMetadata(*CBR);
  return NewCBR;
}

/// Return element \p Idx of \p Result, a callbr's result, which is \p Result
/// itself when the callbr has a single output.
static Value *getElement(IRBuilderBase &Builder, Value *Result, unsigned Idx) {
  if (!isa<StructType>(Result->getType()))
    return Result;
  return Builder.CreateExtractValue(Result, Idx);
}

/// Rebuild a result of type \p OldRetTy from \p NewResult, the result of the
/// callbr that createDirectOutputCallBr made with \p StoreArgNos. A rewritten
/// output can sit between the old direct outputs in the new result, so a
/// struct is rebuilt element by element.
static Value *rebuildOldResult(IRBuilderBase &Builder, Value *NewResult,
                               Type *OldRetTy,
                               ArrayRef<std::optional<unsigned>> StoreArgNos) {
  Value *OldResult = PoisonValue::get(OldRetTy);
  unsigned OldIdx = 0;

  for (auto [NewIdx, ArgNo] : enumerate(StoreArgNos)) {
    // A rewritten output isn't part of the old result.
    if (ArgNo)
      continue;

    // The old result is a single direct output, or a struct of them.
    Value *Elt = getElement(Builder, NewResult, NewIdx);
    if (!isa<StructType>(OldRetTy))
      return Elt;

    OldResult = Builder.CreateInsertValue(OldResult, Elt, OldIdx++);
  }

  return OldResult;
}

/// In \p Succ, a successor of \p NewCBR, read \p NewCBR's result with a new
/// landingpad, store the rewritten outputs through \p OldCBR's pointers (see
/// createDirectOutputCallBr for \p StoreArgNos), and give the users of
/// \p OldCBR's landingpad there, if it has one, the old result.
static void rewriteLandingPad(IRBuilderBase &Builder, BasicBlock *Succ,
                              const CallBrInst *OldCBR, CallBrInst *NewCBR,
                              ArrayRef<std::optional<unsigned>> StoreArgNos) {
  // A callbr whose result is void or unused got no landingpads before the
  // rewrite, so Succ can still start with PHIs. Each has a single entry, since
  // the callbr's block is Succ's only predecessor. Fold them away: the new
  // landingpad must be the first instruction in the block.
  FoldSingleEntryPHINodes(Succ);

  auto *OldLP = dyn_cast<IntrinsicInst>(&Succ->front());
  if (OldLP && (OldLP->getIntrinsicID() != Intrinsic::callbr_landingpad ||
                OldLP->getArgOperand(0) != OldCBR))
    OldLP = nullptr;

  Builder.SetInsertPoint(Succ->getFirstInsertionPt());
  CallInst *NewLP = Builder.CreateIntrinsicWithoutFolding(
      NewCBR->getType(), Intrinsic::callbr_landingpad, {NewCBR});

  // ISel's store after a call's asm assumes the ABI alignment of the type that
  // the pointer points to, so match it. That can be less than the integer that
  // replaces an aggregate needs.
  const DataLayout &DL = OldCBR->getDataLayout();
  for (auto [Idx, ArgNo] : enumerate(StoreArgNos))
    if (ArgNo)
      Builder.CreateAlignedStore(
          getElement(Builder, NewLP, Idx), OldCBR->getArgOperand(*ArgNo),
          DL.getABITypeAlign(OldCBR->getParamElementType(*ArgNo)));

  if (!OldLP)
    return;

  OldLP->replaceAllUsesWith(
      rebuildOldResult(Builder, NewLP, OldCBR->getType(), StoreArgNos));
  OldLP->eraseFromParent();
}

/// Replace \p CBR, which must have an indirect register output (see
/// hasIndirectRegisterOutput), with a callbr whose indirect register outputs
/// are direct outputs, and store each one through its old pointer at the top
/// of every successor. Returns the new callbr.
///
/// This runs after the edges are split and the landingpads are in, so each
/// successor has the callbr's block as its only predecessor, and the only users
/// of \p CBR are the landingpads at the successors' tops. Each successor is
/// then rewritten on its own, with no SSA updating.
static CallBrInst *rewriteIndirectRegisterOutputs(CallBrInst *CBR,
                                                  const TargetLowering &TLI) {
  // Build the new callbr just before the old one. The block briefly has two
  // terminators, until the old callbr is erased below.
  IRBuilder<> Builder(CBR);
  SmallVector<std::optional<unsigned>, 4> StoreArgNos;
  CallBrInst *NewCBR = createDirectOutputCallBr(Builder, CBR, TLI, StoreArgNos);

  // After the split, no two successors are the same block.
  for (BasicBlock *Succ : NewCBR->successors())
    rewriteLandingPad(Builder, Succ, CBR, NewCBR, StoreArgNos);

  assert(CBR->use_empty() && "A use of the old callbr outside a landingpad");
  CBR->eraseFromParent();
  return NewCBR;
}

static bool processCallBrInst(Function &F, CallBrInst *CBR, DominatorTree *DT,
                              const TargetLowering &TLI) {
  bool Changed = false;

  Changed |= splitCriticalEdges(CBR, DT);

  // A callbr with an unused result is here only for an indirect register
  // output to rewrite, which needs no landingpads of the old type.
  if (!CBR->use_empty()) {
    insertIntrinsicCalls(CBR, *DT);
    Changed = true;
  }

  if (hasIndirectRegisterOutput(CBR, TLI)) {
    CBR = rewriteIndirectRegisterOutputs(CBR, TLI);
    Changed = true;
  }

#ifndef NDEBUG
  if (Changed) {
    for (const BasicBlock *Succ : CBR->successors()) {
      const auto *II = dyn_cast<IntrinsicInst>(&Succ->front());
      assert(II && II->getIntrinsicID() == Intrinsic::callbr_landingpad &&
             "Successors of a callbr must be a callbr landingpad!");
    }
  }
#endif

  return Changed;
}

/// Erase the llvm.callbr.landingpads that already read \p CBR, such as those
/// that an earlier run of this pass put in, and give their users \p CBR,
/// which is the same value. Splitting the edges can give such a landingpad's
/// block other predecessors, so the landingpads are all put back afresh.
/// Returns true if any was erased.
static bool eraseLandingPads(CallBrInst *CBR) {
  SmallVector<IntrinsicInst *, 2> LandingPads;
  for (User *U : CBR->users())
    if (auto *II = dyn_cast<IntrinsicInst>(U))
      if (II->getIntrinsicID() == Intrinsic::callbr_landingpad)
        LandingPads.push_back(II);

  for (IntrinsicInst *LandingPad : LandingPads) {
    LandingPad->replaceAllUsesWith(CBR);
    LandingPad->eraseFromParent();
  }

  return !LandingPads.empty();
}

/// If \p CBR's output is unused, kill the locations of the debug records that
/// describe it. They aren't uses, so a callbr whose output only they refer to
/// counts as unused and gets no landingpads: adding them for debug info alone
/// would let -g change codegen. The asm is a terminator, so the callbr's value
/// is gone in every successor, and there's nothing left to describe.
/// Returns true if any record changed.
static bool killDbgOnlyUses(CallBrInst *CBR) {
  if (CBR->getType()->isVoidTy() || !CBR->use_empty())
    return false;

  SmallVector<DbgVariableRecord *, 4> DVRs;

  findDbgUsers(CBR, DVRs);
  for (DbgVariableRecord *DVR : DVRs)
    DVR->setKillLocation();

  return !DVRs.empty();
}

/// Return true if \p CBR's outputs need landingpads, or it has an indirect
/// register output to rewrite, which needs landingpads even when \p CBR is
/// void.
static bool needsLandingPads(const CallBrInst *CBR, const TargetLowering &TLI) {
  return !CBR->use_empty() || hasIndirectRegisterOutput(CBR, TLI);
}

/// Return the callbrs that need landingpads (see needsLandingPads). Sets
/// \p Changed if landingpads were erased, or the debug records of an unused
/// callbr were killed, along the way.
static SmallVector<CallBrInst *, 2>
findCallBrs(Function &F, const TargetLowering &TLI, bool &Changed) {
  SmallVector<CallBrInst *, 2> CBRs;
  for (BasicBlock &BB : F) {
    auto *CBR = dyn_cast<CallBrInst>(BB.getTerminator());
    if (!CBR)
      continue;

    Changed |= eraseLandingPads(CBR);
    Changed |= killDbgOnlyUses(CBR);
    if (needsLandingPads(CBR, TLI))
      CBRs.push_back(CBR);
  }

  return CBRs;
}

static bool runImpl(Function &F, ArrayRef<CallBrInst *> CBRs, DominatorTree *DT,
                    const TargetLowering &TLI) {
  bool Changed = false;

  for (CallBrInst *CBR : CBRs) {
    // Processing an earlier callbr folds the single-entry PHIs in its
    // successors, which can delete the last use of this one, e.g. a dead PHI
    // that read it. It's then left as findCallBrs() leaves an unused callbr,
    // with its edges unsplit and no landingpads.
    Changed |= killDbgOnlyUses(CBR);
    if (needsLandingPads(CBR, TLI))
      Changed |= processCallBrInst(F, CBR, DT, TLI);
  }

  return Changed;
}

bool InlineAsmPrepare::runOnFunction(Function &F) {
  const TargetMachine &TM =
      getAnalysis<TargetPassConfig>().getTM<TargetMachine>();
  const TargetLowering &TLI = *TM.getSubtargetImpl(F)->getTargetLowering();

  bool Changed = false;
  SmallVector<CallBrInst *, 2> CBRs = findCallBrs(F, TLI, Changed);
  if (CBRs.empty())
    return Changed;

  // It's highly likely that most programs do not contain CallBrInsts. Follow a
  // similar pattern from SafeStackLegacyPass::runOnFunction to reuse previous
  // domtree analysis if available, otherwise compute it lazily. This avoids
  // forcing Dominator Tree Construction at -O0 for programs that likely do not
  // contain CallBrInsts. It does pessimize programs with callbr at higher
  // optimization levels, as the DominatorTree created here is not reused by
  // subsequent passes.
  DominatorTree *DT;
  std::optional<DominatorTree> LazilyComputedDomTree;
  if (auto *DTWP = getAnalysisIfAvailable<DominatorTreeWrapperPass>())
    DT = &DTWP->getDomTree();
  else {
    LazilyComputedDomTree.emplace(F);
    DT = &*LazilyComputedDomTree;
  }

  return runImpl(F, CBRs, DT, TLI) || Changed;
}

PreservedAnalyses InlineAsmPreparePass::run(Function &F,
                                            FunctionAnalysisManager &FAM) {
  const TargetLowering &TLI = *TM->getSubtargetImpl(F)->getTargetLowering();

  bool Changed = false;
  SmallVector<CallBrInst *, 2> CBRs = findCallBrs(F, TLI, Changed);
  if (!CBRs.empty())
    Changed |= runImpl(F, CBRs, &FAM.getResult<DominatorTreeAnalysis>(F), TLI);

  if (Changed) {
    PreservedAnalyses PA;
    PA.preserve<DominatorTreeAnalysis>();
    return PA;
  }

  return PreservedAnalyses::all();
}
