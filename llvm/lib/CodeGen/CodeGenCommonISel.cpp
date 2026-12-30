//===-- CodeGenCommonISel.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines common utilies that are shared between SelectionDAG and
// GlobalISel frameworks.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/CodeGenCommonISel.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/BranchProbabilityInfo.h"
#include "llvm/Analysis/OptimizationRemarkEmitter.h"
#include "llvm/CodeGen/Analysis.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Instruction.h"

#define DEBUG_TYPE "codegen-common"

using namespace llvm;

/// Add a successor MBB to ParentMBB< creating a new MachineBB for BB if SuccMBB
/// is 0.
MachineBasicBlock *
StackProtectorDescriptor::addSuccessorMBB(
    const BasicBlock *BB, MachineBasicBlock *ParentMBB, bool IsLikely,
    MachineBasicBlock *SuccMBB) {
  // If SuccBB has not been created yet, create it.
  if (!SuccMBB) {
    MachineFunction *MF = ParentMBB->getParent();
    MachineFunction::iterator BBI(ParentMBB);
    SuccMBB = MF->CreateMachineBasicBlock(BB);
    MF->insert(++BBI, SuccMBB);
  }
  // Add it as a successor of ParentMBB.
  ParentMBB->addSuccessor(
      SuccMBB, BranchProbabilityInfo::getBranchProbStackProtector(IsLikely));
  return SuccMBB;
}

/// Given that the input MI is before a partial terminator sequence TSeq, return
/// true if M + TSeq also a partial terminator sequence.
///
/// A Terminator sequence is a sequence of MachineInstrs which at this point in
/// lowering copy vregs into physical registers, which are then passed into
/// terminator instructors so we can satisfy ABI constraints. A partial
/// terminator sequence is an improper subset of a terminator sequence (i.e. it
/// may be the whole terminator sequence).
static bool MIIsInTerminatorSequence(const MachineInstr &MI,
                                     const TargetInstrInfo &TII) {
  // If we do not have a copy or an implicit def, we return true if and only if
  // MI is a debug value.
  if (!MI.isCopy() && !MI.isImplicitDef()) {
    // Sometimes DBG_VALUE MI sneak in between the copies from the vregs to the
    // physical registers if there is debug info associated with the terminator
    // of our mbb. We want to include said debug info in our terminator
    // sequence, so we return true in that case.
    if (MI.isDebugInstr())
      return true;

    // For GlobalISel, we may have extension instructions for arguments within
    // copy sequences. Allow these.
    switch (MI.getOpcode()) {
    case TargetOpcode::G_TRUNC:
    case TargetOpcode::G_ZEXT:
    case TargetOpcode::G_ANYEXT:
    case TargetOpcode::G_SEXT:
    case TargetOpcode::G_MERGE_VALUES:
    case TargetOpcode::G_UNMERGE_VALUES:
    case TargetOpcode::G_CONCAT_VECTORS:
    case TargetOpcode::G_BUILD_VECTOR:
    case TargetOpcode::G_EXTRACT:
      return true;
    default:
      return TII.canOccurInTerminatorSequence(MI);
    }
  }

  // We have left the terminator sequence if we are not doing one of the
  // following:
  //
  // 1. Copying a vreg into a physical register.
  // 2. Copying a vreg into a vreg.
  // 3. Defining a register via an implicit def.

  // OPI should always be a register definition...
  MachineInstr::const_mop_iterator OPI = MI.operands_begin();
  if (!OPI->isReg() || !OPI->isDef())
    return false;

  // Defining any register via an implicit def is always ok.
  if (MI.isImplicitDef())
    return true;

  // Grab the copy source...
  MachineInstr::const_mop_iterator OPI2 = OPI;
  ++OPI2;
  assert(OPI2 != MI.operands_end()
         && "Should have a copy implying we should have 2 arguments.");

  // Make sure that the copy dest is not a vreg when the copy source is a
  // physical register.
  if (!OPI2->isReg() ||
      (!OPI->getReg().isPhysical() && OPI2->getReg().isPhysical()))
    return false;

  return true;
}

/// Find the split point at which to splice the end of BB into its success stack
/// protector check machine basic block.
///
/// On many platforms, due to ABI constraints, terminators, even before register
/// allocation, use physical registers. This creates an issue for us since
/// physical registers at this point can not travel across basic
/// blocks. Luckily, selectiondag always moves physical registers into vregs
/// when they enter functions and moves them through a sequence of copies back
/// into the physical registers right before the terminator creating a
/// ``Terminator Sequence''. This function is searching for the beginning of the
/// terminator sequence so that we can ensure that we splice off not just the
/// terminator, but additionally the copies that move the vregs into the
/// physical registers.
MachineBasicBlock::iterator
llvm::findSplitPointForStackProtector(MachineBasicBlock *BB,
                                      const TargetInstrInfo &TII) {
  MachineBasicBlock::iterator SplitPoint = BB->getFirstTerminator();
  if (SplitPoint == BB->begin())
    return SplitPoint;

  MachineBasicBlock::iterator Start = BB->begin();
  MachineBasicBlock::iterator Previous = SplitPoint;
  do {
    --Previous;
  } while (Previous != Start && Previous->isDebugInstr());

  if (TII.isTailCall(*SplitPoint) &&
      Previous->getOpcode() == TII.getCallFrameDestroyOpcode()) {
    // Call frames cannot be nested, so if this frame is describing the tail
    // call itself, then we must insert before the sequence even starts. For
    // example:
    //     <split point>
    //     ADJCALLSTACKDOWN ...
    //     <Moves>
    //     ADJCALLSTACKUP ...
    //     TAILJMP somewhere
    // On the other hand, it could be an unrelated call in which case this tail
    // call has no register moves of its own and should be the split point. For
    // example:
    //     ADJCALLSTACKDOWN
    //     CALL something_else
    //     ADJCALLSTACKUP
    //     <split point>
    //     TAILJMP somewhere
    do {
      --Previous;
      if (Previous->isCall())
        return SplitPoint;
    } while(Previous->getOpcode() != TII.getCallFrameSetupOpcode());

    return Previous;
  }

  while (MIIsInTerminatorSequence(*Previous, TII)) {
    SplitPoint = Previous;
    if (Previous == Start)
      break;
    --Previous;
  }

  return SplitPoint;
}

FPClassTest llvm::invertFPClassTestIfSimpler(FPClassTest Test, bool UseFCmp) {
  FPClassTest InvertedTest = ~Test;

  // Pick the direction with fewer tests
  // TODO: Handle more combinations of cases that can be handled together
  switch (static_cast<unsigned>(InvertedTest)) {
  case fcNan:
  case fcSNan:
  case fcQNan:
  case fcInf:
  case fcPosInf:
  case fcNegInf:
  case fcNormal:
  case fcPosNormal:
  case fcNegNormal:
  case fcSubnormal:
  case fcPosSubnormal:
  case fcNegSubnormal:
  case fcZero:
  case fcPosZero:
  case fcNegZero:
  case fcFinite:
  case fcPosFinite:
  case fcNegFinite:
  case fcZero | fcNan:
  case fcSubnormal | fcZero:
  case fcSubnormal | fcZero | fcNan:
    return InvertedTest;
  case fcInf | fcNan:
  case fcPosInf | fcNan:
  case fcNegInf | fcNan:
    // If we're trying to use fcmp, we can take advantage of the nan check
    // behavior of the compare (but this is more instructions in the integer
    // expansion).
    return UseFCmp ? InvertedTest : fcNone;
  default:
    return fcNone;
  }

  llvm_unreachable("covered FPClassTest");
}

static MachineOperand *getSalvageOpsForCopy(const MachineRegisterInfo &MRI,
                                            MachineInstr &Copy) {
  assert((Copy.getOpcode() == TargetOpcode::COPY ||
          Copy.getOpcode() == TargetOpcode::G_BITCAST) &&
         "Must be a COPY or G_BITCAST");

  return &Copy.getOperand(1);
}

static MachineOperand *getSalvageOpsForTrunc(const MachineRegisterInfo &MRI,
                                            MachineInstr &Trunc,
                                            SmallVectorImpl<uint64_t> &Ops) {
  assert(Trunc.getOpcode() == TargetOpcode::G_TRUNC && "Must be a G_TRUNC");

  const auto FromLLT = MRI.getType(Trunc.getOperand(1).getReg());
  const auto ToLLT = MRI.getType(Trunc.defs().begin()->getReg());

  // TODO: Support non-scalar types.
  if (!FromLLT.isScalar()) {
    return nullptr;
  }

  auto ExtOps = DIExpression::getExtOps(FromLLT.getSizeInBits(),
                                        ToLLT.getSizeInBits(), false);
  Ops.append(ExtOps.begin(), ExtOps.end());
  return &Trunc.getOperand(1);
}

static MachineOperand *salvageDebugInfoImpl(const MachineRegisterInfo &MRI,
                                            MachineInstr &MI,
                                            SmallVectorImpl<uint64_t> &Ops) {
  switch (MI.getOpcode()) {
  case TargetOpcode::G_TRUNC:
    return getSalvageOpsForTrunc(MRI, MI, Ops);
  case TargetOpcode::COPY:
  case TargetOpcode::G_BITCAST:
    return getSalvageOpsForCopy(MRI, MI);
  default:
    return nullptr;
  }
}

/// Replace \p DbgMI, which describes the result of \p Merge, a G_MERGE_VALUES,
/// G_BUILD_VECTOR or G_CONCAT_VECTORS, with one fragment debug value per
/// source.
static void salvageMergeLike(const MachineRegisterInfo &MRI,
                             MachineInstr &Merge, MachineInstr &DbgMI) {
  const DIExpression *Expr = DbgMI.getDebugExpression();
  if (DbgMI.getNumDebugOperands() != 1 || !Expr->isSingleLocationExpression() ||
      Expr->isComplex())
    return;

  // Fragments have constant bit offsets and sizes, so a scalable vector cannot
  // be split until the debug-info format have support for scalable vectors.
  TypeSize Size = MRI.getType(Merge.getOperand(0).getReg()).getSizeInBits();
  if (Size.isScalable())
    return;
  unsigned VecSize = Size.getFixedValue();
  // A fragment narrower than the value is described by the low bits of the
  // value, so the sources past its end are dropped and the last one is cut.
  // A value narrower than what it describes, such as one member of an
  // aggregate, does not say which bits it holds.
  unsigned End = VecSize;
  if (auto Fragment = Expr->getFragmentInfo()) {
    if (VecSize < Fragment->SizeInBits)
      return;
    End = Fragment->SizeInBits;
  } else if (auto VarSize = DbgMI.getDebugVariable()->getSizeInBits()) {
    if (VecSize != *VarSize)
      return;
  }

  // FIXME: On big-endian targets the start of a vector does not hold its low
  // bits, so a fragment narrower than the value would need its own offset
  // mapping.
  const bool IsBigEndian = Merge.getMF()->getDataLayout().isBigEndian();
  if (IsBigEndian && End < VecSize)
    return;

  // Fragment offsets follow memory order. The sources of a G_MERGE_VALUES are
  // low bits first, so on big-endian their offsets are mirrored.
  const bool Mirror =
      IsBigEndian && Merge.getOpcode() == TargetOpcode::G_MERGE_VALUES;

  unsigned EltSize = VecSize / (Merge.getNumOperands() - 1);
  SmallVector<DIExpression *, 8> FragExprs;
  for (unsigned Offset = 0; Offset < End; Offset += EltSize) {
    unsigned FragOffset = Mirror ? VecSize - Offset - EltSize : Offset;
    auto FragExpr = DIExpression::createFragmentExpression(
        Expr, FragOffset, std::min(EltSize, End - Offset));
    if (!FragExpr)
      return;
    FragExprs.push_back(*FragExpr);
  }

  MachineBasicBlock &MBB = *DbgMI.getParent();
  MachineFunction &MF = *MBB.getParent();
  for (unsigned I = FragExprs.size() - 1; I != 0; --I) {
    MachineInstr *NewMI = MF.CloneMachineInstr(&DbgMI);
    NewMI->getDebugOperand(0).setReg(Merge.getOperand(I + 1).getReg());
    NewMI->getDebugExpressionOp().setMetadata(FragExprs[I]);
    MBB.insertAfter(DbgMI.getIterator(), NewMI);
    LLVM_DEBUG(dbgs() << "SALVAGE: " << *NewMI << '\n');
  }
  DbgMI.getDebugOperand(0).setReg(Merge.getOperand(1).getReg());
  DbgMI.getDebugExpressionOp().setMetadata(FragExprs[0]);
  LLVM_DEBUG(dbgs() << "SALVAGE: " << DbgMI << '\n');
}

void llvm::salvageDebugInfoForDbgValue(const MachineRegisterInfo &MRI,
                                       MachineInstr &MI,
                                       ArrayRef<MachineOperand *> DbgUsers) {
  // These are arbitrary chosen limits on the maximum number of values and the
  // maximum size of a debug expression we can salvage up to, used for
  // performance reasons.
  const unsigned MaxExpressionSize = 128;

  SmallPtrSet<MachineInstr *, 4> Visited;
  for (auto *DefMO : DbgUsers) {
    MachineInstr *DbgMI = DefMO->getParent();
    // A DBG_VALUE_LIST may use the salvaged register in several location
    // operands; all of them are rewritten the first time it is seen.
    if (!Visited.insert(DbgMI).second)
      continue;
    if (DbgMI->isIndirectDebugValue()) {
      continue;
    }

    Register Reg = DefMO->getReg();
    assert(DbgMI->hasDebugOperandForReg(Reg) &&
           "Must use salvaged instruction as its location");

    switch (MI.getOpcode()) {
    case TargetOpcode::G_MERGE_VALUES:
    case TargetOpcode::G_BUILD_VECTOR:
    case TargetOpcode::G_CONCAT_VECTORS:
      assert(DbgMI->isDebugValue() &&
             "Must be either DBG_VALUE or DBG_VALUE_LIST");
      salvageMergeLike(MRI, MI, *DbgMI);
      continue;
    default:
      break;
    }

    const DIExpression *SalvagedExpr = DbgMI->getDebugExpression();

    SmallVector<uint64_t, 16> Ops;
    auto Op0 = salvageDebugInfoImpl(MRI, MI, Ops);
    if (!Op0)
      continue;

    SmallVector<MachineOperand *, 2> LocMOs(
        make_pointer_range(DbgMI->getDebugOperandsForReg(Reg)));
    for (MachineOperand *LocMO : LocMOs)
      SalvagedExpr = DIExpression::appendOpsToArg(
          SalvagedExpr, Ops, DbgMI->getDebugOperandIndex(LocMO), true);

    bool IsValidSalvageExpr =
        SalvagedExpr->getNumElements() <= MaxExpressionSize;
    if (IsValidSalvageExpr) {
      for (MachineOperand *LocMO : LocMOs) {
        LocMO->setReg(Op0->getReg());
        LocMO->setSubReg(Op0->getSubReg());
      }
      DbgMI->getDebugExpressionOp().setMetadata(SalvagedExpr);

      LLVM_DEBUG(dbgs() << "SALVAGE: " << *DbgMI << '\n');
    }
  }
}

void llvm::reportTailCallLowering(OptimizationRemarkEmitter &ORE,
                                  const char *PassName, const CallBase &CB,
                                  const TargetMachine &TM,
                                  bool LoweredAsTailCall) {
  if (!ORE.enabled())
    return;

  // The 'tail' marker only promises that the callee doesn't access the
  // caller's stack, so most calls carry it. Only the ones in tail call position
  // are actually considered for tail calls, so only report on those.
  if (!LoweredAsTailCall && (!CB.isTailCall() || !isInTailCallPosition(CB, TM)))
    return;

  auto DescribeCall = [&CB](DiagnosticInfoOptimizationBase &R) {
    if (const Function *Callee = CB.getCalledFunction())
      R << "call to '" << ore::NV("Callee", Callee) << "'";
    else
      R << "indirect call";
  };

  if (LoweredAsTailCall) {
    OptimizationRemark R(PassName, "TailCall", &CB);
    DescribeCall(R);
    ORE.emit(R << " lowered as a tail call");
  } else {
    OptimizationRemarkMissed R(PassName, "NoTailCall", &CB);
    DescribeCall(R);
    ORE.emit(R << " in tail position could not be lowered as a tail call");
  }
}
