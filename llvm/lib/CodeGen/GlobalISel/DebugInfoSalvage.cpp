//===- DebugInfoSalvage.cpp - Salvage debug info of erased GMIR -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This file implements salvaging of debug values whose location is defined by
/// a generic machine instruction that is about to be erased.
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/GlobalISel/Utils.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "globalisel-salvage"

using namespace llvm;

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

/// Replace \p DbgMI, which describes the result of \p BuildVector, with one
/// fragment debug value per vector element.
static void salvageBuildVector(const MachineRegisterInfo &MRI,
                               MachineInstr &BuildVector, MachineInstr &DbgMI) {
  const DIExpression *Expr = DbgMI.getDebugExpression();
  if (DbgMI.getNumDebugOperands() != 1 || !Expr->isSingleLocationExpression() ||
      Expr->isComplex())
    return;

  unsigned VecSize = MRI.getType(BuildVector.getOperand(0).getReg())
                         .getSizeInBits()
                         .getFixedValue();
  if (auto Fragment = Expr->getFragmentInfo()) {
    if (VecSize > Fragment->SizeInBits)
      return;
  } else if (auto VarSize = DbgMI.getDebugVariable()->getSizeInBits()) {
    if (VecSize > *VarSize)
      return;
  }

  unsigned NumElts = BuildVector.getNumOperands() - 1;
  unsigned EltSize = VecSize / NumElts;
  SmallVector<DIExpression *, 8> FragExprs;
  for (unsigned I = 0; I != NumElts; ++I) {
    auto FragExpr =
        DIExpression::createFragmentExpression(Expr, I * EltSize, EltSize);
    if (!FragExpr)
      return;
    FragExprs.push_back(*FragExpr);
  }

  MachineBasicBlock &MBB = *DbgMI.getParent();
  MachineFunction &MF = *MBB.getParent();
  for (unsigned I = NumElts - 1; I != 0; --I) {
    MachineInstr *NewMI = MF.CloneMachineInstr(&DbgMI);
    NewMI->getDebugOperand(0).setReg(BuildVector.getOperand(I + 1).getReg());
    NewMI->getDebugExpressionOp().setMetadata(FragExprs[I]);
    MBB.insertAfter(DbgMI.getIterator(), NewMI);
    LLVM_DEBUG(dbgs() << "SALVAGE: " << *NewMI << '\n');
  }
  DbgMI.getDebugOperand(0).setReg(BuildVector.getOperand(1).getReg());
  DbgMI.getDebugExpressionOp().setMetadata(FragExprs[0]);
  LLVM_DEBUG(dbgs() << "SALVAGE: " << DbgMI << '\n');
}

static void salvageDebugInfoForDbgValue(const MachineRegisterInfo &MRI,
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

    if (MI.getOpcode() == TargetOpcode::G_BUILD_VECTOR) {
      assert(DbgMI->isDebugValue() &&
             "Must be either DBG_VALUE or DBG_VALUE_LIST");
      salvageBuildVector(MRI, MI, *DbgMI);
      continue;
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

void llvm::salvageDebugInfo(const MachineRegisterInfo &MRI, MachineInstr &MI) {
  for (auto &Def : MI.defs()) {
    assert(Def.isReg() && "Must be a reg");

    SmallVector<MachineOperand *, 16> DbgUsers;
    for (auto &MOUse : MRI.use_operands(Def.getReg())) {
      MachineInstr *DbgValue = MOUse.getParent();
      // Ignore partially formed DBG_VALUEs (a complete one has 4 operands:
      // location, offset, variable and expression).
      if (!DbgValue->isDebugValueList() &&
          !(DbgValue->isNonListDebugValue() && DbgValue->getNumOperands() == 4))
        continue;
      DbgUsers.push_back(&MOUse);
    }

    if (!DbgUsers.empty()) {
      salvageDebugInfoForDbgValue(MRI, MI, DbgUsers);
    }

    // MI is about to go away, so whatever could not be salvaged would be left
    // referring to a register without a definition.
    MRI.markUsesInDebugValueAsUndef(Def.getReg());
  }
}
