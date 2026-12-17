//===-- WebAssemblyRemoveZeroLocalSets.cpp - Remove zero local sets -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file removes local.set and local.tee instructions that write a local's
/// initial value (zero, or null for references) to a local that still holds
/// it on every path. It runs after WebAssemblyExplicitLocals.
///
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/WebAssemblyMCTargetDesc.h"
#include "WebAssembly.h"
#include "WebAssemblyMachineFunctionInfo.h"
#include "WebAssemblyUtilities.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Analysis.h"
using namespace llvm;

#define DEBUG_TYPE "wasm-remove-zero-local-sets"

namespace {
class WebAssemblyRemoveZeroLocalSetsLegacy final : public MachineFunctionPass {
  StringRef getPassName() const override {
    return "WebAssembly Remove Zero Local Sets";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;

public:
  static char ID; // Pass identification, replacement for typeid
  WebAssemblyRemoveZeroLocalSetsLegacy() : MachineFunctionPass(ID) {}
};
} // end anonymous namespace

char WebAssemblyRemoveZeroLocalSetsLegacy::ID = 0;
INITIALIZE_PASS(WebAssemblyRemoveZeroLocalSetsLegacy, DEBUG_TYPE,
                "Remove writes of a local's initial value", false, false)

FunctionPass *llvm::createWebAssemblyRemoveZeroLocalSetsLegacyPass() {
  return new WebAssemblyRemoveZeroLocalSetsLegacy();
}

/// Whether D produces the value a non-parameter local starts with: all-zero
/// bits for numbers and vectors, null for references.
static bool isLocalInitValue(const MachineInstr &D) {
  switch (D.getOpcode()) {
  case WebAssembly::CONST_I32:
  case WebAssembly::CONST_I64:
  case WebAssembly::CONST_F32:
  case WebAssembly::CONST_F64:
  case WebAssembly::CONST_V128_I8x16:
  case WebAssembly::CONST_V128_I16x8:
  case WebAssembly::CONST_V128_I32x4:
  case WebAssembly::CONST_V128_I64x2:
  case WebAssembly::CONST_V128_F32x4:
  case WebAssembly::CONST_V128_F64x2:
    // Operand 0 is the result; the rest are the value or its lanes. A float
    // must be +0.0, since -0.0 has the sign bit set.
    return llvm::all_of(llvm::drop_begin(D.explicit_operands()),
                        [](const MachineOperand &MO) {
                          if (MO.isImm())
                            return MO.getImm() == 0;
                          if (MO.isFPImm())
                            return MO.getFPImm()->getValueAPF().isPosZero();
                          return false;
                        });
  case WebAssembly::REF_NULL_FUNCREF:
  case WebAssembly::REF_NULL_EXTERNREF:
  case WebAssembly::REF_NULL_EXNREF:
    return true;
  default:
    return false;
  }
}

/// If MI writes a local, set Local to its index and InitDef to the instruction
/// defining the value written if that value is the local's initial value (see
/// isLocalInitValue), else nullptr.
static bool writesLocal(const MachineInstr &MI, const MachineRegisterInfo &MRI,
                        unsigned &Local, MachineInstr *&InitDef) {
  unsigned Opc = MI.getOpcode();
  bool Tee = WebAssembly::isLocalTee(Opc);
  if (!WebAssembly::isLocalSet(Opc) && !Tee)
    return false;
  unsigned LocalOp = Tee ? 1 : 0;
  Local = MI.getOperand(LocalOp).getImm();
  InitDef = nullptr;
  const MachineOperand &Src = MI.getOperand(LocalOp + 1);
  if (!Src.isReg() || !Src.getReg().isVirtual())
    return true;
  MachineInstr *D = MRI.getUniqueVRegDef(Src.getReg());
  if (D && isLocalInitValue(*D))
    InitDef = D;
  return true;
}

/// Wasm initializes a function's non-parameter locals to zero (null for
/// references), so writing that value to a local that still holds it on every
/// path is a no-op. PHI elimination emits such writes for incoming zero and
/// null constants, e.g. a loop counter that starts at 0. Remove them with a
/// forward dataflow over local indices.
static bool removeZeroLocalSets(MachineFunction &MF) {
  const auto &MFI = *MF.getInfo<WebAssemblyFunctionInfo>();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  unsigned NumParams = MFI.getParams().size();
  unsigned NumLocals = NumParams + MFI.getLocals().size();
  if (NumLocals == NumParams)
    return false;

  // Out[MBB]: locals known to hold their initial value on exit from MBB. Start
  // optimistic and iterate to the greatest fixed point. Out only has blocks
  // reachable from the function's entry.
  DenseMap<const MachineBasicBlock *, BitVector> In, Out;
  BitVector EntryIn(NumLocals, true);
  EntryIn.reset(0, NumParams);
  ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
  for (MachineBasicBlock *MBB : RPOT)
    Out[MBB] = BitVector(NumLocals, true);
  auto Transfer = [&](const MachineBasicBlock &MBB, BitVector Z) {
    for (const MachineInstr &MI : MBB) {
      unsigned L;
      MachineInstr *InitDef;
      if (writesLocal(MI, MRI, L, InitDef) && L < NumLocals) {
        if (InitDef)
          Z.set(L);
        else
          Z.reset(L);
      }
    }
    return Z;
  };
  bool Iterate;
  do {
    Iterate = false;
    for (MachineBasicBlock *MBB : RPOT) {
      BitVector Z = MBB == &MF.front() ? EntryIn : BitVector(NumLocals, true);
      // An unreachable predecessor has no Out; no execution comes from it, so
      // it does not constrain Z.
      for (MachineBasicBlock *P : MBB->predecessors()) {
        auto It = Out.find(P);
        if (It != Out.end())
          Z &= It->second;
      }
      if (MBB->isEHPad())
        Z.reset();
      In[MBB] = Z;
      BitVector O = Transfer(*MBB, Z);
      auto &OutBB = Out[MBB];
      if (O != OutBB) {
        OutBB = O;
        Iterate = true;
      }
    }
  } while (Iterate);

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    // Blocks not reached in RPOT are unreachable; assume nothing.
    auto It = In.find(&MBB);
    BitVector Z = It != In.end() ? It->second : BitVector(NumLocals);
    for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      unsigned L;
      MachineInstr *InitDef;
      if (!writesLocal(MI, MRI, L, InitDef) || L >= NumLocals)
        continue;
      if (!InitDef) {
        Z.reset(L);
        continue;
      }
      if (!Z.test(L)) {
        Z.set(L);
        continue;
      }
      if (WebAssembly::isLocalTee(MI.getOpcode())) {
        // `const 0; local.tee $x` -> `const 0`: the tee's user now takes the
        // constant straight from the stack.
        Register TeeReg = MI.getOperand(0).getReg();
        Register R = MI.getOperand(2).getReg();
        MI.eraseFromParent();
        MRI.replaceRegWith(TeeReg, R);
      } else {
        // `const 0; local.set $x` -> nothing.
        Register R = MI.getOperand(1).getReg();
        MI.eraseFromParent();
        if (MRI.use_nodbg_empty(R)) {
          SmallVector<MachineInstr *, 2> DbgUsers;
          for (MachineInstr &DbgMI : MRI.use_instructions(R))
            DbgUsers.push_back(&DbgMI);
          for (MachineInstr *DbgMI : DbgUsers)
            DbgMI->setDebugValueUndef();
          InitDef->eraseFromParent();
        }
      }
      Changed = true;
    }
  }
  return Changed;
}

bool WebAssemblyRemoveZeroLocalSetsLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return removeZeroLocalSets(MF);
}

PreservedAnalyses
WebAssemblyRemoveZeroLocalSetsPass::run(MachineFunction &MF,
                                        MachineFunctionAnalysisManager &MFAM) {
  return removeZeroLocalSets(MF) ? getMachineFunctionPassPreservedAnalyses()
                                       .preserveSet<CFGAnalyses>()
                                 : PreservedAnalyses::all();
}
