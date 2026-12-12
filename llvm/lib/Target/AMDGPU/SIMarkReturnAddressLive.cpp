//===-- SIMarkReturnAddressLive.cpp ---------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Model the return address as live at returns and tail calls after prologue
/// and epilogue insertion so late passes can avoid clobbering it.
///
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineInstrBundle.h"

using namespace llvm;

#define DEBUG_TYPE "si-mark-return-address-live"

static bool markReturnAddressLive(MachineFunction &MF) {
  if (MF.getInfo<SIMachineFunctionInfo>()->isEntryFunction() ||
      !MF.getRegInfo().tracksLiveness())
    return false;

  const SIRegisterInfo &TRI =
      *MF.getSubtarget<GCNSubtarget>().getRegisterInfo();
  const MCRegister ReturnAddr = TRI.getReturnAddressReg(MF);
  const MCRegister Halves[] = {TRI.getSubReg(ReturnAddr, AMDGPU::sub0),
                               TRI.getSubReg(ReturnAddr, AMDGPU::sub1)};
  SmallVector<MachineBasicBlock *> Worklist;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB.terminators()) {
      // A tail call passes the current return address on to the callee.
      // Chain calls never return and do not need it.
      unsigned Opcode = MI.getOpcode();
      if (Opcode != AMDGPU::SI_RETURN && Opcode != AMDGPU::SI_TCRETURN &&
          Opcode != AMDGPU::SI_TCRETURN_GFX)
        continue;
      if (!MI.readsRegister(ReturnAddr, /*TRI=*/nullptr))
        MachineInstrBuilder(MF, &MI).addReg(ReturnAddr, RegState::Implicit);
      Worklist.push_back(&MBB);
    }
  }

  if (Worklist.empty())
    return false;

  // Only update the return-address live-ins. Walking backward from a return
  // stops propagating each half at the definition that restores it.
  LivePhysRegs LiveRegs(TRI);
  LivePhysRegs ExistingLiveIns(TRI);
  auto IsLiveReturnAddr = [&](const MachineOperand &MO) {
    return MO.getReg().isPhysical() && any_of(Halves, [&](MCRegister Reg) {
             return LiveRegs.contains(Reg) && TRI.regsOverlap(Reg, MO.getReg());
           });
  };
  while (!Worklist.empty()) {
    MachineBasicBlock &MBB = *Worklist.pop_back_val();
    LiveRegs.clear();
    LiveRegs.addLiveOutsNoPristines(MBB);
    for (MachineInstr &MI : reverse(MBB)) {
      // The restore may have been marked dead before the exit used the pair.
      for (MachineOperand &MO : mi_bundle_ops(MI))
        if (MO.isReg() && MO.isDead() && IsLiveReturnAddr(MO))
          MO.setIsDead(false);
      LiveRegs.removeDefs(MI);
      for (MachineOperand &MO : mi_bundle_ops(MI))
        if (MO.isReg() && MO.isKill() && IsLiveReturnAddr(MO))
          MO.setIsKill(false);
      LiveRegs.addUses(MI);
    }
    ExistingLiveIns.clear();
    ExistingLiveIns.addLiveInsNoPristines(MBB);
    bool Changed = false;
    for (MCRegister Reg : Halves) {
      if (LiveRegs.contains(Reg) && !ExistingLiveIns.contains(Reg)) {
        MBB.addLiveIn(Reg);
        Changed = true;
      }
    }
    if (Changed) {
      MBB.sortUniqueLiveIns();
      append_range(Worklist, MBB.predecessors());
    }
  }
  return true;
}

namespace {
class SIMarkReturnAddressLiveLegacy : public MachineFunctionPass {
public:
  static char ID;

  SIMarkReturnAddressLiveLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return markReturnAddressLive(MF);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }
};
} // namespace

char SIMarkReturnAddressLiveLegacy::ID = 0;
char &llvm::SIMarkReturnAddressLiveLegacyID = SIMarkReturnAddressLiveLegacy::ID;

INITIALIZE_PASS(SIMarkReturnAddressLiveLegacy, DEBUG_TYPE,
                "Mark the AMDGPU return address live", false, false)

PreservedAnalyses
SIMarkReturnAddressLivePass::run(MachineFunction &MF,
                                 MachineFunctionAnalysisManager &) {
  if (!markReturnAddressLive(MF))
    return PreservedAnalyses::all();
  return getMachineFunctionPassPreservedAnalyses().preserveSet<CFGAnalyses>();
}
