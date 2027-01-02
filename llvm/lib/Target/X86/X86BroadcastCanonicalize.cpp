//===-- X86BroadcastCanonicalize.cpp - Canonicalize AVX-512 broadcasts ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Canonicalizes narrow AVX-512 register broadcasts inserted into an
/// IMPLICIT_DEF 512-bit vector into a 512-bit broadcast when an equivalent
/// 512-bit broadcast of the same scalar already exists in the function. This
/// exposes identical expressions to MachineCSE without introducing 512-bit
/// vector usage in functions that don't already use it.
///
//===----------------------------------------------------------------------===//

#include "X86.h"
#include "X86InstrInfo.h"
#include "X86Subtarget.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include "llvm/InitializePasses.h"
#include <optional>
#include <utility>

using namespace llvm;

#define DEBUG_TYPE "x86-broadcast-canonicalize"

namespace {

/// If \p Opc is a narrow (128- or 256-bit) AVX-512 register broadcast, return
/// the corresponding 512-bit broadcast opcode and subregister index.
static std::optional<std::pair<unsigned, unsigned>>
getWideBroadcastInfo(unsigned Opc) {
  switch (Opc) {
  case X86::VPBROADCASTBrZ256rr:
    return {{X86::VPBROADCASTBrZrr, X86::sub_ymm}};
  case X86::VPBROADCASTBrZ128rr:
    return {{X86::VPBROADCASTBrZrr, X86::sub_xmm}};
  case X86::VPBROADCASTWrZ256rr:
    return {{X86::VPBROADCASTWrZrr, X86::sub_ymm}};
  case X86::VPBROADCASTWrZ128rr:
    return {{X86::VPBROADCASTWrZrr, X86::sub_xmm}};
  case X86::VPBROADCASTDrZ256rr:
    return {{X86::VPBROADCASTDrZrr, X86::sub_ymm}};
  case X86::VPBROADCASTDrZ128rr:
    return {{X86::VPBROADCASTDrZrr, X86::sub_xmm}};
  case X86::VPBROADCASTQrZ256rr:
    return {{X86::VPBROADCASTQrZrr, X86::sub_ymm}};
  case X86::VPBROADCASTQrZ128rr:
    return {{X86::VPBROADCASTQrZrr, X86::sub_xmm}};
  case X86::VBROADCASTSSZ256rr:
    return {{X86::VBROADCASTSSZrr, X86::sub_ymm}};
  case X86::VBROADCASTSSZ128rr:
    return {{X86::VBROADCASTSSZrr, X86::sub_xmm}};
  case X86::VBROADCASTSDZ256rr:
    return {{X86::VBROADCASTSDZrr, X86::sub_ymm}};
  default:
    return std::nullopt;
  }
}

/// Return true if \p Opc is a 512-bit AVX-512 register broadcast.
static bool isWideBroadcastOpcode(unsigned Opc) {
  switch (Opc) {
  case X86::VPBROADCASTBrZrr:
  case X86::VPBROADCASTWrZrr:
  case X86::VPBROADCASTDrZrr:
  case X86::VPBROADCASTQrZrr:
  case X86::VBROADCASTSSZrr:
  case X86::VBROADCASTSDZrr:
    return true;
  default:
    return false;
  }
}

class X86BroadcastCanonicalizeImpl {
public:
  bool runOnMachineFunction(MachineFunction &MF);
};

bool X86BroadcastCanonicalizeImpl::runOnMachineFunction(MachineFunction &MF) {
  const X86Subtarget &ST = MF.getSubtarget<X86Subtarget>();
  if (!ST.hasAVX512())
    return false;

  const X86InstrInfo *TII = ST.getInstrInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();

  // Collect (WideOpcode, SrcReg) for all existing 512-bit register broadcasts.
  SmallDenseSet<std::pair<unsigned, Register>, 8> ExistingWideBroadcasts;
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      if (!isWideBroadcastOpcode(MI.getOpcode()))
        continue;
      const MachineOperand &SrcMO = MI.getOperand(1);
      if (SrcMO.isReg() && SrcMO.getReg().isVirtual() && !SrcMO.getSubReg())
        ExistingWideBroadcasts.insert({MI.getOpcode(), SrcMO.getReg()});
    }
  }

  if (ExistingWideBroadcasts.empty())
    return false;

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : llvm::make_early_inc_range(MBB)) {
      if (MI.getOpcode() != TargetOpcode::INSERT_SUBREG)
        continue;

      Register DstReg = MI.getOperand(0).getReg();
      Register UndefReg = MI.getOperand(1).getReg();
      Register NarrowReg = MI.getOperand(2).getReg();
      unsigned SubIdx = MI.getOperand(3).getImm();

      if (!DstReg.isVirtual() || !UndefReg.isVirtual() ||
          !NarrowReg.isVirtual() || MI.getOperand(2).getSubReg())
        continue;

      MachineInstr *UndefMI = MRI.getVRegDef(UndefReg);
      MachineInstr *NarrowMI = MRI.getVRegDef(NarrowReg);
      if (!UndefMI || !UndefMI->isImplicitDef() || !NarrowMI)
        continue;
      if (NarrowMI->getParent() != &MBB)
        continue;

      auto WideInfo = getWideBroadcastInfo(NarrowMI->getOpcode());
      if (!WideInfo || WideInfo->second != SubIdx)
        continue;

      unsigned WideOpc = WideInfo->first;
      if (!X86::VR512RegClass.hasSubClassEq(MRI.getRegClass(DstReg)))
        continue;

      const MachineOperand &SrcMO = NarrowMI->getOperand(1);
      if (!SrcMO.isReg() || !SrcMO.getReg().isVirtual() || SrcMO.getSubReg())
        continue;

      Register SrcReg = SrcMO.getReg();
      if (!ExistingWideBroadcasts.contains({WideOpc, SrcReg}))
        continue;

      // Emit WideBcast at NarrowMI so DstReg dominates all uses of NarrowReg
      // and MI, then erase MI and replace NarrowMI with a subregister COPY if
      // NarrowReg still has other uses.
      BuildMI(MBB, *NarrowMI, NarrowMI->getDebugLoc(), TII->get(WideOpc),
              DstReg)
          .addReg(SrcReg);
      MRI.clearKillFlags(SrcReg);
      MI.eraseFromParent();

      if (MRI.use_nodbg_empty(NarrowReg)) {
        MRI.markUsesInDebugValueAsUndef(NarrowReg);
        NarrowMI->eraseFromParent();
      } else {
        BuildMI(MBB, *NarrowMI, NarrowMI->getDebugLoc(),
                TII->get(TargetOpcode::COPY), NarrowReg)
            .addReg(DstReg, {}, SubIdx);
        NarrowMI->eraseFromParent();
      }

      if (MRI.use_nodbg_empty(UndefReg)) {
        MRI.markUsesInDebugValueAsUndef(UndefReg);
        UndefMI->eraseFromParent();
      }

      Changed = true;
    }
  }

  return Changed;
}

class X86BroadcastCanonicalizeLegacy : public MachineFunctionPass {
public:
  static char ID;

  X86BroadcastCanonicalizeLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (skipFunction(MF.getFunction()))
      return false;
    X86BroadcastCanonicalizeImpl Impl;
    return Impl.runOnMachineFunction(MF);
  }

  StringRef getPassName() const override {
    return "X86 Broadcast Canonicalization";
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setIsSSA();
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // end namespace

char X86BroadcastCanonicalizeLegacy::ID = 0;

INITIALIZE_PASS(X86BroadcastCanonicalizeLegacy, DEBUG_TYPE,
                "X86 Broadcast Canonicalization", false, false)

FunctionPass *llvm::createX86BroadcastCanonicalizeLegacyPass() {
  return new X86BroadcastCanonicalizeLegacy();
}

PreservedAnalyses
X86BroadcastCanonicalizePass::run(MachineFunction &MF,
                                  MachineFunctionAnalysisManager &MFAM) {
  X86BroadcastCanonicalizeImpl Impl;
  if (!Impl.runOnMachineFunction(MF))
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
