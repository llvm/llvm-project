//===- AMDGPUTransResultHazard.cpp - TRANS result hazard ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Workaround for a gfx1250 hazard: a VALU instruction reading the result of a
/// TRANS instruction can get the old value of the register. After a TRANS
/// producer, 3 TRANS and then 5 VALU instructions, or a va_vdst(0) wait, must
/// come before any read of its result:
///
///   v_exp_f32 v27, v103   ; producer
///   <3 TRANS>
///   <5 VALU>
///   v_mov_b32 v92, v27    ; reader
///
/// Existing instructions count. Missing TRANS instructions are added as
/// duplicates of the producer right after it: the duplicate writes the same
/// value to the same register, so it needs no free register. The sources may
/// be redefined later, so a duplicate is only valid right after the producer.
/// Missing VALU instructions are added as V_NOPs before the reader. A producer
/// with a result wider than 32 bits, or that reads its own destination, cannot
/// be duplicated; it gets a s_wait_alu depctr_va_vdst(0) before the reader
/// instead, which also resolves every other pending producer.
///
/// The walk is per block on physical registers. A reader is any instruction
/// that reads or writes a register unit of the producer's destination. Calls
/// and inline asm are treated as readers. At the end of the block a producer
/// is padded if its destination is live into a successor: the walk stops at
/// any overlapping write, so the register still holds the producer's value.
///
/// The pass runs right before the post-RA hazard recognizer, so the other
/// hazard fixes see the instructions it inserts. The passes after it do not
/// move or remove VALU instructions, so the padding stays in place.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUTransResultHazard.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/LivePhysRegs.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-trans-result-hazard"

static cl::opt<unsigned> TransResultNumTrans(
    "amdgpu-trans-result-num-trans", cl::init(3), cl::Hidden,
    cl::desc("Number of TRANS instructions needed after a TRANS producer "
             "before its result may be read (trans-result-hazard)"));

static cl::opt<unsigned> TransResultNumVALU(
    "amdgpu-trans-result-num-valu", cl::init(5), cl::Hidden,
    cl::desc("Number of VALU instructions needed after the TRANS "
             "instructions before a TRANS result may be read "
             "(trans-result-hazard)"));

static bool fixBlock(MachineBasicBlock &MBB) {
  MachineFunction &MF = *MBB.getParent();
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo &TII = *ST.getInstrInfo();
  const SIRegisterInfo &TRI = TII.getRegisterInfo();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  const unsigned RequiredTrans = TransResultNumTrans;
  const unsigned RequiredVALU = TransResultNumVALU;

  struct Producer {
    MachineInstr *MI;
    MCRegister Def;
    // Filling TRANS seen after MI, up to RequiredTrans.
    unsigned NumTrans = 0;
    // VALU seen after the last counted filling TRANS, or after MI if there is
    // none.
    unsigned NumLanding = 0;

    // A duplicate of MI counts as a TRANS and writes the same value only if
    // the result is up to 32 bits and MI does not read it.
    bool canDuplicate(const SIRegisterInfo &TRI,
                      const MachineRegisterInfo &MRI) const {
      return TRI.getRegSizeInBits(Def, MRI) <= 32 &&
             !MI->readsRegister(Def, &TRI);
    }
  };
  SmallVector<Producer, 4> Pending;
  bool Changed = false;

  // Pad producer P. Insert the V_NOPs before Before, with debug location DL.
  // Does not change the size of Pending.
  auto Pad = [&](Producer &P, MachineBasicBlock::iterator Before,
                 const DebugLoc &DL) {
    if (P.NumTrans < RequiredTrans) {
      // The duplicates go right after the producer, before the filling TRANS
      // already counted, so the last needed TRANS does not change. Duplicates
      // are never walked: they are inserted before the current position.
      P.MI->clearKillInfo();
      for (unsigned I = P.NumTrans; I < RequiredTrans; ++I)
        MBB.insertAfter(P.MI->getIterator(), MF.CloneMachineInstr(P.MI));
    }
    if (P.NumLanding < RequiredVALU) {
      // The V_NOPs count for every pending producer, including P, which the
      // caller removes afterwards.
      unsigned NumNops = RequiredVALU - P.NumLanding;
      for (unsigned K = 0; K < NumNops; ++K)
        BuildMI(MBB, Before, DL, TII.get(AMDGPU::V_NOP_e32));
      for (Producer &Q : Pending)
        Q.NumLanding += NumNops;
    }
  };

  // Resolve every pending producer for which MustResolve is true. Insert
  // before Before, with debug location DL. If one of them cannot be
  // duplicated, a single va_vdst(0) wait resolves all pending producers.
  // Otherwise pad each of them.
  auto Resolve = [&](MachineBasicBlock::iterator Before, const DebugLoc &DL,
                     function_ref<bool(const Producer &)> MustResolve) {
    // Collect the producers to resolve. One that cannot be duplicated needs
    // the wait, which resolves all of them.
    SmallVector<unsigned, 4> ToResolve;
    for (auto [Idx, P] : enumerate(Pending)) {
      if (!MustResolve(P))
        continue;
      if (P.NumTrans < RequiredTrans && !P.canDuplicate(TRI, MRI)) {
        BuildMI(MBB, Before, DL, TII.get(AMDGPU::S_WAITCNT_DEPCTR))
            .addImm(AMDGPU::DepCtr::encodeFieldVaVdst(0, ST));
        Pending.clear();
        Changed = true;
        return;
      }
      ToResolve.push_back(Idx);
    }
    if (ToResolve.empty())
      return;
    Changed = true;
    // Pad does not change the size of Pending, so the indices stay valid.
    for (unsigned Idx : ToResolve)
      Pad(Pending[Idx], Before, DL);
    for (unsigned Idx : reverse(ToResolve))
      Pending.erase(Pending.begin() + Idx);
  };

  for (MachineInstr &I : MBB) {
    if (I.isMetaInstruction())
      continue;

    // A va_vdst(0) wait resolves every pending producer, and nothing reads a
    // result after the end of the program.
    unsigned Opc = I.getOpcode();
    if ((Opc == AMDGPU::S_WAITCNT_DEPCTR &&
         AMDGPU::DepCtr::decodeFieldVaVdst(I.getOperand(0).getImm()) == 0) ||
        Opc == AMDGPU::S_ENDPGM || Opc == AMDGPU::S_ENDPGM_SAVED) {
      Pending.clear();
      continue;
    }

    // The VGPR result of a TRANS instruction, or none. Only a TRANS with a
    // result up to 32 bits counts toward the TRANS after a producer.
    MCRegister TransDef;
    if (SIInstrInfo::isTRANS(I)) {
      const MachineOperand *Dst = TII.getNamedOperand(I, AMDGPU::OpName::vdst);
      if (Dst && Dst->isReg() && TRI.isVGPR(MRI, Dst->getReg()))
        TransDef = Dst->getReg().asMCReg();
    }
    bool CountsAsTrans = TransDef && TRI.getRegSizeInBits(TransDef, MRI) <= 32;

    // Resolve every pending producer whose result I reads or writes, or may
    // do so.
    Resolve(I.getIterator(), I.getDebugLoc(), [&](const Producer &P) {
      return I.isCall() || I.isInlineAsm() || I.readsRegister(P.Def, &TRI) ||
             I.modifiesRegister(P.Def, &TRI);
    });

    // Count I for the remaining producers.
    if (SIInstrInfo::isVALU(I, /*AllowLDSDMA=*/false)) {
      for (Producer &P : Pending) {
        if (P.NumTrans < RequiredTrans && CountsAsTrans) {
          ++P.NumTrans;
          P.NumLanding = 0;
        } else {
          ++P.NumLanding;
        }
      }
      erase_if(Pending, [&](const Producer &P) {
        return P.NumTrans >= RequiredTrans && P.NumLanding >= RequiredVALU;
      });
    }

    // I itself may be a new producer. Post-RA bundles hold memory clauses
    // only, so TRANS instructions inside a bundle are not expected.
    if (TransDef && !I.isBundled())
      Pending.push_back({&I, TransDef});
  }

  if (Pending.empty())
    return Changed;

  // Resolve the producers whose result is live out of the block. Pristine
  // registers are not live-out values here. Without liveness (MIR input with
  // tracksRegLiveness: false), assume every pending result is live-out.
  const bool TracksLiveness = MRI.tracksLiveness();
  LivePhysRegs LiveOuts(TRI);
  if (TracksLiveness)
    LiveOuts.addLiveOutsNoPristines(MBB);
  MachineBasicBlock::iterator End = MBB.getFirstTerminator();
  DebugLoc EndDL = End != MBB.end() ? End->getDebugLoc() : DebugLoc();
  Resolve(End, EndDL, [&](const Producer &P) {
    return !TracksLiveness || !LiveOuts.available(MRI, P.Def);
  });
  return Changed;
}

static bool fixTransResultHazards(MachineFunction &MF) {
  if (!MF.getSubtarget<GCNSubtarget>().hasTransResultHazard())
    return false;
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF)
    Changed |= fixBlock(MBB);
  return Changed;
}

namespace {

class AMDGPUTransResultHazardLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUTransResultHazardLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return fixTransResultHazards(MF);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // namespace

char AMDGPUTransResultHazardLegacy::ID = 0;

char &llvm::AMDGPUTransResultHazardLegacyID = AMDGPUTransResultHazardLegacy::ID;

INITIALIZE_PASS(AMDGPUTransResultHazardLegacy, DEBUG_TYPE,
                "AMDGPU TRANS result hazard", false, false)

PreservedAnalyses
AMDGPUTransResultHazardPass::run(MachineFunction &MF,
                                 MachineFunctionAnalysisManager &MFAM) {
  if (!fixTransResultHazards(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
