//===-- RISCVVectorMaskCopy.cpp - Use vmmv.m for mask register copies -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Vector register COPYs are lowered to whole register moves (vmv1r.v) unless
/// copyPhysReg can prove a vmv.v.v is equivalent. This is common for copies of
/// masks into v0 right before a masked instruction or vmerge.
///
/// This pass runs after ExpandPostRAPseudos and replaces a vmv1r.v or vmv.v.v
/// with vmand.mm vd, vs, vs (vmmv.m) when every reader of the copy's
/// destination uses it as a mask operand (v0.t, vmerge, carry-in) with the VL
/// that is in effect at the copy. Those readers only look at the first VL bits
/// of the mask, which is exactly what vmand.mm copies, regardless of how the
/// source was produced.
///
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachinePassManager.h"

using namespace llvm;

#define DEBUG_TYPE "riscv-vector-mask-copy"
#define RISCV_VECTOR_MASK_COPY_NAME "RISC-V Vector Mask Copy"

STATISTIC(NumMaskCopies, "Number of vmv1r.v mask copies replaced by vmmv.m");

// Limit on how far past a copy we look for its readers.
static constexpr unsigned ScanLimit = 64;

namespace {

struct RISCVVectorMaskCopyLegacy : public MachineFunctionPass {
  static char ID;

  RISCVVectorMaskCopyLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return RISCV_VECTOR_MASK_COPY_NAME; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
};

} // namespace

char RISCVVectorMaskCopyLegacy::ID = 0;
INITIALIZE_PASS(RISCVVectorMaskCopyLegacy, DEBUG_TYPE,
                RISCV_VECTOR_MASK_COPY_NAME, false, false)

/// Returns true if operand \p OpIdx of \p MI is the v0 mask operand of a
/// vector pseudo. Such operands are only read for elements below VL.
static bool isMaskOperand(const MachineInstr &MI, unsigned OpIdx) {
  const MCInstrDesc &Desc = MI.getDesc();
  if (!RISCVII::hasVLOp(Desc.TSFlags) || !RISCVII::hasSEWOp(Desc.TSFlags))
    return false;
  if (OpIdx >= Desc.getNumOperands() || MI.getOperand(OpIdx).isImplicit())
    return false;
  return Desc.operands()[OpIdx].RegClass == RISCV::VMV0RegClassID;
}

/// Returns true if \p MI may change the value of VL.
static bool mayChangeVL(const MachineInstr &MI) {
  // A vsetvli x0, x0 implicitly defines VL but preserves its value.
  if (RISCVInstrInfo::isVectorConfigInstr(MI))
    return !RISCVInstrInfo::isVLPreservingConfig(MI);
  return MI.isCall() || MI.isInlineAsm() ||
         MI.modifiesRegister(RISCV::VL, /*TRI=*/nullptr);
}

/// If every reader of the destination of the whole register move \p Copy
/// uses it as a mask operand with the VL in effect at \p Copy, return the first
/// such reader. Otherwise return nullptr.
static const MachineInstr *findMaskOnlyReader(const MachineInstr &Copy,
                                              const TargetRegisterInfo &TRI) {
  MCRegister Dst = Copy.getOperand(0).getReg();
  const MachineBasicBlock &MBB = *Copy.getParent();
  const MachineInstr *FirstReader = nullptr;
  bool VLChanged = false;
  unsigned NumScanned = 0;

  for (const MachineInstr &MI : make_range(
           std::next(MachineBasicBlock::const_iterator(Copy)), MBB.end())) {
    if (MI.isDebugInstr())
      continue;
    if (++NumScanned > ScanLimit)
      return nullptr;

    // Every read of Dst must be a mask operand, executed with the VL that is in
    // effect at the copy.
    bool IsReader = false;
    for (const auto &[Idx, MO] : enumerate(MI.operands())) {
      if (!MO.isReg() || !MO.readsReg() || !MO.getReg().isPhysical() ||
          !TRI.regsOverlap(MO.getReg(), Dst))
        continue;
      if (VLChanged || MO.getReg() != Dst || !isMaskOperand(MI, Idx))
        return nullptr;
      IsReader = true;
    }
    if (IsReader && !FirstReader)
      FirstReader = &MI;

    // Once Dst is overwritten there are no more readers to check.
    bool ClobbersDst = any_of(MI.operands(), [&](const MachineOperand &MO) {
      if (MO.isRegMask())
        return MO.clobbersPhysReg(Dst);
      return MO.isReg() && MO.isDef() && MO.getReg().isPhysical() &&
             TRI.regsOverlap(MO.getReg(), Dst);
    });
    if (ClobbersDst)
      return FirstReader;

    // Any later reader would see a different VL. MI itself reads the mask
    // before changing VL.
    VLChanged |= mayChangeVL(MI);
  }

  // Dst reaches the end of the block, so it must not be live into any
  // successor.
  for (const MachineBasicBlock *Succ : MBB.successors())
    for (const auto &LI : Succ->liveins())
      if (TRI.regsOverlap(LI.PhysReg, Dst))
        return nullptr;
  return FirstReader;
}

/// Return the PseudoVMAND_MM_B* opcode for the SEW/LMUL ratio used by \p MI.
static unsigned getVMANDOpcode(const MachineInstr &MI) {
  const MCInstrDesc &Desc = MI.getDesc();
  unsigned Log2SEW = MI.getOperand(RISCVII::getSEWOpNum(Desc)).getImm();
  // Mask instructions use Log2SEW = 0 to mean SEW=8.
  unsigned SEW = Log2SEW ? 1U << Log2SEW : 8;
  RISCVVType::VLMUL LMul = RISCVII::getLMul(Desc.TSFlags);
  switch (RISCVVType::getSEWLMULRatio(SEW, LMul)) {
  default:
    return 0;
  case 1:
    return RISCV::PseudoVMAND_MM_B1;
  case 2:
    return RISCV::PseudoVMAND_MM_B2;
  case 4:
    return RISCV::PseudoVMAND_MM_B4;
  case 8:
    return RISCV::PseudoVMAND_MM_B8;
  case 16:
    return RISCV::PseudoVMAND_MM_B16;
  case 32:
    return RISCV::PseudoVMAND_MM_B32;
  case 64:
    return RISCV::PseudoVMAND_MM_B64;
  }
}

/// Replace the whole register move or vmv.v.v \p MI with a vmand.mm using the
/// VL and SEW/LMUL ratio of \p Reader. Returns true on success.
static bool convertToVMAND(MachineInstr &MI, const MachineInstr &Reader,
                           const RISCVInstrInfo &TII) {
  unsigned Opc = getVMANDOpcode(Reader);
  if (!Opc)
    return false;

  // PseudoVMV_V_V_M1 has an undef passthru operand before the source.
  bool IsVMVVV = MI.getOpcode() == RISCV::PseudoVMV_V_V_M1;
  const MachineOperand &Dst = MI.getOperand(0);
  const MachineOperand &Src = MI.getOperand(IsVMVVV ? 2 : 1);
  auto MIB =
      BuildMI(*MI.getParent(), MI, MI.getDebugLoc(), TII.get(Opc), Dst.getReg())
          .addReg(Src.getReg())
          .addReg(Src.getReg(), getKillRegState(Src.isKill()))
          .add(Reader.getOperand(RISCVII::getVLOpNum(Reader.getDesc())))
          .addImm(0) // SEW
          .addReg(RISCV::VL, RegState::Implicit)
          .addReg(RISCV::VTYPE, RegState::Implicit);
  // Keep any extra implicit operands, such as the implicit use of the original
  // (possibly larger) copy source that copyPhysReg adds.
  for (const MachineOperand &MO : MI.implicit_operands())
    if (MO.isReg() && MO.getReg() != RISCV::VL && MO.getReg() != RISCV::VTYPE)
      MIB.add(MO);
  MI.eraseFromParent();
  ++NumMaskCopies;
  return true;
}

static bool runVectorMaskCopy(MachineFunction &MF) {
  const auto &ST = MF.getSubtarget<RISCVSubtarget>();
  if (!ST.hasVInstructions() || ST.getCLOpts().prefer_whole_register_move)
    return false;

  const RISCVInstrInfo &TII = *ST.getInstrInfo();
  const TargetRegisterInfo &TRI = *ST.getRegisterInfo();
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      // Only v0 can be used as a mask operand.
      if ((MI.getOpcode() != RISCV::VMV1R_V &&
           MI.getOpcode() != RISCV::PseudoVMV_V_V_M1) ||
          MI.getOperand(0).getReg() != RISCV::V0)
        continue;
      if (const MachineInstr *Reader = findMaskOnlyReader(MI, TRI))
        Changed |= convertToVMAND(MI, *Reader, TII);
    }
  }
  return Changed;
}

FunctionPass *llvm::createRISCVVectorMaskCopyLegacyPass() {
  return new RISCVVectorMaskCopyLegacy();
}

bool RISCVVectorMaskCopyLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  return runVectorMaskCopy(MF);
}

PreservedAnalyses
RISCVVectorMaskCopyPass::run(MachineFunction &MF,
                             MachineFunctionAnalysisManager &MFAM) {
  if (!runVectorMaskCopy(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
