//===- SIPreAllocateWWMRegs.cpp - WWM Register Pre-allocation -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Pass to pre-allocated WWM registers
//
//===----------------------------------------------------------------------===//

#include "SIPreAllocateWWMRegs.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "si-pre-allocate-wwm-regs"

bool llvm::isPreallocateSGPRSpillVGPRsEnabled(const MachineFunction &MF) {
  return MF.getSubtarget<GCNSubtarget>()
             .getCLOpts()
             .prealloc_sgpr_spill_vgprs ||
         MF.getFunction().hasFnAttribute("amdgpu-prealloc-sgpr-spill-vgprs");
}

namespace {

class SIPreAllocateWWMRegs {
private:
  const SIInstrInfo *TII;
  const SIRegisterInfo *TRI;
  MachineRegisterInfo *MRI;
  LiveIntervals *LIS;
  LiveRegMatrix *Matrix;
  VirtRegMap *VRM;
  RegisterClassInfo &RCI;

  std::vector<unsigned> RegsToRewrite;
#ifndef NDEBUG
  void printWWMInfo(const MachineInstr &MI);
#endif
  bool processDef(MachineOperand &MO, const BitVector *PerLaneMask = nullptr);
  bool preallocateLDSFlushScratch(MachineFunction &MF);
  void rewriteRegs(MachineFunction &MF);

public:
  SIPreAllocateWWMRegs(LiveIntervals *LIS, LiveRegMatrix *Matrix,
                       VirtRegMap *VRM, RegisterClassInfo &RCI)
      : LIS(LIS), Matrix(Matrix), VRM(VRM), RCI(RCI) {}
  bool run(MachineFunction &MF);
};

class SIPreAllocateWWMRegsLegacy : public MachineFunctionPass {
public:
  static char ID;

  SIPreAllocateWWMRegsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addRequired<VirtRegMapWrapperLegacy>();
    AU.addRequired<LiveRegMatrixWrapperLegacy>();
    AU.addRequired<MachineRegisterClassInfoWrapperPass>();
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // End anonymous namespace.

INITIALIZE_PASS_BEGIN(SIPreAllocateWWMRegsLegacy, DEBUG_TYPE,
                      "SI Pre-allocate WWM Registers", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(VirtRegMapWrapperLegacy)
INITIALIZE_PASS_DEPENDENCY(LiveRegMatrixWrapperLegacy)
INITIALIZE_PASS_DEPENDENCY(MachineRegisterClassInfoWrapperPass)
INITIALIZE_PASS_END(SIPreAllocateWWMRegsLegacy, DEBUG_TYPE,
                    "SI Pre-allocate WWM Registers", false, false)

char SIPreAllocateWWMRegsLegacy::ID = 0;

char &llvm::SIPreAllocateWWMRegsLegacyID = SIPreAllocateWWMRegsLegacy::ID;

bool SIPreAllocateWWMRegs::processDef(MachineOperand &MO,
                                      const BitVector *PerLaneMask) {
  Register Reg = MO.getReg();
  if (Reg.isPhysical())
    return false;

  if (!SIRegisterInfo::hasVGPRs(MRI->getRegClass(Reg)))
    return false;

  if (VRM->hasPhys(Reg))
    return false;

  LiveInterval &LI = LIS->getInterval(Reg);

  bool IsLDSFlushScratch = PerLaneMask != nullptr;
  for (MCRegister PhysReg : RCI.getOrder(MRI->getRegClass(Reg))) {
    if (IsLDSFlushScratch && !PerLaneMask->empty() &&
        !PerLaneMask->test(PhysReg))
      continue;
    if (MRI->isPhysRegUsed(PhysReg, /*SkipRegMaskTest=*/true))
      continue;

    // The flush scratch is allocated first, and every flush initializes it
    // before use. Its virtual live range does not have to survive regmasks.
    if (IsLDSFlushScratch
            ? Matrix->checkRegUnitInterference(LI, PhysReg)
            : Matrix->checkInterference(LI, PhysReg) != LiveRegMatrix::IK_Free)
      continue;

    Matrix->assign(LI, PhysReg);
    assert(PhysReg != 0);
    RegsToRewrite.push_back(Reg);
    return true;
  }

  llvm_unreachable("physreg not found for WWM expression");
}

void SIPreAllocateWWMRegs::rewriteRegs(MachineFunction &MF) {
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();

  for (unsigned Reg : RegsToRewrite) {
    const Register PhysReg = VRM->getPhys(Reg);
    assert(PhysReg != 0);

    // Include the instructions inside bundles as well as the bundle header.
    for (MachineOperand &MO : make_early_inc_range(MRI->reg_operands(Reg))) {
      if (unsigned SubReg = MO.getSubReg()) {
        MO.setSubReg(0);
        MO.setReg(TRI->getSubReg(PhysReg, SubReg));
      } else {
        MO.setReg(PhysReg);
      }
      MO.setIsRenamable(false);
    }

    LiveInterval &LI = LIS->getInterval(Reg);
    Matrix->unassign(LI, /*ClearAllReferencingSegments=*/true);
    LIS->removeInterval(Reg);

    MFI->reserveWWMRegister(PhysReg);
  }

  RegsToRewrite.clear();

  // Update the set of reserved registers to include WWM ones
  // without unnecessarily invalidating RegClassInfo.
  MRI->freezeReservedRegs();
  RCI.updateReservedRegs(MRI->getReservedRegs());
}

bool SIPreAllocateWWMRegs::preallocateLDSFlushScratch(MachineFunction &MF) {
  if (MF.empty() ||
      !MF.getSubtarget<GCNSubtarget>().hasNeedsLDSFlushForAsyncLDSAccess())
    return false;

  auto *MFI = MF.getInfo<SIMachineFunctionInfo>();
  for (MachineInstr &MI : MF.front()) {
    if (!MI.isImplicitDef())
      continue;
    MachineOperand &Def = MI.getOperand(0);
    if (!Def.getReg().isVirtual() ||
        !MFI->checkFlag(Def.getReg(), AMDGPU::VirtRegFlag::LDS_FLUSH_SCRATCH))
      continue;

    // The scratch register is reserved independently of the SGPR spill pool.
    // It must not share a physical register with any per-lane VGPR value.
    BitVector PerLaneMask = MFI->getPerLaneVGPRMask();
    MFI->clearPerLaneVGPRAllocMask();
    MRI->freezeReservedRegs();
    RCI.updateReservedRegs(MRI->getReservedRegs());
    Register ScratchVGPR = Def.getReg();
    bool Assigned = processDef(Def, &PerLaneMask);
    if (Assigned) {
      // These ties only connect the virtual live range. The reserved physical
      // register is initialized before every use inside a flush bundle.
      for (MachineOperand &Use :
           make_early_inc_range(MRI->use_operands(ScratchVGPR))) {
        if (Use.isTied())
          Use.getParent()->removeOperand(Use.getOperandNo());
      }
    }
    MFI->updatePerLaneVGPRMask(PerLaneMask);
    rewriteRegs(MF);
    if (!Assigned)
      return false;
    // The flush bundles now define the physical scratch register directly.
    LIS->RemoveMachineInstrFromMaps(MI);
    MI.eraseFromParent();
    return true;
  }
  return false;
}

#ifndef NDEBUG
LLVM_DUMP_METHOD void
SIPreAllocateWWMRegs::printWWMInfo(const MachineInstr &MI) {

  unsigned Opc = MI.getOpcode();

  if (Opc == AMDGPU::ENTER_STRICT_WWM || Opc == AMDGPU::ENTER_STRICT_WQM) {
    dbgs() << "Entering ";
  } else {
    assert(Opc == AMDGPU::EXIT_STRICT_WWM || Opc == AMDGPU::EXIT_STRICT_WQM);
    dbgs() << "Exiting ";
  }

  if (Opc == AMDGPU::ENTER_STRICT_WWM || Opc == AMDGPU::EXIT_STRICT_WWM) {
    dbgs() << "Strict WWM ";
  } else {
    assert(Opc == AMDGPU::ENTER_STRICT_WQM || Opc == AMDGPU::EXIT_STRICT_WQM);
    dbgs() << "Strict WQM ";
  }

  dbgs() << "region: " << MI;
}

#endif

bool SIPreAllocateWWMRegsLegacy::runOnMachineFunction(MachineFunction &MF) {
  auto *LIS = &getAnalysis<LiveIntervalsWrapperPass>().getLIS();
  auto *Matrix = &getAnalysis<LiveRegMatrixWrapperLegacy>().getLRM();
  auto *VRM = &getAnalysis<VirtRegMapWrapperLegacy>().getVRM();
  auto &RCI = getAnalysis<MachineRegisterClassInfoWrapperPass>().getRCI();
  return SIPreAllocateWWMRegs(LIS, Matrix, VRM, RCI).run(MF);
}

bool SIPreAllocateWWMRegs::run(MachineFunction &MF) {
  LLVM_DEBUG(dbgs() << "SIPreAllocateWWMRegs: function " << MF.getName() << "\n");

  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();

  TII = ST.getInstrInfo();
  TRI = &TII->getRegisterInfo();
  MRI = &MF.getRegInfo();

  bool AllocatedLDSFlushScratch = preallocateLDSFlushScratch(MF);
  bool PreallocateSGPRSpillVGPRs = isPreallocateSGPRSpillVGPRsEnabled(MF);

  bool RegsAssigned = false;

  // We use a reverse post-order traversal of the control-flow graph to
  // guarantee that we visit definitions in dominance order. Since WWM
  // expressions are guaranteed to never involve phi nodes, and we can only
  // escape WWM through the special WWM instruction, this means that this is a
  // perfect elimination order, so we can never do any better.
  ReversePostOrderTraversal<MachineFunction*> RPOT(&MF);

  for (MachineBasicBlock *MBB : RPOT) {
    bool InWWM = false;
    for (MachineInstr &MI : *MBB) {
      if (MI.getOpcode() == AMDGPU::SI_SPILL_S32_TO_VGPR) {
        if (PreallocateSGPRSpillVGPRs)
          RegsAssigned |= processDef(MI.getOperand(0));
        continue;
      }

      if (MI.getOpcode() == AMDGPU::ENTER_STRICT_WWM ||
          MI.getOpcode() == AMDGPU::ENTER_STRICT_WQM) {
        LLVM_DEBUG(printWWMInfo(MI));
        InWWM = true;
        continue;
      }

      if (MI.getOpcode() == AMDGPU::EXIT_STRICT_WWM ||
          MI.getOpcode() == AMDGPU::EXIT_STRICT_WQM) {
        LLVM_DEBUG(printWWMInfo(MI));
        InWWM = false;
      }

      if (!InWWM)
        continue;

      LLVM_DEBUG(dbgs() << "Processing " << MI);

      for (MachineOperand &DefOpnd : MI.defs()) {
        RegsAssigned |= processDef(DefOpnd);
      }
    }
  }

  if (!RegsAssigned)
    return AllocatedLDSFlushScratch;

  rewriteRegs(MF);
  return true;
}

PreservedAnalyses
SIPreAllocateWWMRegsPass::run(MachineFunction &MF,
                              MachineFunctionAnalysisManager &MFAM) {
  auto *LIS = &MFAM.getResult<LiveIntervalsAnalysis>(MF);
  auto *Matrix = &MFAM.getResult<LiveRegMatrixAnalysis>(MF);
  auto *VRM = &MFAM.getResult<VirtRegMapAnalysis>(MF);
  auto &RCI = MFAM.getResult<MachineRegisterClassAnalysis>(MF);
  SIPreAllocateWWMRegs(LIS, Matrix, VRM, RCI).run(MF);
  return PreservedAnalyses::all();
}
