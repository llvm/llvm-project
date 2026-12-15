//===-- AMDGPUPreRAHazardRecognizer.cpp - Mitigate hazards pre-RA ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Implements hazard workarounds before register allocation for the type of
/// workarounds which need to introduce new registers.
//===----------------------------------------------------------------------===//
//

#include "AMDGPUPreRAHazardRecognizer.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"

#define DEBUG_TYPE "amdgpu-pre-ra-hazard-recognizer"

using namespace llvm;

namespace {

class AMDGPUPreRAHazardRecognizer {
  MachineRegisterInfo *MRI;
  const GCNSubtarget *ST;
  const SIInstrInfo *TII;
  LiveIntervals *LIS;
  MachineDominatorTree *MDT;
  Register ScratchVGPR;

  bool handleAsyncLDSLoadStore(MachineInstr &MI);

public:
  AMDGPUPreRAHazardRecognizer() = default;
  bool run(MachineFunction &MF, LiveIntervals *LIS, MachineDominatorTree *MDT);
};

class AMDGPUPreRAHazardRecognizerLegacy : public MachineFunctionPass {

public:
  static char ID;

  AMDGPUPreRAHazardRecognizerLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "AMDGPU PreRA Hazard Recognizer";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addUsedIfAvailable<LiveIntervalsWrapperPass>();
    AU.addPreserved<MachineRegisterClassInfoWrapperPass>();
    AU.addPreserved<MachineDominatorTreeWrapperPass>();
    AU.addPreserved<SlotIndexesWrapperPass>();
    AU.addPreserved<LiveIntervalsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // End anonymous namespace.

INITIALIZE_PASS(AMDGPUPreRAHazardRecognizerLegacy, DEBUG_TYPE,
                "AMDGPU PreRA Hazard Recognizer", false, false)

char AMDGPUPreRAHazardRecognizerLegacy::ID = 0;

char &llvm::AMDGPUPreRAHazardRecognizerLegacyID =
    AMDGPUPreRAHazardRecognizerLegacy::ID;

FunctionPass *llvm::createAMDGPUPreRAHazardRecognizerLegacyPass() {
  return new AMDGPUPreRAHazardRecognizerLegacy();
}

static bool isAsyncLDSLoadStore(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  default:
    return false;
  case AMDGPU::TENSOR_STORE_FROM_LDS_d4:
  case AMDGPU::TENSOR_STORE_FROM_LDS_d2:
  case AMDGPU::TENSOR_LOAD_TO_LDS_d4:
  case AMDGPU::TENSOR_LOAD_TO_LDS_d2:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B8:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B32:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B64:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B128:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B8_SADDR:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B32_SADDR:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B64_SADDR:
  case AMDGPU::GLOBAL_STORE_ASYNC_FROM_LDS_B128_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B8:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B64:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B128:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B8_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B32_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B64_SADDR:
  case AMDGPU::GLOBAL_LOAD_ASYNC_TO_LDS_B128_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B8:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B32:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B64:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B128:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B8_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B32_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B64_SADDR:
  case AMDGPU::CLUSTER_LOAD_ASYNC_TO_LDS_B128_SADDR:
    return true;
  }
}

static void updateMDT(MachineBasicBlock *MBB, MachineBasicBlock *SplitBB,
                      MachineDominatorTree *MDT) {
  if (!MDT || SplitBB == MBB)
    return;
  using DomTreeT = DomTreeBase<MachineBasicBlock>;
  SmallVector<DomTreeT::UpdateType, 16> DTUpdates;
  for (MachineBasicBlock *Succ : SplitBB->successors()) {
    DTUpdates.push_back({DomTreeT::Insert, SplitBB, Succ});
    DTUpdates.push_back({DomTreeT::Delete, MBB, Succ});
  }
  DTUpdates.push_back({DomTreeT::Insert, MBB, SplitBB});
  MDT->applyUpdates(DTUpdates);
}

bool AMDGPUPreRAHazardRecognizer::handleAsyncLDSLoadStore(MachineInstr &MI) {
  if (!ST->hasNeedsLDSFlushForAsyncLDSAccess() || !isAsyncLDSLoadStore(MI))
    return false;

  assert(ST->isWave32());

  MachineBasicBlock *MBB = MI.getParent();
  MachineFunction *MF = MBB->getParent();
  Register SavedExec = MRI->createVirtualRegister(&AMDGPU::SReg_32RegClass);
  MachineInstr &SaveExecInst =
      *BuildMI(*MBB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), SavedExec)
           .addReg(AMDGPU::EXEC_LO);
  MachineBasicBlock *OrB = MBB->splitAt(SaveExecInst, true, LIS);
  updateMDT(MBB, OrB, MDT);

  MachineInstr &InitExec =
      *BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), AMDGPU::EXEC_LO)
           .addImm(63);

  if (!ScratchVGPR)
    ScratchVGPR = MRI->createVirtualRegister(&AMDGPU::VGPR_32RegClass);

  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::V_MOV_B32_e32), ScratchVGPR)
      .addImm(0)
      .addReg(ScratchVGPR, RegState::Implicit);

  LLVMContext &Ctx = MF->getFunction().getContext();
  Type *PtrTy = PointerType::get(Ctx, AMDGPUAS::LOCAL_ADDRESS);
  MachineMemOperand *MMO = MF->getMachineMemOperand(
      MachinePointerInfo(ConstantPointerNull::get(PtrTy), 0),
      MachineMemOperand::MOLoad | MachineMemOperand::MOStore, 4, Align(4),
      MMOMetadata(), SyncScope::SingleThread, AtomicOrdering::Monotonic);
  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::DS_OR_B32_gfx9))
      .addReg(ScratchVGPR)
      .addReg(ScratchVGPR)
      .addImm(0)
      .addImm(0)
      .addMemOperand(MMO);

  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), AMDGPU::EXEC_LO)
      .addReg(SavedExec);
  finalizeBundle(*OrB, InitExec.getIterator(), MI.getIterator());

  MachineInstr &Wait =
      *BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_WAIT_DSCNT)).addImm(0);
  MachineBasicBlock *After = OrB->splitAt(Wait, true, LIS);
  updateMDT(OrB, After, MDT);

  if (LIS) {
    LIS->InsertMachineInstrInMaps(SaveExecInst);
    LIS->InsertMachineInstrRangeInMaps(OrB->begin(), OrB->end());
    LIS->createAndComputeVirtRegInterval(SavedExec);
  }

  return true;
}

bool AMDGPUPreRAHazardRecognizer::run(MachineFunction &MF, LiveIntervals *LIS,
                                      MachineDominatorTree *MDT) {
  ST = &MF.getSubtarget<GCNSubtarget>();

  // At the moment below w/a is the only one handled by the pass.
  if (!ST->hasNeedsLDSFlushForAsyncLDSAccess())
    return false;

  MRI = &MF.getRegInfo();
  TII = ST->getInstrInfo();
  this->LIS = LIS;
  this->MDT = MDT;
  ScratchVGPR = Register();

  bool Changed = false;
  SmallVector<MachineBasicBlock *, 16> WL;

  for (MachineFunction::iterator BI = MF.begin(), BE = MF.end(); BI != BE;
       ++BI) {
    MachineBasicBlock *MBB = &*BI;
    if (!MDT->isReachableFromEntry(MBB))
      continue;
    for (MachineBasicBlock::iterator I = MBB->begin(), E = MBB->end(); I != E;
         ++I) {
      if (handleAsyncLDSLoadStore(*I)) {
        Changed = true;
        // We have split the current block, I points to the old instruction in
        // the new block. Fix the iterators.
        MBB = I->getParent();
        E = MBB->end();
        BI = MBB->getIterator();
        WL.push_back(MBB);
        continue;
      }
    }
  }

  // ScratchVGPR has 6 low lanes clobbered regardless of surrounding control
  // flow. Artificially clobber it in all successors  so that a wrong value in
  // these lanes is not reused between blocks.
  if (ScratchVGPR) {
    MachineBasicBlock &Entry = MF.front();
    MachineBasicBlock::iterator InsertPt = Entry.getFirstNonPHI();
    MachineInstr &ScratchDef = *BuildMI(
        Entry, InsertPt, {}, TII->get(TargetOpcode::IMPLICIT_DEF), ScratchVGPR);
    if (LIS)
      LIS->InsertMachineInstrInMaps(ScratchDef);

    SetVector<const MachineBasicBlock *> Visited;
    while (!WL.empty()) {
      MachineBasicBlock *MBB = WL.pop_back_val();
      MachineInstr &ImpDef =
          *BuildMI(*MBB, MBB->getFirstNonPHI(), {},
                   TII->get(TargetOpcode::IMPLICIT_DEF), ScratchVGPR)
               .addReg(ScratchVGPR, RegState::Implicit);
      if (LIS)
        LIS->InsertMachineInstrInMaps(ImpDef);

      Visited.insert(MBB);
      for (MachineBasicBlock *Succ : MBB->successors())
        if (Visited.insert(Succ))
          WL.push_back(Succ);
    }

    if (LIS) {
      LIS->createAndComputeVirtRegInterval(ScratchVGPR);
      LIS->removeAllRegUnitsForPhysReg(AMDGPU::EXEC);
    }
  }

  return Changed;
}

bool AMDGPUPreRAHazardRecognizerLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  auto *LISWrapper = getAnalysisIfAvailable<LiveIntervalsWrapperPass>();
  LiveIntervals *LIS = LISWrapper ? &LISWrapper->getLIS() : nullptr;
  auto *MDTWrapper = getAnalysisIfAvailable<MachineDominatorTreeWrapperPass>();
  MachineDominatorTree *MDT = MDTWrapper ? &MDTWrapper->getDomTree() : nullptr;
  return AMDGPUPreRAHazardRecognizer().run(MF, LIS, MDT);
}

PreservedAnalyses
AMDGPUPreRAHazardRecognizerPass::run(MachineFunction &MF,
                                     MachineFunctionAnalysisManager &MFAM) {
  LiveIntervals *LIS = MFAM.getCachedResult<LiveIntervalsAnalysis>(MF);
  MachineDominatorTree *MDT =
      MFAM.getCachedResult<MachineDominatorTreeAnalysis>(MF);

  if (!AMDGPUPreRAHazardRecognizer().run(MF, LIS, MDT))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserve<MachineRegisterClassAnalysis>();
  PA.preserve<MachineDominatorTreeAnalysis>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<LiveIntervalsAnalysis>();
  return PA;
}
