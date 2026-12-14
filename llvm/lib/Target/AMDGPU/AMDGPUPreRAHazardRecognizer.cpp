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
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/InitializePasses.h"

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

  void createScratchVGPR(MachineFunction &MF);
  bool handleAsyncLDSLoadStore(MachineInstr &MI, Register &SavedExec);

public:
  AMDGPUPreRAHazardRecognizer() = default;
  bool run(MachineFunction &MF, LiveIntervals &Intervals);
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
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addPreserved<MachineRegisterClassInfoWrapperPass>();
    AU.addPreserved<MachineDominatorTreeWrapperPass>();
    AU.addPreserved<SlotIndexesWrapperPass>();
    AU.addPreserved<LiveIntervalsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // End anonymous namespace.

INITIALIZE_PASS_BEGIN(AMDGPUPreRAHazardRecognizerLegacy, DEBUG_TYPE,
                      "AMDGPU PreRA Hazard Recognizer", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_END(AMDGPUPreRAHazardRecognizerLegacy, DEBUG_TYPE,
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

static bool needsLDSFlush(const MachineFunction &MF) {
  if (!MF.getSubtarget<GCNSubtarget>().hasNeedsLDSFlushForAsyncLDSAccess())
    return false;
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB)
      if (isAsyncLDSLoadStore(MI))
        return true;
  return false;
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

bool AMDGPUPreRAHazardRecognizer::handleAsyncLDSLoadStore(MachineInstr &MI,
                                                          Register &SavedExec) {
  if (!ST->hasNeedsLDSFlushForAsyncLDSAccess() || !isAsyncLDSLoadStore(MI))
    return false;

  assert(ST->isWave32());

  MachineBasicBlock *MBB = MI.getParent();
  MachineBasicBlock *OrB = MBB;
  MachineFunction *MF = MBB->getParent();
  if (!SavedExec) {
    SavedExec = MRI->createVirtualRegister(&AMDGPU::SReg_32RegClass);
    MachineInstr &SaveExecInst =
        *BuildMI(*MBB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), SavedExec)
             .addReg(AMDGPU::EXEC_LO);
    OrB = MBB->splitAt(SaveExecInst, true, LIS);
    updateMDT(MBB, OrB, MDT);
    LIS->InsertMachineInstrInMaps(SaveExecInst);
  } else
    LIS->removeInterval(SavedExec);

  MachineInstr &InitExec =
      *BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), AMDGPU::EXEC_LO)
           .addImm(63);

  if (!ScratchVGPR)
    createScratchVGPR(*MF);

  // The masked move preserves the scratch register's inactive lanes. Model
  // that as a tied use so all the definitions belong to one live interval.
  auto InitScratch =
      BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::V_MOV_B32_e32), ScratchVGPR)
          .addImm(0)
          .addReg(ScratchVGPR, RegState::Implicit);
  InitScratch->tieOperands(0, InitScratch->getNumOperands() - 1);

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

  LIS->InsertMachineInstrRangeInMaps(getBundleStart(InitExec.getIterator()),
                                     OrB->end());
  LIS->createAndComputeVirtRegInterval(SavedExec);
  LIS->removeAllRegUnitsForPhysReg(AMDGPU::EXEC);

  return true;
}

void AMDGPUPreRAHazardRecognizer::createScratchVGPR(MachineFunction &MF) {
  ScratchVGPR = MRI->createVirtualRegister(&AMDGPU::VGPR_32RegClass);
  MF.getInfo<SIMachineFunctionInfo>()->setFlag(
      ScratchVGPR, AMDGPU::VirtRegFlag::LDS_FLUSH_SCRATCH);
  MF.getProperties().resetIsSSA();
  MF.getProperties().resetNoVRegs();

  MachineBasicBlock &Entry = MF.front();
  MachineBasicBlock::iterator InsertPt = Entry.getFirstNonPHI();
  // Give the WWM preallocator an entry def to reserve before per-lane VGPR
  // allocation. Each flush initializes the scratch VGPR under its own EXEC.
  MachineInstr &ScratchDef = *BuildMI(
      Entry, InsertPt, {}, TII->get(TargetOpcode::IMPLICIT_DEF), ScratchVGPR);
  LIS->InsertMachineInstrInMaps(ScratchDef);
}

bool AMDGPUPreRAHazardRecognizer::run(MachineFunction &MF,
                                      LiveIntervals &Intervals) {
  ST = &MF.getSubtarget<GCNSubtarget>();
  MRI = &MF.getRegInfo();
  TII = ST->getInstrInfo();
  LIS = &Intervals;
  MDT = &Intervals.getDomTree();

  bool TgSplit =
      ST->hasTgSplitSupport() && AMDGPU::isTgSplitEnabled(MF.getFunction());
  bool Changed = false;

  for (MachineFunction::iterator BI = MF.begin(), BE = MF.end(); BI != BE;
       ++BI) {
    MachineBasicBlock *MBB = &*BI;
    if (!MDT->isReachableFromEntry(MBB))
      continue;
    Register SavedExec;
    bool DirtyLDS = true; // It is dirty if we had DS store or do not know.
    for (MachineBasicBlock::iterator I = MBB->begin(), E = MBB->end(); I != E;
         ++I) {
      if (DirtyLDS && handleAsyncLDSLoadStore(*I, SavedExec)) {
        Changed = true;
        DirtyLDS = false;
        // We have split the current block, I points to the old instruction in
        // the new block. Fix the iterators.
        MBB = I->getParent();
        E = MBB->end();
        BI = MBB->getIterator();
        continue;
      }
      if (!DirtyLDS && I->mayStore())
        DirtyLDS = TII->isDS(*I) || (TII->isFLAT(*I) &&
                                     TII->mayAccessLDSThroughFlat(*I, TgSplit));
    }
  }

  if (ScratchVGPR)
    LIS->createAndComputeVirtRegInterval(ScratchVGPR).markNotSpillable();

  return Changed;
}

bool AMDGPUPreRAHazardRecognizerLegacy::runOnMachineFunction(
    MachineFunction &MF) {
  if (!needsLDSFlush(MF))
    return false;
  return AMDGPUPreRAHazardRecognizer().run(
      MF, getAnalysis<LiveIntervalsWrapperPass>().getLIS());
}

PreservedAnalyses
AMDGPUPreRAHazardRecognizerPass::run(MachineFunction &MF,
                                     MachineFunctionAnalysisManager &MFAM) {
  if (!needsLDSFlush(MF))
    return PreservedAnalyses::all();

  if (!AMDGPUPreRAHazardRecognizer().run(
          MF, MFAM.getResult<LiveIntervalsAnalysis>(MF)))
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserve<MachineRegisterClassAnalysis>();
  PA.preserve<MachineDominatorTreeAnalysis>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<LiveIntervalsAnalysis>();
  return PA;
}
