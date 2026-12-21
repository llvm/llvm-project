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
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallPtrSet.h"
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

  bool mayWriteLDS(const MachineInstr &MI, bool TgSplit) const;
  SmallPtrSet<const MachineBasicBlock *, 16>
  getCleanLDSOnEntry(MachineFunction &MF, bool TgSplit) const;
  bool handleAsyncLDSLoadStore(MachineInstr &MI, Register &SavedExec) const;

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

bool AMDGPUPreRAHazardRecognizer::handleAsyncLDSLoadStore(
    MachineInstr &MI, Register &SavedExec) const {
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
    if (LIS)
      LIS->InsertMachineInstrInMaps(SaveExecInst);
  } else if (LIS)
    LIS->removeInterval(SavedExec);

  MachineInstr &InitExec =
      *BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::S_MOV_B32), AMDGPU::EXEC_LO)
           .addImm(63);

  Register Zero = MRI->createVirtualRegister(&AMDGPU::VGPR_32RegClass);
  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::V_MOV_B32_e32), Zero).addImm(0);

  LLVMContext &Ctx = MF->getFunction().getContext();
  Type *PtrTy = PointerType::get(Ctx, AMDGPUAS::LOCAL_ADDRESS);
  MachineMemOperand *MMO = MF->getMachineMemOperand(
      MachinePointerInfo(ConstantPointerNull::get(PtrTy), 0),
      MachineMemOperand::MOLoad | MachineMemOperand::MOStore, 4, Align(4),
      MMOMetadata(), SyncScope::SingleThread, AtomicOrdering::Monotonic);
  BuildMI(*OrB, &MI, {}, TII->get(AMDGPU::DS_OR_B32_gfx9))
      .addReg(Zero)
      .addReg(Zero)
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
    LIS->InsertMachineInstrRangeInMaps(getBundleStart(InitExec.getIterator()),
                                       OrB->end());
    LIS->createAndComputeVirtRegInterval(SavedExec);
    LIS->createAndComputeVirtRegInterval(Zero);
    LIS->removeAllRegUnitsForPhysReg(AMDGPU::EXEC);
  }

  return true;
}

bool AMDGPUPreRAHazardRecognizer::mayWriteLDS(const MachineInstr &MI,
                                              bool TgSplit) const {
  if (MI.isCall() || MI.isInlineAsm())
    return true;
  if (!MI.mayStore())
    return false;
  return TII->isDS(MI) ||
         (TII->isFLAT(MI) && TII->mayAccessLDSThroughFlat(MI, TgSplit));
}

// Returns the blocks entered with no LDS write pending along any path, given
// that a flush is placed before each async LDS access reached with a pending
// write. The function entry is assumed to have a pending write.
SmallPtrSet<const MachineBasicBlock *, 16>
AMDGPUPreRAHazardRecognizer::getCleanLDSOnEntry(MachineFunction &MF,
                                                bool TgSplit) const {
  auto IsDirtyOnExit = [&](const MachineBasicBlock &MBB, bool Dirty) {
    for (const MachineInstr &MI : MBB) {
      if (Dirty && isAsyncLDSLoadStore(MI))
        Dirty = false;
      else if (!Dirty)
        Dirty = mayWriteLDS(MI, TgSplit);
    }
    return Dirty;
  };

  // Exit state of each block for a dirty and for a clean entry.
  ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
  DenseMap<const MachineBasicBlock *, std::pair<bool, bool>> DirtyOnExit;
  SmallPtrSet<const MachineBasicBlock *, 16> Clean;
  for (MachineBasicBlock *MBB : RPOT) {
    DirtyOnExit[MBB] = {IsDirtyOnExit(*MBB, true), IsDirtyOnExit(*MBB, false)};
    if (MBB != &MF.front())
      Clean.insert(MBB);
  }

  // Start with every block but the entry clean and drop the blocks reachable
  // from a dirty exit until nothing changes.
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (MachineBasicBlock *MBB : RPOT) {
      if (!Clean.contains(MBB))
        continue;
      for (const MachineBasicBlock *Pred : MBB->predecessors()) {
        auto It = DirtyOnExit.find(Pred);
        if (It == DirtyOnExit.end())
          continue; // Unreachable.
        if (Clean.contains(Pred) ? It->second.second : It->second.first) {
          Clean.erase(MBB);
          Changed = true;
          break;
        }
      }
    }
  }
  return Clean;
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

  bool TgSplit =
      ST->hasTgSplitSupport() && AMDGPU::isTgSplitEnabled(MF.getFunction());
  bool Changed = false;
  SmallPtrSet<const MachineBasicBlock *, 16> CleanOnEntry =
      getCleanLDSOnEntry(MF, TgSplit);

  for (MachineFunction::iterator BI = MF.begin(), BE = MF.end(); BI != BE;
       ++BI) {
    MachineBasicBlock *MBB = &*BI;
    Register SavedExec;
    bool DirtyLDS = !CleanOnEntry.contains(MBB);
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
      if (!DirtyLDS)
        DirtyLDS = mayWriteLDS(*I, TgSplit);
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
