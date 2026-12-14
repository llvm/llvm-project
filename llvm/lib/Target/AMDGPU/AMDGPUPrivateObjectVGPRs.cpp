//===- AMDGPUPrivateObjectVGPRs.cpp - Private object VGPRs ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Keep register allocation off the registers of each object in the VGPR
/// ("as memory") address space while the object is live. Each
/// VGPR_LIFETIME_START gets an implicit def of the object's registers and each
/// VGPR_LIFETIME_END a killed implicit use, blocks the object is live into
/// list them as live-ins, and an object still live where the function ends
/// gets an end there. A register cannot be live across blocks while the
/// function has PHIs, so this runs after PHI elimination.
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "AMDGPUMachineInstrs.h"
#include "GCNSubtarget.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/SlotIndexes.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-private-object-vgprs"

namespace {

struct PrivateObject {
  unsigned Offset;
  unsigned Size;
  SmallVector<MCPhysReg> Regs;
};

class AMDGPUPrivateObjectVGPRsImpl {
public:
  AMDGPUPrivateObjectVGPRsImpl(MachineFunction &MF, LiveIntervals *LIS)
      : MF(MF), TII(*MF.getSubtarget<GCNSubtarget>().getInstrInfo()), LIS(LIS) {
  }

  bool run();

private:
  unsigned getObject(const AMDGPUMI::VGPRLifetimeInst &Marker);
  void addLiveness(MachineInstr &Marker, unsigned Object);
  BitVector applyMarkers(const MachineBasicBlock &MBB, BitVector Live) const;
  void computeLiveIns();
  void endAtExits();

  MachineFunction &MF;
  const SIInstrInfo &TII;
  LiveIntervals *LIS;

  // Objects are told apart by where they are. Two objects in the same place
  // are never live at once, so they can be treated as one.
  SmallVector<PrivateObject> Objects;
  DenseMap<std::pair<unsigned, unsigned>, unsigned> ObjectOfPlace;
  DenseMap<const MachineBasicBlock *, BitVector> LiveIn;
};

} // end anonymous namespace

unsigned AMDGPUPrivateObjectVGPRsImpl::getObject(
    const AMDGPUMI::VGPRLifetimeInst &Marker) {
  auto [It, Inserted] = ObjectOfPlace.try_emplace(
      {Marker.getOffset(), Marker.getSize()}, Objects.size());
  if (!Inserted)
    return It->second;

  PrivateObject &Obj = Objects.emplace_back();
  Obj.Offset = Marker.getOffset();
  Obj.Size = Marker.getSize();
  for (unsigned Idx : seq(Marker.getNumVGPRs())) {
    Obj.Regs.push_back(
        AMDGPU::VGPR_32RegClass.getRegister(Marker.getFirstVGPR() + Idx));
  }
  return It->second;
}

void AMDGPUPrivateObjectVGPRsImpl::addLiveness(MachineInstr &Marker,
                                               unsigned Object) {
  bool IsStart = Marker.getOpcode() == AMDGPU::VGPR_LIFETIME_START;
  for (MCPhysReg Reg : Objects[Object].Regs) {
    Marker.addOperand(MachineOperand::CreateReg(
        Reg, /*isDef=*/IsStart, /*isImp=*/true, /*isKill=*/!IsStart));
  }
}

BitVector
AMDGPUPrivateObjectVGPRsImpl::applyMarkers(const MachineBasicBlock &MBB,
                                           BitVector Live) const {
  for (const MachineInstr &MI : MBB) {
    const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI);
    if (!Marker)
      continue;
    unsigned Object =
        ObjectOfPlace.at({Marker->getOffset(), Marker->getSize()});
    if (Marker->isStart())
      Live.set(Object);
    else
      Live.reset(Object);
  }
  return Live;
}

// An object is live into a block if it is live out of a predecessor.
void AMDGPUPrivateObjectVGPRsImpl::computeLiveIns() {
  ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
  DenseMap<const MachineBasicBlock *, BitVector> LiveOut;
  for (const MachineBasicBlock *MBB : RPOT) {
    LiveIn[MBB].resize(Objects.size());
    LiveOut[MBB].resize(Objects.size());
  }

  for (bool Changed = true; Changed;) {
    Changed = false;
    for (const MachineBasicBlock *MBB : RPOT) {
      BitVector &In = LiveIn[MBB];
      for (const MachineBasicBlock *Pred : MBB->predecessors()) {
        auto It = LiveOut.find(Pred);
        if (It != LiveOut.end())
          In |= It->second;
      }
      BitVector Out = applyMarkers(*MBB, In);
      BitVector &OldOut = LiveOut[MBB];
      if (Out != OldOut) {
        OldOut = std::move(Out);
        Changed = true;
      }
    }
  }

  for (MachineBasicBlock *MBB : RPOT) {
    for (unsigned Object : LiveIn[MBB].set_bits()) {
      for (MCPhysReg Reg : Objects[Object].Regs) {
        if (!MBB->isLiveIn(Reg))
          MBB->addLiveIn(Reg);
      }
    }
  }
}

// A start without an end is legal in the incoming IR, and at -O0 there is no
// end at all, so close every object still live where the function ends.
void AMDGPUPrivateObjectVGPRsImpl::endAtExits() {
  for (MachineBasicBlock &MBB : MF) {
    auto LiveInIt = LiveIn.find(&MBB);
    if (!MBB.succ_empty() || LiveInIt == LiveIn.end())
      continue;
    BitVector Live = applyMarkers(MBB, LiveInIt->second);
    if (Live.none())
      continue;

    // Right after the last access, so the copies into the return value
    // registers, which an object may occupy, come after the end.
    MachineBasicBlock::iterator I = MBB.getFirstTerminator();
    while (I != MBB.begin()) {
      MachineBasicBlock::iterator Prev = std::prev(I);
      if (isa<AMDGPUMI::VLoadStoreIdxInst>(*Prev) ||
          isa<AMDGPUMI::VGPRLifetimeInst>(*Prev)) {
        break;
      }
      I = Prev;
    }

    for (unsigned Object : Live.set_bits()) {
      const PrivateObject &Obj = Objects[Object];
      MachineInstr *End =
          BuildMI(MBB, I, DebugLoc(), TII.get(AMDGPU::VGPR_LIFETIME_END))
              .addImm(Obj.Offset)
              .addImm(Obj.Size);
      addLiveness(*End, Object);
      if (LIS)
        LIS->InsertMachineInstrInMaps(*End);
    }
  }
}

bool AMDGPUPrivateObjectVGPRsImpl::run() {
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI))
        addLiveness(MI, getObject(*Marker));
    }
  }
  if (Objects.empty())
    return false;

  computeLiveIns();
  endAtExits();

  // Recomputed from the new defs and uses when next needed. That would lose
  // the incoming value of a register live into the function, so
  // AMDGPUAllocateVGPRObjects places no object on one.
  if (LIS) {
    for (const PrivateObject &Obj : Objects) {
      for (MCPhysReg Reg : Obj.Regs)
        LIS->removeAllRegUnitsForPhysReg(Reg);
    }
  }
  return true;
}

namespace {

class AMDGPUPrivateObjectVGPRsLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUPrivateObjectVGPRsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    LiveIntervals *LIS = nullptr;
    if (auto *LISWrapper = getAnalysisIfAvailable<LiveIntervalsWrapperPass>())
      LIS = &LISWrapper->getLIS();
    return AMDGPUPrivateObjectVGPRsImpl(MF, LIS).run();
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addPreserved<SlotIndexesWrapperPass>();
    AU.addPreserved<LiveIntervalsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  StringRef getPassName() const override {
    return "AMDGPU Private Object VGPRs";
  }
};

} // end anonymous namespace

PreservedAnalyses
AMDGPUPrivateObjectVGPRsPass::run(MachineFunction &MF,
                                  MachineFunctionAnalysisManager &MFAM) {
  LiveIntervals *LIS = MFAM.getCachedResult<LiveIntervalsAnalysis>(MF);
  if (!AMDGPUPrivateObjectVGPRsImpl(MF, LIS).run())
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<LiveIntervalsAnalysis>();
  return PA;
}

char AMDGPUPrivateObjectVGPRsLegacy::ID = 0;

char &llvm::AMDGPUPrivateObjectVGPRsLegacyID =
    AMDGPUPrivateObjectVGPRsLegacy::ID;

INITIALIZE_PASS(AMDGPUPrivateObjectVGPRsLegacy, DEBUG_TYPE,
                "AMDGPU Private Object VGPRs", false, false)
