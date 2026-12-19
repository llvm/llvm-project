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
/// VGPR_LIFETIME_END an implicit use, blocks the object is live into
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
  MachineInstr *buildMarker(MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator I, bool IsStart,
                            unsigned Object);
  void addLiveness(MachineInstr &Marker, unsigned Object);
  BitVector applyMarkers(const MachineBasicBlock &MBB, BitVector Live) const;
  void computeLiveness();
  bool startOnEveryPath();
  void addLiveness();
  void addLiveIns();
  void endAtExits();

  MachineFunction &MF;
  const SIInstrInfo &TII;
  LiveIntervals *LIS;

  // Objects are told apart by where they are. Two objects in the same place
  // are never live at once, so they can be treated as one.
  SmallVector<PrivateObject> Objects;
  DenseMap<std::pair<unsigned, unsigned>, unsigned> ObjectOfPlace;
  DenseMap<MachineBasicBlock *, BitVector> LiveIn;
  DenseMap<MachineBasicBlock *, BitVector> LiveOut;
};

} // end anonymous namespace

static std::pair<unsigned, unsigned>
getPlace(const AMDGPUMI::VGPRLifetimeInst &Marker) {
  return {Marker.getOffset(), Marker.getSize()};
}

unsigned AMDGPUPrivateObjectVGPRsImpl::getObject(
    const AMDGPUMI::VGPRLifetimeInst &Marker) {
  auto [It, Inserted] =
      ObjectOfPlace.try_emplace(getPlace(Marker), Objects.size());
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

MachineInstr *
AMDGPUPrivateObjectVGPRsImpl::buildMarker(MachineBasicBlock &MBB,
                                          MachineBasicBlock::iterator I,
                                          bool IsStart, unsigned Object) {
  const PrivateObject &Obj = Objects[Object];
  unsigned Opc =
      IsStart ? AMDGPU::VGPR_LIFETIME_START : AMDGPU::VGPR_LIFETIME_END;
  MachineInstr *Marker = BuildMI(MBB, I, DebugLoc(), TII.get(Opc))
                             .addImm(Obj.Offset)
                             .addImm(Obj.Size)
                             .addMemOperand(MF.getMachineMemOperand(
                                 MachinePointerInfo(AMDGPUAS::VGPR, Obj.Offset),
                                 MachineMemOperand::MOStore,
                                 LocationSize::precise(Obj.Size), Align(4)));
  if (LIS)
    LIS->InsertMachineInstrInMaps(*Marker);
  return Marker;
}

void AMDGPUPrivateObjectVGPRsImpl::addLiveness(MachineInstr &Marker,
                                               unsigned Object) {
  bool IsStart = cast<AMDGPUMI::VGPRLifetimeInst>(Marker).isStart();
  for (MCPhysReg Reg : Objects[Object].Regs) {
    Marker.addOperand(
        MachineOperand::CreateReg(Reg, /*isDef=*/IsStart, /*isImp=*/true));
  }
}

BitVector
AMDGPUPrivateObjectVGPRsImpl::applyMarkers(const MachineBasicBlock &MBB,
                                           BitVector Live) const {
  for (const MachineInstr &MI : MBB) {
    const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI);
    if (!Marker)
      continue;
    unsigned Object = ObjectOfPlace.at(getPlace(*Marker));
    if (Marker->isStart())
      Live.set(Object);
    else
      Live.reset(Object);
  }
  return Live;
}

// An object is live into a block if it is live out of a predecessor.
void AMDGPUPrivateObjectVGPRsImpl::computeLiveness() {
  ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
  LiveIn.clear();
  LiveOut.clear();
  for (MachineBasicBlock *MBB : RPOT) {
    LiveIn[MBB].resize(Objects.size());
    LiveOut[MBB].resize(Objects.size());
  }

  for (bool Changed = true; Changed;) {
    Changed = false;
    for (MachineBasicBlock *MBB : RPOT) {
      BitVector &In = LiveIn[MBB];
      for (MachineBasicBlock *Pred : MBB->predecessors()) {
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
}

// An object live into a block must have a def of its registers on every path
// into it, or LiveIntervals rejects the uses. Start it at the end of each
// predecessor it is not live out of; its contents are undefined there anyway.
// Returns whether it added a start.
bool AMDGPUPrivateObjectVGPRsImpl::startOnEveryPath() {
  bool Added = false;
  for (MachineBasicBlock &MBB : MF) {
    auto InIt = LiveIn.find(&MBB);
    if (InIt == LiveIn.end())
      continue;
    for (MachineBasicBlock *Pred : MBB.predecessors()) {
      auto OutIt = LiveOut.find(Pred);
      if (OutIt == LiveOut.end())
        continue;
      BitVector Missing = InIt->second;
      Missing.reset(OutIt->second);
      for (unsigned Object : Missing.set_bits()) {
        buildMarker(*Pred, Pred->getFirstTerminator(), /*IsStart=*/true,
                    Object);
        OutIt->second.set(Object);
        Added = true;
      }
    }
  }
  return Added;
}

// A start where the object is already live would let register allocation reuse
// its registers before the start, and the object's contents may stay as they
// are there anyway. An end where the object is not live ends nothing and would
// read registers nothing defined. Both are dropped.
void AMDGPUPrivateObjectVGPRsImpl::addLiveness() {
  for (MachineBasicBlock &MBB : MF) {
    auto LiveInIt = LiveIn.find(&MBB);
    if (LiveInIt == LiveIn.end())
      continue;
    BitVector Live = LiveInIt->second;
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI);
      if (!Marker)
        continue;
      unsigned Object = ObjectOfPlace.at(getPlace(*Marker));
      if (Live.test(Object) == Marker->isStart()) {
        if (LIS)
          LIS->RemoveMachineInstrFromMaps(MI);
        MI.eraseFromParent();
        continue;
      }
      Live.flip(Object);
      addLiveness(MI, Object);
    }
  }
}

void AMDGPUPrivateObjectVGPRsImpl::addLiveIns() {
  for (MachineBasicBlock &MBB : MF) {
    auto LiveInIt = LiveIn.find(&MBB);
    if (LiveInIt == LiveIn.end() || LiveInIt->second.none())
      continue;
    for (unsigned Object : LiveInIt->second.set_bits()) {
      for (MCPhysReg Reg : Objects[Object].Regs)
        MBB.addLiveIn(Reg);
    }
    MBB.sortUniqueLiveIns();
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

    for (unsigned Object : Live.set_bits())
      addLiveness(*buildMarker(MBB, I, /*IsStart=*/false, Object), Object);
  }
}

bool AMDGPUPrivateObjectVGPRsImpl::run() {
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI))
        getObject(*Marker);
    }
  }
  if (Objects.empty())
    return false;

  do {
    computeLiveness();
  } while (startOnEveryPath());
  addLiveness();
  addLiveIns();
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

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoPHIs();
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

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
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
