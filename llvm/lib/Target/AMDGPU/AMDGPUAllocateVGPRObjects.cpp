//===- AMDGPUAllocateVGPRObjects.cpp - Place VGPR "as memory" objects -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Give each alloca in the VGPR ("as memory") address space the registers it
/// occupies, right after instruction selection. Every reference to its frame
/// index becomes its byte address in the address space, and its lifetime
/// markers become VGPR_LIFETIME_START and VGPR_LIFETIME_END, from which
/// AMDGPUPrivateObjectVGPRs builds the liveness that keeps register allocation
/// off those registers. Objects whose lifetimes do not overlap may share
/// registers. An object without a start marker, as every object is at -O0,
/// where instruction selection drops the markers, is live from function entry.
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "AMDGPUMachineInstrs.h"
#include "GCNSubtarget.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Instructions.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-allocate-vgpr-objects"

namespace {

struct VGPRObject {
  int FrameIndex;
  // In bytes, rounded up to whole registers, since two objects cannot share
  // one.
  unsigned Size;
  Align Alignment;
  unsigned Offset = 0;
};

class AMDGPUAllocateVGPRObjectsImpl {
public:
  AMDGPUAllocateVGPRObjectsImpl(MachineFunction &MF)
      : MF(MF), ST(MF.getSubtarget<GCNSubtarget>()), TII(*ST.getInstrInfo()),
        TRI(*ST.getRegisterInfo()) {}

  bool run();

private:
  MachineInstr *buildMarker(MachineBasicBlock &MBB,
                            MachineBasicBlock::iterator I, const DebugLoc &DL,
                            bool IsStart, unsigned Object);
  void convertMarkers();
  void computeInterference();
  void markVGPRs(BitVector &VGPRs, MCRegister Reg) const;
  BitVector getUnavailableVGPRs(unsigned NumVGPRs) const;
  bool place();
  Register buildAccess(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                       const DebugLoc &DL, const VGPRObject &Obj, unsigned Idx,
                       Register Value);
  void copyAroundCall(MachineInstr &Call, unsigned Object);
  void copyAroundCalls();
  void rewrite();

  MachineFunction &MF;
  const GCNSubtarget &ST;
  const SIInstrInfo &TII;
  const SIRegisterInfo &TRI;

  SmallVector<VGPRObject> Objects;
  DenseMap<int, unsigned> ObjectOfFrameIndex;
  DenseMap<const MachineInstr *, unsigned> ObjectOfMarker;
  DenseMap<const MachineBasicBlock *, BitVector> LiveIn;
  // For each object, the objects that are live at some point where it is.
  SmallVector<BitVector> Interference;
};

} // end anonymous namespace

MachineInstr *AMDGPUAllocateVGPRObjectsImpl::buildMarker(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, const DebugLoc &DL,
    bool IsStart, unsigned Object) {
  unsigned Opc =
      IsStart ? AMDGPU::VGPR_LIFETIME_START : AMDGPU::VGPR_LIFETIME_END;
  // The address is filled in once the object is placed.
  MachineInstr *Marker =
      BuildMI(MBB, I, DL, TII.get(Opc)).addImm(0).addImm(Objects[Object].Size);
  ObjectOfMarker[Marker] = Object;
  return Marker;
}

void AMDGPUAllocateVGPRObjectsImpl::convertMarkers() {
  BitVector HasStart(Objects.size());
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (!MI.isLifetimeMarker())
        continue;
      auto It = ObjectOfFrameIndex.find(MI.getOperand(0).getIndex());
      if (It == ObjectOfFrameIndex.end())
        continue;

      bool IsStart = MI.getOpcode() == TargetOpcode::LIFETIME_START;
      if (IsStart)
        HasStart.set(It->second);
      buildMarker(MBB, MI, MI.getDebugLoc(), IsStart, It->second);
      MI.eraseFromParent();
    }
  }

  // Start after the copies out of the argument registers, which an object may
  // occupy.
  MachineBasicBlock &Entry = MF.front();
  MachineBasicBlock::iterator I = Entry.begin();
  while (I != Entry.end() &&
         (I->isDebugInstr() ||
          (I->isCopy() && I->getOperand(1).getReg().isPhysical()))) {
    ++I;
  }
  for (unsigned Object : seq<unsigned>(Objects.size())) {
    if (!HasStart.test(Object))
      buildMarker(Entry, I, DebugLoc(), /*IsStart=*/true, Object);
  }
}

void AMDGPUAllocateVGPRObjectsImpl::computeInterference() {
  unsigned NumObjects = Objects.size();
  ReversePostOrderTraversal<MachineFunction *> RPOT(&MF);
  DenseMap<const MachineBasicBlock *, BitVector> LiveOut;
  for (const MachineBasicBlock *MBB : RPOT) {
    LiveIn[MBB].resize(NumObjects);
    LiveOut[MBB].resize(NumObjects);
  }

  for (bool Changed = true; Changed;) {
    Changed = false;
    for (const MachineBasicBlock *MBB : RPOT) {
      BitVector Live(NumObjects);
      for (const MachineBasicBlock *Pred : MBB->predecessors()) {
        auto It = LiveOut.find(Pred);
        if (It != LiveOut.end())
          Live |= It->second;
      }
      LiveIn[MBB] = Live;

      for (const MachineInstr &MI : *MBB) {
        auto It = ObjectOfMarker.find(&MI);
        if (It == ObjectOfMarker.end())
          continue;
        if (MI.getOpcode() == AMDGPU::VGPR_LIFETIME_START)
          Live.set(It->second);
        else
          Live.reset(It->second);
      }

      BitVector &Out = LiveOut[MBB];
      if (Out != Live) {
        Out = std::move(Live);
        Changed = true;
      }
    }
  }

  // Two objects interfere if both are live where one starts, or both are live
  // into a block.
  Interference.assign(NumObjects, BitVector(NumObjects));
  for (const MachineBasicBlock *MBB : RPOT) {
    BitVector Live = LiveIn[MBB];
    for (unsigned Object : Live.set_bits())
      Interference[Object] |= Live;

    for (const MachineInstr &MI : *MBB) {
      auto It = ObjectOfMarker.find(&MI);
      if (It == ObjectOfMarker.end())
        continue;
      unsigned Object = It->second;
      if (MI.getOpcode() != AMDGPU::VGPR_LIFETIME_START) {
        Live.reset(Object);
        continue;
      }
      Live.set(Object);
      Interference[Object] |= Live;
      for (unsigned Other : Live.set_bits())
        Interference[Other].set(Object);
    }
  }
}

void AMDGPUAllocateVGPRObjectsImpl::markVGPRs(BitVector &VGPRs,
                                              MCRegister Reg) const {
  for (MCRegister SubReg : TRI.subregs_inclusive(Reg)) {
    if (!AMDGPU::VGPR_32RegClass.contains(SubReg))
      continue;
    unsigned Idx = TRI.getHWRegIndex(SubReg);
    if (Idx < VGPRs.size())
      VGPRs.set(Idx);
  }
}

// Inline asm names its registers directly, so liveness cannot keep it off an
// object's registers. And LiveIntervals cannot recompute the live range of a
// register live into the function once AMDGPUPrivateObjectVGPRs adds the
// object's defs and uses: it would lose the incoming value.
BitVector
AMDGPUAllocateVGPRObjectsImpl::getUnavailableVGPRs(unsigned NumVGPRs) const {
  BitVector Unavailable(NumVGPRs);
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn : MF.front().liveins())
    markVGPRs(Unavailable, LiveIn.PhysReg);

  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      if (!MI.isInlineAsm())
        continue;
      for (const MachineOperand &MO : MI.operands()) {
        if (MO.isReg() && MO.getReg().isPhysical())
          markVGPRs(Unavailable, MO.getReg());
      }
    }
  }
  return Unavailable;
}

// First fit, largest first. The wave owns every register up to the last one
// it uses, so objects are packed from v0 upward.
bool AMDGPUAllocateVGPRObjectsImpl::place() {
  unsigned NumVGPRs =
      std::min(ST.getMaxNumVGPRs(MF),
               AMDGPUMI::VLoadStoreIdxInst::getNumIndexableVGPRs(MF));
  BitVector Unavailable = getUnavailableVGPRs(NumVGPRs);

  SmallVector<unsigned> Order = to_vector(seq<unsigned>(Objects.size()));
  stable_sort(Order, [&](unsigned A, unsigned B) {
    return Objects[A].Size > Objects[B].Size;
  });

  SmallVector<unsigned> Placed;
  unsigned End = 0;
  for (unsigned Object : Order) {
    VGPRObject &Obj = Objects[Object];
    unsigned Offset = 0;
    for (bool Conflict = Obj.Size != 0; Conflict;) {
      Conflict = false;
      for (unsigned Reg = Offset / 4, E = (Offset + Obj.Size) / 4; Reg != E;
           ++Reg) {
        if (Reg < NumVGPRs && Unavailable.test(Reg)) {
          Offset = alignTo((Reg + 1) * 4, Obj.Alignment);
          Conflict = true;
          break;
        }
      }
      if (Conflict)
        continue;

      for (unsigned Other : Placed) {
        const VGPRObject &OtherObj = Objects[Other];
        if (!Interference[Object].test(Other) ||
            Offset >= OtherObj.Offset + OtherObj.Size ||
            OtherObj.Offset >= Offset + Obj.Size) {
          continue;
        }
        Offset = alignTo(OtherObj.Offset + OtherObj.Size, Obj.Alignment);
        Conflict = true;
        break;
      }
    }
    Obj.Offset = Offset;
    End = std::max(End, Offset + Obj.Size);
    Placed.push_back(Object);
  }

  if (End <= NumVGPRs * 4)
    return true;

  const Function &F = MF.getFunction();
  F.getContext().diagnose(DiagnosticInfoResourceLimit(
      F, "vector registers for address space 13 objects", divideCeil(End, 4),
      NumVGPRs, DS_Error));
  return false;
}

// Read dword Idx of the object into a new register, or write Value to it, the
// way instruction selection accesses the address space.
Register AMDGPUAllocateVGPRObjectsImpl::buildAccess(
    MachineBasicBlock &MBB, MachineBasicBlock::iterator I, const DebugLoc &DL,
    const VGPRObject &Obj, unsigned Idx, Register Value) {
  MachineRegisterInfo &MRI = MF.getRegInfo();
  bool IsStore = Value.isValid();
  bool IsGPRIdx = ST.useVGPRIndexMode();
  unsigned Offset = Obj.Offset + 4 * Idx;

  Register Index;
  if (IsGPRIdx) {
    Index = MRI.createVirtualRegister(&AMDGPU::SReg_32RegClass);
    BuildMI(MBB, I, DL, TII.get(AMDGPU::S_MOV_B32), Index).addImm(0);
  } else {
    BuildMI(MBB, I, DL, TII.get(AMDGPU::S_MOV_B32), AMDGPU::M0).addImm(0);
  }

  const AMDGPU::VLdStIdxOpcodeInfo *Info =
      AMDGPU::getVLdStIdxOpcodeInfoByKey(32, IsStore, IsGPRIdx);
  MachineInstrBuilder Access = BuildMI(MBB, I, DL, TII.get(Info->Opcode));
  if (IsStore) {
    Access.addReg(Value);
  } else {
    Value = MRI.createVirtualRegister(&AMDGPU::VGPR_32RegClass);
    Access.addDef(Value);
  }
  if (IsGPRIdx)
    Access.addReg(Index);
  Access.addImm(Offset / 4)
      .addMemOperand(MF.getMachineMemOperand(
          MachinePointerInfo(AMDGPUAS::VGPR, Offset),
          IsStore ? MachineMemOperand::MOStore : MachineMemOperand::MOLoad,
          LLT::scalar(32), Align(4)));
  return Value;
}

// The call may clobber the object's registers, so the object is copied into
// virtual registers before the call and back after it, and is not live in
// between. The copies are accesses of the object, which keeps them in order
// with its other accesses, and register allocation keeps their values across
// the call as it does any other's.
void AMDGPUAllocateVGPRObjectsImpl::copyAroundCall(MachineInstr &Call,
                                                   unsigned Object) {
  const VGPRObject &Obj = Objects[Object];
  const uint32_t *Mask = nullptr;
  for (const MachineOperand &MO : Call.operands()) {
    if (MO.isRegMask())
      Mask = MO.getRegMask();
  }
  if (Mask && none_of(seq(Obj.Size / 4), [&](unsigned Idx) {
        return MachineOperand::clobbersPhysReg(
            Mask, AMDGPU::VGPR_32RegClass.getRegister(Obj.Offset / 4 + Idx));
      })) {
    return;
  }

  // The arguments are copied into their registers after the call frame setup,
  // and the results out of theirs after the call.
  MachineBasicBlock &MBB = *Call.getParent();
  MachineBasicBlock::iterator CopyOutBefore = Call.getIterator();
  while (CopyOutBefore != MBB.begin() &&
         CopyOutBefore->getOpcode() != TII.getCallFrameSetupOpcode()) {
    --CopyOutBefore;
  }
  MachineBasicBlock::iterator CopyInBefore = std::next(Call.getIterator());
  while (CopyInBefore != MBB.end() &&
         (CopyInBefore->getOpcode() == TII.getCallFrameDestroyOpcode() ||
          (CopyInBefore->isCopy() &&
           CopyInBefore->getOperand(1).getReg().isPhysical()))) {
    ++CopyInBefore;
  }

  const DebugLoc &DL = Call.getDebugLoc();
  SmallVector<Register> Values;
  for (unsigned Idx : seq(Obj.Size / 4))
    Values.push_back(buildAccess(MBB, CopyOutBefore, DL, Obj, Idx, Register()));
  buildMarker(MBB, CopyOutBefore, DL, /*IsStart=*/false, Object);
  buildMarker(MBB, CopyInBefore, DL, /*IsStart=*/true, Object);
  for (auto [Idx, Value] : enumerate(Values))
    buildAccess(MBB, CopyInBefore, DL, Obj, Idx, Value);
}

void AMDGPUAllocateVGPRObjectsImpl::copyAroundCalls() {
  for (MachineBasicBlock &MBB : MF) {
    auto LiveInIt = LiveIn.find(&MBB);
    if (LiveInIt == LiveIn.end())
      continue;
    BitVector Live = LiveInIt->second;
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      auto MarkerIt = ObjectOfMarker.find(&MI);
      if (MarkerIt != ObjectOfMarker.end()) {
        if (MI.getOpcode() == AMDGPU::VGPR_LIFETIME_START)
          Live.set(MarkerIt->second);
        else
          Live.reset(MarkerIt->second);
        continue;
      }
      // A tail call leaves the function, where every object is dead.
      if (!MI.isCall() || MI.isTerminator())
        continue;
      for (unsigned Object : Live.set_bits())
        copyAroundCall(MI, Object);
    }
  }
}

void AMDGPUAllocateVGPRObjectsImpl::rewrite() {
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      auto MarkerIt = ObjectOfMarker.find(&MI);
      if (MarkerIt != ObjectOfMarker.end()) {
        MI.getOperand(0).setImm(Objects[MarkerIt->second].Offset);
        continue;
      }

      for (MachineOperand &MO : MI.operands()) {
        if (!MO.isFI())
          continue;
        auto It = ObjectOfFrameIndex.find(MO.getIndex());
        if (It == ObjectOfFrameIndex.end())
          continue;
        // The debug info cannot describe an object in registers yet.
        if (MI.isDebugInstr())
          MO.ChangeToRegister(Register(), /*isDef=*/false);
        else
          MO.ChangeToImmediate(Objects[It->second].Offset);
      }
    }
  }

  MachineFrameInfo &MFI = MF.getFrameInfo();
  for (const VGPRObject &Obj : Objects)
    MFI.RemoveStackObject(Obj.FrameIndex);
  erase_if(MF.getVariableDbgInfo(),
           [&](const MachineFunction::VariableDbgInfo &VI) {
             return VI.inStackSlot() &&
                    ObjectOfFrameIndex.contains(VI.getStackSlot());
           });
}

bool AMDGPUAllocateVGPRObjectsImpl::run() {
  if (MF.getProperties().hasFailedISel())
    return false;

  MachineFrameInfo &MFI = MF.getFrameInfo();
  for (int FI : seq(MFI.getObjectIndexBegin(), MFI.getObjectIndexEnd())) {
    const AllocaInst *Alloca = MFI.getObjectAllocation(FI);
    if (MFI.isDeadObjectIndex(FI) || !Alloca ||
        Alloca->getAddressSpace() != AMDGPUAS::VGPR) {
      continue;
    }
    ObjectOfFrameIndex[FI] = Objects.size();
    Objects.push_back({FI,
                       static_cast<unsigned>(alignTo(MFI.getObjectSize(FI), 4)),
                       std::max(MFI.getObjectAlign(FI), Align(4))});
  }
  if (Objects.empty())
    return false;

  convertMarkers();
  computeInterference();
  if (place()) {
    copyAroundCalls();
  } else {
    // Name no registers after the error.
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : make_early_inc_range(MBB)) {
        if (ObjectOfMarker.erase(&MI))
          MI.eraseFromParent();
      }
    }
  }
  rewrite();
  return true;
}

namespace {

class AMDGPUAllocateVGPRObjectsLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUAllocateVGPRObjectsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return AMDGPUAllocateVGPRObjectsImpl(MF).run();
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  StringRef getPassName() const override {
    return "AMDGPU Allocate VGPR Objects";
  }
};

} // end anonymous namespace

PreservedAnalyses
AMDGPUAllocateVGPRObjectsPass::run(MachineFunction &MF,
                                   MachineFunctionAnalysisManager &MFAM) {
  if (!AMDGPUAllocateVGPRObjectsImpl(MF).run())
    return PreservedAnalyses::all();

  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

char AMDGPUAllocateVGPRObjectsLegacy::ID = 0;

char &llvm::AMDGPUAllocateVGPRObjectsLegacyID =
    AMDGPUAllocateVGPRObjectsLegacy::ID;

INITIALIZE_PASS(AMDGPUAllocateVGPRObjectsLegacy, DEBUG_TYPE,
                "AMDGPU Allocate VGPR Objects", false, false)
