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
/// registers. An object without a start marker is live from function entry.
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
  VGPRObject(int FrameIndex, uint64_t Size, Align Alignment)
      : FrameIndex(FrameIndex), Size(Size), Alignment(Alignment) {}

  int FrameIndex;
  // In bytes, rounded up to whole registers, since two objects cannot share
  // one.
  uint64_t Size;
  Align Alignment;
  uint64_t Offset = 0;
};

class AMDGPUAllocateVGPRObjectsImpl {
public:
  AMDGPUAllocateVGPRObjectsImpl(MachineFunction &MF)
      : MF(MF), ST(MF.getSubtarget<GCNSubtarget>()), TII(*ST.getInstrInfo()),
        TRI(*ST.getRegisterInfo()) {}

  bool run();

private:
  std::optional<unsigned> getObjectOfFrameIndex(int FI) const;
  unsigned getObject(const MachineInstr &Marker) const;
  void buildMarker(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                   const DebugLoc &DL, bool IsStart, unsigned Object);
  void markUnavailable(MCRegister Reg);
  void findUnavailableVGPRs();
  void convertMarkers();
  void computeInterference();
  uint64_t findOffset(unsigned Object, ArrayRef<unsigned> Placed) const;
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

  // The VGPRs objects may take, and those of them they must not.
  unsigned NumVGPRs = 0;
  BitVector Unavailable;

  SmallVector<VGPRObject> Objects;
  // The object of each frame index that is one. Fixed objects, whose indices
  // are negative, never are.
  SmallVector<std::optional<unsigned>> ObjectOfFrameIndex;
  DenseMap<const MachineBasicBlock *, BitVector> LiveIn;
  // For each object, the objects that are live at some point where it is.
  SmallVector<BitVector> Interference;
};

} // end anonymous namespace

std::optional<unsigned>
AMDGPUAllocateVGPRObjectsImpl::getObjectOfFrameIndex(int FI) const {
  if (FI < 0)
    return std::nullopt;
  return ObjectOfFrameIndex[FI];
}

// Until the objects are placed, their markers name them by frame index.
unsigned
AMDGPUAllocateVGPRObjectsImpl::getObject(const MachineInstr &Marker) const {
  return *getObjectOfFrameIndex(Marker.getOperand(0).getIndex());
}

void AMDGPUAllocateVGPRObjectsImpl::buildMarker(MachineBasicBlock &MBB,
                                                MachineBasicBlock::iterator I,
                                                const DebugLoc &DL,
                                                bool IsStart, unsigned Object) {
  const VGPRObject &Obj = Objects[Object];
  unsigned Opc =
      IsStart ? AMDGPU::VGPR_LIFETIME_START : AMDGPU::VGPR_LIFETIME_END;
  BuildMI(MBB, I, DL, TII.get(Opc))
      .addFrameIndex(Obj.FrameIndex)
      .addImm(Obj.Size);
}

// Super-registers too, for a 16-bit half.
void AMDGPUAllocateVGPRObjectsImpl::markUnavailable(MCRegister Reg) {
  for (MCRegister R : TRI.sub_and_superregs_inclusive(Reg)) {
    if (!AMDGPU::VGPR_32RegClass.contains(R))
      continue;
    unsigned Idx = TRI.getHWRegIndex(R);
    if (Idx < NumVGPRs)
      Unavailable.set(Idx);
  }
}

// Reserved registers are not for objects. And LiveIntervals cannot recompute
// the live range of a register live into the function once
// AMDGPUPrivateObjectVGPRs adds the object's defs and uses: it would lose the
// incoming value.
void AMDGPUAllocateVGPRObjectsImpl::findUnavailableVGPRs() {
  NumVGPRs = std::min(ST.getMaxNumVectorRegs(MF.getFunction()).first,
                      AMDGPUMI::VLoadStoreIdxInst::getNumIndexableVGPRs(MF));
  Unavailable.resize(NumVGPRs);
  BitVector Reserved = TRI.getReservedRegs(MF);
  for (unsigned Idx : seq(NumVGPRs)) {
    if (Reserved.test(AMDGPU::VGPR_32RegClass.getRegister(Idx)))
      Unavailable.set(Idx);
  }
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn : MF.front().liveins())
    markUnavailable(LiveIn.PhysReg);
}

// Also keeps objects off the registers inline asm names: it names them
// directly, so liveness cannot keep it off an object's.
void AMDGPUAllocateVGPRObjectsImpl::convertMarkers() {
  BitVector HasStart(Objects.size());
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : make_early_inc_range(MBB)) {
      if (MI.isInlineAsm()) {
        for (const MachineOperand &MO : MI.operands()) {
          if (MO.isReg() && MO.getReg().isPhysical())
            markUnavailable(MO.getReg());
        }
        continue;
      }

      if (!MI.isLifetimeMarker())
        continue;
      std::optional<unsigned> Object =
          getObjectOfFrameIndex(MI.getOperand(0).getIndex());
      if (!Object)
        continue;

      // An object with no registers needs no live range.
      if (Objects[*Object].Size != 0) {
        bool IsStart = MI.getOpcode() == TargetOpcode::LIFETIME_START;
        if (IsStart)
          HasStart.set(*Object);
        buildMarker(MBB, MI, MI.getDebugLoc(), IsStart, *Object);
      }
      MI.eraseFromParent();
    }
  }

  MachineBasicBlock &Entry = MF.front();
  MachineBasicBlock::iterator I = Entry.begin();
  for (unsigned Object : seq<unsigned>(Objects.size())) {
    if (!HasStart.test(Object) && Objects[Object].Size != 0)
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
        if (const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI))
          Live[getObject(MI)] = Marker->isStart();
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
      const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI);
      if (!Marker)
        continue;
      unsigned Object = getObject(MI);
      if (!Marker->isStart()) {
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

// The lowest suitably aligned offset at which the object takes no unavailable
// register and overlaps no placed object it interferes with. It may be past
// the registers the function can use, so that the limit error counts what all
// objects need.
uint64_t
AMDGPUAllocateVGPRObjectsImpl::findOffset(unsigned Object,
                                          ArrayRef<unsigned> Placed) const {
  const VGPRObject &Obj = Objects[Object];
  uint64_t Offset = 0;
  while (true) {
    uint64_t Next = Offset;
    int Reg = Unavailable.find_first_in(
        std::min<uint64_t>(Offset / 4, NumVGPRs),
        std::min<uint64_t>((Offset + Obj.Size) / 4, NumVGPRs));
    if (Reg != -1) {
      Next = alignTo(4 * uint64_t(Reg + 1), Obj.Alignment);
    } else {
      for (unsigned Other : Placed) {
        const VGPRObject &OtherObj = Objects[Other];
        if (Interference[Object].test(Other) &&
            Offset < OtherObj.Offset + OtherObj.Size &&
            OtherObj.Offset < Offset + Obj.Size) {
          Next = alignTo(OtherObj.Offset + OtherObj.Size, Obj.Alignment);
          break;
        }
      }
    }
    if (Next == Offset)
      return Offset;
    Offset = Next;
  }
}

// First fit, largest first. The wave owns every register up to the last one
// it uses, so objects are packed from v0 upward.
bool AMDGPUAllocateVGPRObjectsImpl::place() {
  SmallVector<unsigned> Order = to_vector(seq<unsigned>(Objects.size()));
  stable_sort(Order, [&](unsigned A, unsigned B) {
    return Objects[A].Size > Objects[B].Size;
  });

  SmallVector<unsigned> Placed;
  uint64_t End = 0;
  for (unsigned Object : Order) {
    VGPRObject &Obj = Objects[Object];
    if (Obj.Size == 0)
      continue;
    Obj.Offset = findOffset(Object, Placed);
    End = std::max(End, Obj.Offset + Obj.Size);
    Placed.push_back(Object);
  }

  if (End <= 4 * uint64_t(NumVGPRs))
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

static bool clobbersObject(const uint32_t *Mask, const VGPRObject &Obj) {
  return any_of(seq(Obj.Size / 4), [&](uint64_t Idx) {
    return MachineOperand::clobbersPhysReg(
        Mask, AMDGPU::VGPR_32RegClass.getRegister(Obj.Offset / 4 + Idx));
  });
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
  if (Mask && !clobbersObject(Mask, Obj))
    return;

  // The arguments are copied into their registers after the call frame setup,
  // and the results out of theirs after the call.
  MachineBasicBlock &MBB = *Call.getParent();
  MachineBasicBlock::iterator CopyOutBefore = Call.getIterator();
  while (CopyOutBefore->getOpcode() != TII.getCallFrameSetupOpcode()) {
    assert(CopyOutBefore != MBB.begin() && "call without a call frame setup");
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
      if (const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI)) {
        Live[getObject(MI)] = Marker->isStart();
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
      for (MachineOperand &MO : MI.operands()) {
        if (!MO.isFI())
          continue;
        std::optional<unsigned> Object = getObjectOfFrameIndex(MO.getIndex());
        if (!Object)
          continue;
        // The debug info cannot describe an object in registers yet.
        if (MI.isDebugInstr())
          MO.ChangeToRegister(Register(), /*isDef=*/false);
        else
          MO.ChangeToImmediate(Objects[*Object].Offset);
      }

      // A store of the whole object that names no IR value. Objects that
      // share registers are different allocas, which alias analysis takes to
      // be disjoint, and until AMDGPUPrivateObjectVGPRs gives the markers
      // registers nothing else keeps one object's end before the next one's
      // start.
      if (const auto *Marker = dyn_cast<AMDGPUMI::VGPRLifetimeInst>(&MI)) {
        MI.addMemOperand(
            MF, MF.getMachineMemOperand(
                    MachinePointerInfo(AMDGPUAS::VGPR, Marker->getOffset()),
                    MachineMemOperand::MOStore,
                    LocationSize::precise(Marker->getSize()), Align(4)));
      }
    }
  }

  MachineFrameInfo &MFI = MF.getFrameInfo();
  for (const VGPRObject &Obj : Objects)
    MFI.RemoveStackObject(Obj.FrameIndex);
  erase_if(
      MF.getVariableDbgInfo(), [&](const MachineFunction::VariableDbgInfo &VI) {
        return VI.inStackSlot() && getObjectOfFrameIndex(VI.getStackSlot());
      });
}

bool AMDGPUAllocateVGPRObjectsImpl::run() {
  if (MF.getProperties().hasFailedISel())
    return false;

  MachineFrameInfo &MFI = MF.getFrameInfo();
  ObjectOfFrameIndex.resize(MFI.getObjectIndexEnd());
  for (int FI : seq(MFI.getObjectIndexBegin(), MFI.getObjectIndexEnd())) {
    const AllocaInst *Alloca = MFI.getObjectAllocation(FI);
    if (MFI.isDeadObjectIndex(FI) || !Alloca ||
        Alloca->getAddressSpace() != AMDGPUAS::VGPR) {
      continue;
    }
    ObjectOfFrameIndex[FI] = Objects.size();
    Objects.emplace_back(FI, alignTo(MFI.getObjectSize(FI), 4),
                         std::max(MFI.getObjectAlign(FI), Align(4)));
  }
  if (Objects.empty())
    return false;

  findUnavailableVGPRs();
  convertMarkers();
  computeInterference();
  if (place()) {
    copyAroundCalls();
  } else {
    // Name no registers after the error.
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : make_early_inc_range(MBB)) {
        if (isa<AMDGPUMI::VGPRLifetimeInst>(MI))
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

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}

char AMDGPUAllocateVGPRObjectsLegacy::ID = 0;

char &llvm::AMDGPUAllocateVGPRObjectsLegacyID =
    AMDGPUAllocateVGPRObjectsLegacy::ID;

INITIALIZE_PASS(AMDGPUAllocateVGPRObjectsLegacy, DEBUG_TYPE,
                "AMDGPU Allocate VGPR Objects", false, false)
