//===-- X86MachineFunctionInfo.cpp - X86 machine function info ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "X86MachineFunctionInfo.h"
#include "X86InstrInfo.h"
#include "X86RegisterInfo.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DiagnosticInfo.h"

using namespace llvm;

yaml::X86MachineFunctionInfo::X86MachineFunctionInfo(
    const llvm::X86MachineFunctionInfo &MFI)
    : AMXProgModel(MFI.getAMXProgModel()), ACEProgModel(MFI.getACEProgModel()),
      HasVAStartSaveXMMRegs(MFI.getHasVAStartSaveXMMRegs()) {}

void yaml::X86MachineFunctionInfo::mappingImpl(yaml::IO &YamlIO) {
  MappingTraits<X86MachineFunctionInfo>::mapping(YamlIO, *this);
}

MachineFunctionInfo *X86MachineFunctionInfo::clone(
    BumpPtrAllocator &Allocator, MachineFunction &DestMF,
    const DenseMap<MachineBasicBlock *, MachineBasicBlock *> &Src2DstMBB)
    const {
  return DestMF.cloneInfo<X86MachineFunctionInfo>(*this);
}

void X86MachineFunctionInfo::initializeBaseYamlFields(
    const yaml::X86MachineFunctionInfo &YamlMFI) {
  AMXProgModel = YamlMFI.AMXProgModel;
  ACEProgModel = YamlMFI.ACEProgModel;
  HasVAStartSaveXMMRegs = YamlMFI.HasVAStartSaveXMMRegs;
}

void X86MachineFunctionInfo::anchor() { }

void X86MachineFunctionInfo::setACEProgModel(const MachineFunction *MF,
                                             ACEProgModelEnum Model) {
  // The two models configure the same tiles differently, so reject a mix once.
  if (ACEProgModel != ACEProgModelEnum::ACE_None && ACEProgModel != Model) {
    if (!ReportedACEProgModelMix) {
      ReportedACEProgModelMix = true;
      const Function &F = MF->getFunction();
      F.getContext().diagnose(DiagnosticInfoUnsupported(
          F, "ACE tile operations mix the macro and the managed programming "
             "model; a function can use only one of them"));
    }
    return;
  }
  ACEProgModel = Model;
}

static bool isTileConfig(const MachineInstr &MI) {
  return MI.getOpcode() == X86::PLDTILECFGV;
}

// Walk forward from MBB and collect every block it can branch to.
static void addReachable(MachineBasicBlock &MBB,
                         SmallPtrSetImpl<MachineBasicBlock *> &Reached) {
  SmallVector<MachineBasicBlock *, 8> WorkList(MBB.successors());
  while (!WorkList.empty()) {
    MachineBasicBlock *BB = WorkList.pop_back_val();
    if (Reached.insert(BB).second)
      WorkList.append(BB->succ_begin(), BB->succ_end());
  }
}

// A config only does damage if the value it reset is read back, so look for a
// read that Cfg reaches with no further write to the register in between.
static bool resetValueIsRead(MachineInstr &Cfg, const TargetRegisterInfo *TRI) {
  using BBIter = std::pair<MachineBasicBlock *, MachineBasicBlock::iterator>;
  SmallVector<BBIter, 8> WorkList(
      {{Cfg.getParent(), std::next(Cfg.getIterator())}});
  SmallPtrSet<MachineBasicBlock *, 8> Visited;

  while (!WorkList.empty()) {
    auto [BB, I] = WorkList.pop_back_val();
    bool Overwritten = false;
    for (; I != BB->end() && !Overwritten; ++I) {
      // A half write reads the other half, so check the read side first.
      if (I->readsRegister(X86::BSR0, TRI))
        return true;
      Overwritten = I->definesRegister(X86::BSR0, TRI);
    }
    if (Overwritten)
      continue;
    for (MachineBasicBlock *Succ : BB->successors())
      if (Visited.insert(Succ).second)
        WorkList.push_back({Succ, Succ->begin()});
  }
  return false;
}

bool X86MachineFunctionInfo::preserveBSRAcrossTileConfig(
    MachineFunction &MF, const TargetRegisterInfo *TRI) {
  // Only ACE has a block scale register for a config to reset.
  if (ACEProgModel != ACEProgModelEnum::ACE_ManagedRA)
    return false;

  // A write only reaches what follows it: the rest of its own block, and
  // everything that block branches to.
  SmallPtrSet<MachineBasicBlock *, 8> AfterWrite;
  SmallSetVector<MachineInstr *, 4> Configs;
  for (MachineBasicBlock &MBB : MF) {
    bool SeenWrite = false;
    for (MachineInstr &MI : MBB) {
      if (isTileConfig(MI)) {
        if (SeenWrite)
          Configs.insert(&MI);
      } else if (MI.definesRegister(X86::BSR0, TRI)) {
        SeenWrite = true;
        addReachable(MBB, AfterWrite);
      }
    }
  }
  for (MachineBasicBlock *MBB : AfterWrite)
    for (MachineInstr &MI : *MBB)
      if (isTileConfig(MI))
        Configs.insert(&MI);

  // Decide everything before touching the function, so the spills this inserts
  // do not feed back into the walk.
  SmallVector<MachineInstr *, 4> NeedSpill;
  for (MachineInstr *Cfg : Configs)
    if (resetValueIsRead(*Cfg, TRI))
      NeedSpill.push_back(Cfg);
  if (NeedSpill.empty())
    return false;

  const X86InstrInfo *TII =
      static_cast<const X86InstrInfo *>(MF.getSubtarget().getInstrInfo());
  int FrameIdx = MF.getFrameInfo().CreateSpillStackObject(
      TRI->getSpillSize(X86::BSRRegClass),
      TRI->getSpillAlign(X86::BSRRegClass));

  for (MachineInstr *Cfg : NeedSpill) {
    MachineBasicBlock &MBB = *Cfg->getParent();
    TII->loadStoreBSRReg(MBB, Cfg->getIterator(), FrameIdx, /*IsLoad=*/false);
    TII->loadStoreBSRReg(MBB, std::next(Cfg->getIterator()), FrameIdx,
                         /*IsLoad=*/true);
    // The reload reads the half the config reset, so the def is no longer dead.
    if (MachineOperand *MO =
            Cfg->findRegisterDefOperand(X86::BSR0, TRI, /*isDead=*/true))
      MO->setIsDead(false);
  }
  return true;
}

void X86MachineFunctionInfo::setRestoreBasePointer(const MachineFunction *MF) {
  if (!RestoreBasePointerOffset) {
    const X86RegisterInfo *RegInfo = static_cast<const X86RegisterInfo *>(
      MF->getSubtarget().getRegisterInfo());
    unsigned SlotSize = RegInfo->getSlotSize();
    for (const MCPhysReg *CSR = MF->getRegInfo().getCalleeSavedRegs();
         unsigned Reg = *CSR; ++CSR) {
      if (X86::GR64RegClass.contains(Reg) || X86::GR32RegClass.contains(Reg))
        RestoreBasePointerOffset -= SlotSize;
    }
  }
}

