//===-- GCNPreRAOptimizations.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This pass combines split register tuple initialization into a single pseudo:
///
///   undef %0.sub1:sreg_64 = S_MOV_B32 1
///   %0.sub0:sreg_64 = S_MOV_B32 2
/// =>
///   %0:sreg_64 = S_MOV_B64_IMM_PSEUDO 0x200000001
///
/// This is to allow rematerialization of a value instead of spilling. It is
/// supposed to be done after register coalescer to allow it to do its job and
/// before actual register allocation to allow rematerialization.
///
/// Right now the pass only handles 64 bit SGPRs with immediate initializers,
/// although the same shall be possible with other register classes and
/// instructions if necessary.
///
/// For the same reason, under SGPR pressure the pass reserves the kernarg
/// segment pointer's input SGPRs and makes kernarg loads read them directly.
///
/// This pass also adds register allocation hints to COPY.
/// The hints will be post-processed by SIRegisterInfo::getRegAllocationHints.
/// When using True16, we often see COPY moving a 16-bit value between a VGPR_32
/// and a VGPR_16. If we use the VGPR_16 that corresponds to the lo16 bits of
/// the VGPR_32, the COPY can be completely eliminated.
///
//===----------------------------------------------------------------------===//

#include "GCNPreRAOptimizations.h"
#include "AMDGPU.h"
#include "GCNPreRAAntiHints.h"
#include "GCNSubtarget.h"
#include "MCTargetDesc/AMDGPUMCTargetDesc.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "SIRegisterInfo.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/CodeGen/TargetSchedule.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-pre-ra-optimizations"

namespace {

class GCNPreRAOptimizationsImpl {
private:
  const SIInstrInfo *TII;
  const SIRegisterInfo *TRI;
  MachineRegisterInfo *MRI;
  LiveIntervals *LIS;
  TargetSchedModel SchedModel;

  bool processReg(Register Reg);
  bool reserveKernargSegmentPtr(MachineFunction &MF);
  void hintTrue16Copy(const MachineInstr &MI);
  bool optimizeBVHStack(MachineInstr &MI);

public:
  GCNPreRAOptimizationsImpl(LiveIntervals *LS) : LIS(LS) {}
  bool run(MachineFunction &MF);
};

class GCNPreRAOptimizationsLegacy : public MachineFunctionPass {
public:
  static char ID;

  GCNPreRAOptimizationsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "AMDGPU Pre-RA optimizations";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};
} // End anonymous namespace.

INITIALIZE_PASS_BEGIN(GCNPreRAOptimizationsLegacy, DEBUG_TYPE,
                      "AMDGPU Pre-RA optimizations", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_END(GCNPreRAOptimizationsLegacy, DEBUG_TYPE,
                    "Pre-RA optimizations", false, false)

char GCNPreRAOptimizationsLegacy::ID = 0;

char &llvm::GCNPreRAOptimizationsID = GCNPreRAOptimizationsLegacy::ID;

bool GCNPreRAOptimizationsImpl::processReg(Register Reg) {
  MachineInstr *Def0 = nullptr;
  MachineInstr *Def1 = nullptr;
  uint64_t Init = 0;
  bool Changed = false;
  SmallSet<Register, 32> ModifiedRegs;
  bool IsAGPRDst = TRI->isAGPRClass(MRI->getRegClass(Reg));

  for (MachineInstr &I : MRI->def_instructions(Reg)) {
    switch (I.getOpcode()) {
    default:
      return false;
    case AMDGPU::V_ACCVGPR_WRITE_B32_e64:
      break;
    case AMDGPU::COPY: {
      // Some subtargets cannot do an AGPR to AGPR copy directly, and need an
      // intermdiate temporary VGPR register. Try to find the defining
      // accvgpr_write to avoid temporary registers.

      if (!IsAGPRDst)
        return false;

      Register SrcReg = I.getOperand(1).getReg();

      if (!SrcReg.isVirtual())
        break;

      // Check if source of copy is from another AGPR.
      bool IsAGPRSrc = TRI->isAGPRClass(MRI->getRegClass(SrcReg));
      if (!IsAGPRSrc)
        break;

      // def_instructions() does not look at subregs so it may give us a
      // different instruction that defines the same vreg but different subreg
      // so we have to manually check subreg.
      Register SrcSubReg = I.getOperand(1).getSubReg();
      for (auto &Def : MRI->def_instructions(SrcReg)) {
        if (SrcSubReg != Def.getOperand(0).getSubReg())
          continue;

        if (Def.getOpcode() == AMDGPU::V_ACCVGPR_WRITE_B32_e64) {
          const MachineOperand &DefSrcMO = Def.getOperand(1);

          // Immediates are not an issue and can be propagated in
          // postrapseudos pass. Only handle cases where defining
          // accvgpr_write source is a vreg.
          if (DefSrcMO.isReg() && DefSrcMO.getReg().isVirtual()) {
            // Propagate source reg of accvgpr write to this copy instruction
            I.getOperand(1).setReg(DefSrcMO.getReg());
            I.getOperand(1).setSubReg(DefSrcMO.getSubReg());

            // Reg uses were changed, collect unique set of registers to update
            // live intervals at the end.
            ModifiedRegs.insert(DefSrcMO.getReg());
            ModifiedRegs.insert(SrcReg);

            Changed = true;
          }

          // Found the defining accvgpr_write, stop looking any further.
          break;
        }
      }
      break;
    }
    case AMDGPU::S_MOV_B32:
      if (I.getOperand(0).getReg() != Reg || !I.getOperand(1).isImm() ||
          I.getNumOperands() != 2)
        return false;

      switch (I.getOperand(0).getSubReg()) {
      default:
        return false;
      case AMDGPU::sub0:
        if (Def0)
          return false;
        Def0 = &I;
        Init |= Lo_32(I.getOperand(1).getImm());
        break;
      case AMDGPU::sub1:
        if (Def1)
          return false;
        Def1 = &I;
        Init |= static_cast<uint64_t>(I.getOperand(1).getImm()) << 32;
        break;
      }
      break;
    }
  }

  // For AGPR reg, check if live intervals need to be updated.
  if (IsAGPRDst) {
    if (Changed) {
      for (Register RegToUpdate : ModifiedRegs) {
        LIS->removeInterval(RegToUpdate);
        LIS->createAndComputeVirtRegInterval(RegToUpdate);
      }
    }

    return Changed;
  }

  // For SGPR reg, check if we can combine instructions.
  if (!Def0 || !Def1 || Def0->getParent() != Def1->getParent())
    return Changed;

  LLVM_DEBUG(dbgs() << "Combining:\n  " << *Def0 << "  " << *Def1
                    << "    =>\n");

  if (SlotIndex::isEarlierInstr(LIS->getInstructionIndex(*Def1),
                                LIS->getInstructionIndex(*Def0)))
    std::swap(Def0, Def1);

  LIS->RemoveMachineInstrFromMaps(*Def0);
  LIS->RemoveMachineInstrFromMaps(*Def1);
  auto NewI = BuildMI(*Def0->getParent(), *Def0, Def0->getDebugLoc(),
                      TII->get(AMDGPU::S_MOV_B64_IMM_PSEUDO), Reg)
                  .addImm(Init);

  Def0->eraseFromParent();
  Def1->eraseFromParent();
  LIS->InsertMachineInstrInMaps(*NewI);
  LIS->removeInterval(Reg);
  LIS->createAndComputeVirtRegInterval(Reg);

  LLVM_DEBUG(dbgs() << "  " << *NewI);

  return true;
}

bool GCNPreRAOptimizationsLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;
  LiveIntervals *LIS = &getAnalysis<LiveIntervalsWrapperPass>().getLIS();
  return GCNPreRAOptimizationsImpl(LIS).run(MF);
}

PreservedAnalyses
GCNPreRAOptimizationsPass::run(MachineFunction &MF,
                               MachineFunctionAnalysisManager &MFAM) {
  LiveIntervals *LIS = &MFAM.getResult<LiveIntervalsAnalysis>(MF);
  GCNPreRAOptimizationsImpl(LIS).run(MF);
  return PreservedAnalyses::all();
}

void GCNPreRAOptimizationsImpl::hintTrue16Copy(const MachineInstr &MI) {
  Register Dst = MI.getOperand(0).getReg();
  Register Src = MI.getOperand(1).getReg();
  const TargetRegisterClass *DstRC = TRI->getRegClassForReg(*MRI, Dst);
  bool IsDst16Bit = AMDGPU::VGPR_16RegClass.hasSubClassEq(DstRC);
  if (Dst.isVirtual() && IsDst16Bit && Src.isPhysical() &&
      TRI->getRegClassForReg(*MRI, Src) == &AMDGPU::VGPR_32RegClass)
    MRI->setRegAllocationHint(Dst, 0, TRI->getSubReg(Src, AMDGPU::lo16));
  if (Src.isVirtual() && MRI->getRegClass(Src) == &AMDGPU::VGPR_16RegClass &&
      Dst.isPhysical() && DstRC == &AMDGPU::VGPR_32RegClass)
    MRI->setRegAllocationHint(Src, 0, TRI->getSubReg(Dst, AMDGPU::lo16));
  if (!Dst.isVirtual() || !Src.isVirtual())
    return;
  if (MRI->getRegClass(Dst) == &AMDGPU::VGPR_32RegClass &&
      MRI->getRegClass(Src) == &AMDGPU::VGPR_16RegClass) {
    MRI->setRegAllocationHint(Dst, AMDGPURI::Size32, Src);
    MRI->setRegAllocationHint(Src, AMDGPURI::Size16, Dst);
  }
  if (IsDst16Bit && MRI->getRegClass(Src) == &AMDGPU::VGPR_32RegClass)
    MRI->setRegAllocationHint(Dst, AMDGPURI::Size16, Src);
}

bool GCNPreRAOptimizationsImpl::optimizeBVHStack(MachineInstr &MI) {
  SmallVector<Register, 2> UseRegs;

  // Find BVH sources for this DS_BVH_STACK instruction.
  auto CheckUse = [&](MachineOperand &Use) {
    Register Reg = Use.getReg();
    for (const MachineInstr &Src : MRI->def_instructions(Reg)) {
      if (!SIInstrInfo::isImage(Src))
        continue;
      const AMDGPU::MIMGInfo *Info = AMDGPU::getMIMGInfo(Src.getOpcode());
      const AMDGPU::MIMGBaseOpcodeInfo *BaseInfo =
          AMDGPU::getMIMGBaseOpcodeInfo(Info->BaseOpcode);
      if (!BaseInfo->BVH)
        continue;
      UseRegs.push_back(Reg);
      break;
    }
  };
  CheckUse(*TII->getNamedOperand(MI, AMDGPU::OpName::data0));
  CheckUse(*TII->getNamedOperand(MI, AMDGPU::OpName::data1));

  if (UseRegs.empty())
    return false;

  // Add implicit uses for entire BVH source registers.
  // This avoids partial reallocation of register which could
  // introduce a premature s_wait_bvhcnt.
  for (Register Reg : UseRegs) {
    MI.addOperand(MachineOperand::CreateReg(Reg, false, true));
    LIS->removeInterval(Reg);
    LIS->createAndComputeVirtRegInterval(Reg);
  }
  LLVM_DEBUG(dbgs() << "Added implicit uses to: " << MI);

  return true;
}

/// Returns true if reserving the pointer lowers excess SGPR pressure: live
/// SGPRs above \p NumAllocatable, weighted by slot distance. Before
/// \p CopiesEnd the pair replaces the copies but can't be spilled. After it,
/// the pair costs 2 * \p PtrSize and the \p IsLoaded values stop counting; the
/// factor of two covers values the allocator keeps anyway, e.g. across a loop
/// that uses them.
static bool reservingReducesExcessPressure(const LiveIntervals &LIS,
                                           const MachineRegisterInfo &MRI,
                                           const SIRegisterInfo &TRI,
                                           int NumAllocatable,
                                           const BitVector &IsLoaded,
                                           int PtrSize, SlotIndex CopiesEnd) {
  struct PressureChange {
    SlotIndex Slot;
    int Delta;
    bool IsLoaded;
  };
  SmallVector<PressureChange, 0> Changes;
  auto AddSegments = [&](const LiveRange &LR, int NumRegs, bool IsLoaded) {
    for (const LiveRange::Segment &S : LR) {
      Changes.push_back({S.start, NumRegs, IsLoaded});
      Changes.push_back({S.end, -NumRegs, IsLoaded});
    }
  };
  for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (!LIS.hasInterval(Reg) || !TRI.isSGPRReg(MRI, Reg))
      continue;
    const LiveInterval &LI = LIS.getInterval(Reg);
    if (!LI.hasSubRanges()) {
      AddSegments(
          LI, SIRegisterInfo::getNumCoveredRegs(MRI.getMaxLaneMaskForVReg(Reg)),
          IsLoaded.test(I));
      continue;
    }
    for (const LiveInterval::SubRange &SR : LI.subranges())
      AddSegments(SR, SIRegisterInfo::getNumCoveredRegs(SR.LaneMask),
                  IsLoaded.test(I));
  }

  sort(Changes, [](const PressureChange &A, const PressureChange &B) {
    return A.Slot < B.Slot;
  });
  int NumLive = 0, NumLoaded = 0;
  int64_t Gain = 0;
  for (unsigned I = 0, E = Changes.size(); I + 1 < E; ++I) {
    NumLive += Changes[I].Delta;
    if (Changes[I].IsLoaded)
      NumLoaded += Changes[I].Delta;
    int64_t Dist = Changes[I].Slot.distance(Changes[I + 1].Slot);
    int Excess = std::max(NumLive - NumAllocatable, 0);
    if (Changes[I].Slot < CopiesEnd) {
      Gain -= Dist * std::min(Excess, PtrSize);
      continue;
    }
    int ExcessIfReserved =
        std::max(NumLive + 2 * PtrSize - NumLoaded - NumAllocatable, 0);
    Gain += Dist * (Excess - ExcessIfReserved);
  }
  return Gain > 0;
}

/// Returns the lengths of the runs of consecutive \p SGPRs outside \p Pinned.
static SmallVector<unsigned, 8>
getFreeSGPRRunLengths(ArrayRef<MCPhysReg> SGPRs, ArrayRef<MCRegister> Pinned,
                      const SIRegisterInfo &TRI) {
  SmallVector<unsigned, 8> Runs;
  bool InRun = false;
  for (auto [I, Reg] : enumerate(SGPRs)) {
    bool Free =
        none_of(Pinned, [&](MCRegister P) { return TRI.regsOverlap(P, Reg); });
    if (Free && InRun &&
        TRI.getHWRegIndex(Reg) == TRI.getHWRegIndex(SGPRs[I - 1]) + 1)
      ++Runs.back();
    else if (Free)
      Runs.push_back(1);
    InRun = Free;
  }
  return Runs;
}

/// Returns true if the virtual SGPR operands of \p MI (except \p Ignored) and
/// a long-branch pair fit, largest first, in the runs of \p SGPRs left free by
/// \p Reserved, \p MI's physical operands and the \p LiveIns live at \p MI.
/// \p RunsBesidePair are the runs beside \p Reserved alone. Alignment adds at
/// most 1 register to a pair and 3 to a larger tuple.
static bool canAssignSGPROperands(
    const MachineInstr &MI, LiveIntervals &LIS, const MachineRegisterInfo &MRI,
    const SIRegisterInfo &TRI, ArrayRef<MCPhysReg> SGPRs,
    ArrayRef<unsigned> RunsBesidePair, MCRegister Reserved,
    ArrayRef<MCRegister> LiveIns, ArrayRef<Register> Ignored) {
  auto NumNeeded = [](unsigned N) { return N < 3 ? 2 * N - 1 : N + 3; };
  SmallVector<unsigned, 8> Needed = {NumNeeded(2)};
  SmallVector<MCRegister, 8> Pinned = {Reserved};
  SlotIndex Idx = LIS.getInstructionIndex(MI);
  for (MCRegister Reg : LiveIns)
    if (any_of(TRI.regunits(Reg), [&](MCRegUnit Unit) {
          return LIS.getRegUnit(Unit).liveAt(Idx);
        }))
      Pinned.push_back(Reg);
  SmallSet<Register, 8> Seen;
  for (const MachineOperand &MO : MI.operands()) {
    if (!MO.isReg() || !MO.getReg() || is_contained(Ignored, MO.getReg()) ||
        !Seen.insert(MO.getReg()).second)
      continue;
    Register Reg = MO.getReg();
    if (Reg.isPhysical()) {
      if (MRI.isAllocatable(Reg) && TRI.isSGPRPhysReg(Reg))
        Pinned.push_back(Reg);
      continue;
    }
    const TargetRegisterClass *RC = MRI.getRegClass(Reg);
    if (TRI.isSGPRClass(RC))
      Needed.push_back(NumNeeded(divideCeil(TRI.getRegSizeInBits(*RC), 32)));
  }
  SmallVector<unsigned, 8> Runs(RunsBesidePair);
  if (Pinned.size() > 1)
    Runs = getFreeSGPRRunLengths(SGPRs, Pinned, TRI);
  sort(Needed, std::greater<unsigned>());
  for (unsigned N : Needed) {
    auto *Run = find_if(Runs, [&](unsigned Len) { return Len >= N; });
    if (Run == Runs.end())
      return false;
    *Run -= N;
  }
  return true;
}

bool GCNPreRAOptimizationsImpl::reserveKernargSegmentPtr(MachineFunction &MF) {
  SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  if (!MFI->isEntryFunction() || MFI->isKernargSegmentPtrReserved())
    return false;
  MCRegister KernargPtr =
      MFI->getPreloadedReg(AMDGPUFunctionArgInfo::KERNARG_SEGMENT_PTR);
  if (!KernargPtr)
    return false;

  // Under a reduced SGPR budget the pair is a larger share and leaves wide
  // tuples few aligned slots.
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  unsigned FullBudget =
      std::min(ST.getMaxNumSGPRs(/*WavesPerEU=*/1, /*Addressable=*/false) -
                   ST.getReservedNumSGPRs(MF),
               ST.getMaxNumSGPRs(/*WavesPerEU=*/1, /*Addressable=*/true));
  if (ST.getMaxNumSGPRs(MF) < FullBudget)
    return false;

  // Without SVS, frame index elimination may need a free SGPR for an offset.
  if (MF.getFrameInfo().hasStackObjects() && ST.hasFlatScratchEnabled() &&
      !ST.hasFlatScratchSVSMode())
    return false;

  // SGPR spills must go to VGPR lanes: spilling to memory needs free SGPRs to
  // save EXEC, which the pair can take away.
  unsigned PoolSize = ST.getCLOpts().num_vgprs_for_wwm_alloc;
  if (!TRI->spillSGPRToVGPR() || !PoolSize)
    return false;

  // Every use of a pointer copy must be the base of a rematerializable SMEM
  // load; any other use would keep the copy live beside the pair.
  unsigned PtrSize = TRI->getRegSizeInBits(KernargPtr, *MRI) / 32;
  SmallVector<Register, 1> Copies;
  SmallVector<MachineInstr *, 1> CopyMIs;
  SmallVector<MachineOperand *, 16> Bases;
  BitVector OutlivesCopy(MRI->getNumVirtRegs());
  SlotIndex CopiesEnd;
  for (MachineInstr &MI : MF.front()) {
    if (!MI.isCopy() || MI.getOperand(1).getReg() != KernargPtr ||
        MI.getOperand(1).getSubReg() || MI.getOperand(0).getSubReg())
      continue;
    Register Base = MI.getOperand(0).getReg();
    if (!Base.isVirtual() || !MRI->hasOneDef(Base) ||
        TRI->getRegSizeInBits(Base, *MRI) / 32 != PtrSize)
      continue;
    Copies.push_back(Base);
    CopyMIs.push_back(&MI);
    SlotIndex BaseEnd = LIS->getInterval(Base).endIndex();
    if (!CopiesEnd.isValid() || CopiesEnd < BaseEnd)
      CopiesEnd = BaseEnd;
    for (MachineOperand &MO : MRI->use_nodbg_operands(Base)) {
      MachineInstr &Load = *MO.getParent();
      if (MO.getSubReg() || !SIInstrInfo::isSMRD(Load) ||
          &MO != TII->getNamedOperand(Load, AMDGPU::OpName::sbase) ||
          Load.getNumExplicitDefs() != 1 ||
          !Load.getOperand(0).getReg().isVirtual() ||
          Load.getOperand(0).getSubReg() || Load.hasOrderedMemoryRef() ||
          !TII->isReMaterializable(Load)) {
        LLVM_DEBUG(dbgs() << "Not reserving the kernarg segment pointer: "
                             "its copy is used by "
                          << Load);
        return false;
      }
      Bases.push_back(&MO);
      Register Loaded = Load.getOperand(0).getReg();
      if (LIS->getInterval(Loaded).endIndex() > BaseEnd)
        OutlivesCopy.set(Loaded.virtRegIndex());
    }
  }
  if (OutlivesCopy.none())
    return false;

  // VCC is never part of an SGPR tuple. GCNPreRALongBranchReg may reserve a
  // pair later.
  SmallVector<MCPhysReg, 128> SGPRs;
  for (MCPhysReg Reg : AMDGPU::SGPR_32RegClass)
    if (MRI->isAllocatable(Reg) && Reg != AMDGPU::VCC_LO &&
        Reg != AMDGPU::VCC_HI)
      SGPRs.push_back(Reg);
  unsigned NumLongBranchSGPRs =
      TRI->getRegSizeInBits(AMDGPU::SGPR_64RegClass) / 32;
  if (SGPRs.size() <= NumLongBranchSGPRs)
    return false;
  unsigned NumAllocatable = SGPRs.size() - NumLongBranchSGPRs;

  // Nothing may write the pointer's SGPRs, including a call, or any other
  // allocatable SGPR: the operand check below only tracks live-in ones.
  for (MCPhysReg Reg : SGPRs) {
    for (MCRegAliasIterator AI(Reg, TRI, true); AI.isValid(); ++AI) {
      if (!MRI->def_empty(*AI)) {
        LLVM_DEBUG(dbgs() << "Not reserving the kernarg segment pointer: "
                          << printReg(*AI, TRI) << " is written\n");
        return false;
      }
    }
  }

  // This rejects most kernels, so it runs before the VGPR and per-instruction
  // checks.
  if (!reservingReducesExcessPressure(*LIS, *MRI, *TRI, NumAllocatable,
                                      OutlivesCopy, PtrSize, CopiesEnd)) {
    LLVM_DEBUG(dbgs() << "Not reserving the kernarg segment pointer: it does "
                         "not reduce excess SGPR pressure\n");
    return false;
  }

  // Check that SILowerSGPRSpills can build the whole VGPR pool.
  unsigned MaxNumVGPRs = ST.getMaxNumVectorRegs(MF.getFunction()).first;
  if (count_if(seq(0u, MaxNumVGPRs), [&](unsigned I) {
        MCRegister Reg = AMDGPU::VGPR0 + I;
        return !MRI->isReserved(Reg) &&
               !MRI->isPhysRegUsed(Reg, /*SkipRegMaskTest=*/true);
      }) < PoolSize)
    return false;

  SmallVector<MCRegister, 8> LiveIns;
  SlotIndex LiveInsEnd;
  for (const MachineBasicBlock::RegisterMaskPair &LiveIn :
       MF.front().liveins()) {
    MCRegister Reg = LiveIn.PhysReg;
    if (!TRI->isSGPRPhysReg(Reg) || TRI->regsOverlap(Reg, KernargPtr))
      continue;
    LiveIns.push_back(Reg);
    for (MCRegUnit Unit : TRI->regunits(Reg)) {
      const LiveRange &LR = LIS->getRegUnit(Unit);
      if (!LR.empty() && (!LiveInsEnd.isValid() || LiveInsEnd < LR.endIndex()))
        LiveInsEnd = LR.endIndex();
    }
  }

  // The allocator fails if an instruction's own SGPR operands, e.g. a wide
  // inline asm's, don't fit beside the pair. The copies become the pair.
  SmallVector<unsigned, 8> RunsBesidePair =
      getFreeSGPRRunLengths(SGPRs, KernargPtr, *TRI);
  for (const MachineBasicBlock &MBB : MF) {
    for (const MachineInstr &MI : MBB) {
      if (MI.isDebugInstr())
        continue;
      if (any_of(MI.operands(), [&](const MachineOperand &MO) {
            return MO.isRegMask() && MO.clobbersPhysReg(KernargPtr);
          }))
        return false;
      ArrayRef<MCRegister> LiveInsAtMI;
      if (LiveInsEnd.isValid() && LIS->getInstructionIndex(MI) < LiveInsEnd)
        LiveInsAtMI = LiveIns;
      if (!canAssignSGPROperands(MI, *LIS, *MRI, *TRI, SGPRs, RunsBesidePair,
                                 KernargPtr, LiveInsAtMI, Copies)) {
        LLVM_DEBUG(dbgs() << "Not reserving the kernarg segment pointer: no "
                             "SGPRs left for the operands of "
                          << MI);
        return false;
      }
    }
  }

  for (MachineOperand *MO : Bases) {
    MO->setReg(KernargPtr);
    MO->setIsKill(false);
  }
  for (MachineInstr *Copy : CopyMIs) {
    Register Base = Copy->getOperand(0).getReg();
    for (MachineOperand &MO : make_early_inc_range(MRI->use_operands(Base)))
      MO.substPhysReg(KernargPtr, *TRI);
    LIS->RemoveMachineInstrFromMaps(*Copy);
    Copy->eraseFromParent();
    LIS->removeInterval(Base);
  }
  LIS->removeAllRegUnitsForPhysReg(KernargPtr);
  MRI->reserveReg(KernargPtr, TRI);
  MFI->setKernargSegmentPtrReserved();
  return true;
}

bool GCNPreRAOptimizationsImpl::run(MachineFunction &MF) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  TII = ST.getInstrInfo();
  MRI = &MF.getRegInfo();
  TRI = ST.getRegisterInfo();

  // Anti-hints only steer register allocation, so they do not count as a
  // modification of the function.
  if (ST.getCLOpts().anti_hints) {
    SchedModel.init(&ST);
    AMDGPU::HazardContext HCtx{TII, TRI, MRI, LIS, &ST, &SchedModel};
    AMDGPU::applyAntiHintRules(MF, HCtx);
  }

  bool Changed = false;

  for (unsigned I = 0, E = MRI->getNumVirtRegs(); I != E; ++I) {
    Register Reg = Register::index2VirtReg(I);
    if (!LIS->hasInterval(Reg))
      continue;
    const TargetRegisterClass *RC = MRI->getRegClass(Reg);
    if ((RC->getSizeInBits() != 64 || !TRI->isSGPRClass(RC)) &&
        (ST.hasGFX90AInsts() || !TRI->isAGPRClass(RC)))
      continue;

    Changed |= processReg(Reg);
  }

  Changed |= reserveKernargSegmentPtr(MF);

  const bool HasBVHStack = ST.hasBVHDualAndBVH8Insts();
  const bool HasRealTrue16 = ST.useRealTrue16Insts();

  if (!HasRealTrue16 && !HasBVHStack)
    return Changed;

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      // Add RA hints to improve True16 COPY elimination.
      if (HasRealTrue16 && MI.getOpcode() == AMDGPU::COPY) {
        hintTrue16Copy(MI);
        continue;
      }
      // Add implicit uses to avoid early wait on intersect ray instructions.
      if (HasBVHStack &&
          (MI.getOpcode() == AMDGPU::DS_BVH_STACK_RTN_B32 ||
           MI.getOpcode() == AMDGPU::DS_BVH_STACK_PUSH8_POP1_RTN_B32 ||
           MI.getOpcode() == AMDGPU::DS_BVH_STACK_PUSH8_POP2_RTN_B64)) {
        Changed |= optimizeBVHStack(MI);
        continue;
      }
    }
  }

  return Changed;
}
