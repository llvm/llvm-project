//===-- SIPreEmitPeephole.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This pass performs the peephole optimizations before code emission.
///
/// Additionally, this pass also unpacks packed instructions (V_PK_MUL_F32/F16,
/// V_PK_ADD_F32/F16, V_PK_FMA_F32) adjacent to MFMAs such that they can be
/// co-issued. This helps with overlapping MFMA and certain vector instructions
/// in machine schedules and is expected to improve performance. Only those
/// packed instructions are unpacked that are overlapped by the MFMA latency.
/// Rest should remain untouched.
/// TODO: Add support for F16 packed instructions
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "GCNHazardRecognizer.h"
#include "GCNSubtarget.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/TargetSchedule.h"
#include "llvm/Support/BranchProbability.h"
using namespace llvm;

#define DEBUG_TYPE "si-pre-emit-peephole"

STATISTIC(NumModeWritesRemoved,
          "Number of redundant mode register writes removed");

namespace {

/// The state of one independent field of the MODE register, as tracked by
/// removeRedundantModeWrites.
struct ModeFieldState {
  std::optional<int64_t> Value;
  std::optional<int64_t> ValueBeforePendingWrite;
  MachineInstr *PendingWrite = nullptr;

  bool isTracked() const { return PendingWrite || Value; }
};

class SIPreEmitPeephole {
private:
  const SIInstrInfo *TII = nullptr;
  mutable std::optional<SmallPtrSet<const MachineBasicBlock *, 8>>
      CanReachPermlane, CanReachWMMA;
  mutable std::optional<SmallPtrSet<const MachineInstr *, 8>> PossiblySkipped;
  const SIRegisterInfo *TRI = nullptr;
  MachineLoopInfo *MLI = nullptr;

  std::optional<int64_t> matchVccMask(MachineInstr &A, Register &SReg,
                                      bool &Changed) const;
  bool optimizeVccBranch(MachineInstr &MI) const;
  bool optimizeSetGPR(MachineInstr &First, MachineInstr &MI) const;
  bool getBlockDestinations(MachineBasicBlock &SrcMBB,
                            MachineBasicBlock *&TrueMBB,
                            MachineBasicBlock *&FalseMBB,
                            SmallVectorImpl<MachineOperand> &Cond);
  bool hasPendingVALUHazard(const MachineInstr &Branch) const;
  bool mustRetainExeczBranch(const MachineInstr &Branch,
                             const MachineBasicBlock &From,
                             const MachineBasicBlock &To) const;
  bool removeExeczBranch(MachineInstr &MI, MachineBasicBlock &SrcMBB);
  bool removeRedundantModeWrites(MachineBasicBlock &SrcMBB) const;
  bool optimizeCrossWaveVALUCoexec(MachineFunction &MF) const;
  // Creates a list of packed instructions following an MFMA that are suitable
  // for unpacking.
  void collectUnpackingCandidates(MachineInstr &BeginMI,
                                  SetVector<MachineInstr *> &InstrsToUnpack,
                                  uint16_t NumMFMACycles);
  // v_pk_fma_f32 v[0:1], v[0:1], v[2:3], v[2:3] op_sel:[1,1,1]
  // op_sel_hi:[0,0,0]
  // ==>
  // v_fma_f32 v0, v1, v3, v3
  // v_fma_f32 v1, v0, v2, v2
  // Here, we have overwritten v0 before we use it. This function checks if
  // unpacking can lead to such a situation.
  bool canUnpackingClobberRegister(const MachineInstr &MI);
  // Unpack and insert F32 packed instructions, such as V_PK_MUL, V_PK_ADD, and
  // V_PK_FMA. Currently, only V_PK_MUL, V_PK_ADD, V_PK_FMA are supported for
  // this transformation.
  void performF32Unpacking(MachineInstr &I);
  // Select corresponding unpacked instruction
  uint32_t mapToUnpackedOpcode(MachineInstr &I);
  // Creates the unpacked instruction to be inserted. Adds source modifiers to
  // the unpacked instructions based on the source modifiers in the packed
  // instruction.
  MachineInstrBuilder createUnpackedMI(MachineInstr &I, uint32_t UnpackedOpcode,
                                       bool IsHiBits);
  // Process operands/source modifiers from packed instructions and insert the
  // appropriate source modifers and operands into the unpacked instructions.
  void addOperandAndMods(MachineInstrBuilder &NewMI, unsigned SrcMods,
                         bool IsHiBits, const MachineOperand &SrcMO);

public:
  bool run(MachineFunction &MF, MachineLoopInfo *MLI);
};

class SIPreEmitPeepholeLegacy : public MachineFunctionPass {
public:
  static char ID;

  SIPreEmitPeepholeLegacy() : MachineFunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addUsedIfAvailable<MachineLoopInfoWrapperPass>();
    AU.addPreserved<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    auto *MLIWrapper = getAnalysisIfAvailable<MachineLoopInfoWrapperPass>();
    MachineLoopInfo *MLI = MLIWrapper ? &MLIWrapper->getLI() : nullptr;
    return SIPreEmitPeephole().run(MF, MLI);
  }
};

} // End anonymous namespace.

INITIALIZE_PASS(SIPreEmitPeepholeLegacy, DEBUG_TYPE,
                "SI peephole optimizations", false, false)

char SIPreEmitPeepholeLegacy::ID = 0;

char &llvm::SIPreEmitPeepholeID = SIPreEmitPeepholeLegacy::ID;

// Match the instruction A that defines vcc for optimizeVccBranch. Returns 0 if
// vcc == 0, -1 if vcc == exec, or std::nullopt otherwise. SReg is set to the
// mask register when A is an S_AND/S_ANDN2 of exec with a register.
std::optional<int64_t> SIPreEmitPeephole::matchVccMask(MachineInstr &A,
                                                       Register &SReg,
                                                       bool &Changed) const {
  const GCNSubtarget &ST = A.getMF()->getSubtarget<GCNSubtarget>();
  const bool IsWave32 = ST.isWave32();
  const unsigned ExecReg = IsWave32 ? AMDGPU::EXEC_LO : AMDGPU::EXEC;
  const unsigned AndN2 = IsWave32 ? AMDGPU::S_ANDN2_B32 : AMDGPU::S_ANDN2_B64;
  const unsigned Mov = IsWave32 ? AMDGPU::S_MOV_B32 : AMDGPU::S_MOV_B64;

  const unsigned Opc = A.getOpcode();
  if (Opc == Mov || Opc == AMDGPU::COPY) {
    const MachineOperand &Src = A.getOperand(1);
    if (Src.isImm() && Src.getImm() == 0)
      return 0;
    if (Src.isReg() && Src.getReg() == ExecReg)
      return -1;
    return std::nullopt;
  }

  MachineOperand &Op1 = A.getOperand(1);
  MachineOperand &Op2 = A.getOperand(2);
  if ((!Op1.isReg() || Op1.getReg() != ExecReg) && Op2.isReg() &&
      Op2.getReg() == ExecReg) {
    TII->commuteInstruction(A);
    Changed = true;
  }
  if (!Op1.isReg() || Op1.getReg() != ExecReg)
    return std::nullopt;
  if (Op2.isImm() && !(Op2.getImm() == -1 || Op2.getImm() == 0))
    return std::nullopt;

  int64_t MaskValue = 0;
  if (Op2.isReg()) {
    SReg = Op2.getReg();
    if (SReg == ExecReg && Opc == AndN2)
      return 0;
    MachineBasicBlock::reverse_iterator M =
        std::next(MachineBasicBlock::reverse_iterator(A));
    MachineBasicBlock::reverse_iterator E = A.getParent()->rend();
    bool ReadsSreg = false;
    for (; M != E; ++M) {
      if (M->definesRegister(SReg, TRI))
        break;
      if (M->modifiesRegister(SReg, TRI))
        return std::nullopt;
      ReadsSreg |= M->readsRegister(SReg, TRI);
    }
    if (M == E)
      return std::nullopt;

    if (!M->isMoveImmediate() ||
        !TII->getConstValDefinedInReg(*M, SReg, MaskValue) ||
        (MaskValue != -1 && MaskValue != 0))
      return std::nullopt;
    if (!ReadsSreg && Op2.isKill() && SReg != ExecReg) {
      A.getOperand(2).ChangeToImmediate(MaskValue);
      M->eraseFromParent();
    }
  } else if (Op2.isImm()) {
    MaskValue = Op2.getImm();
  } else {
    llvm_unreachable("Op2 must be register or immediate");
  }

  // Invert mask for s_andn2
  assert(MaskValue == 0 || MaskValue == -1);
  if (Opc == AndN2)
    MaskValue = ~MaskValue;
  return MaskValue;
}

bool SIPreEmitPeephole::optimizeVccBranch(MachineInstr &MI) const {
  // Match:
  // vcc = S_AND exec, 0/-1 (or S_ANDN2)  /  S_MOV 0  /  S_MOV|COPY exec
  // S_CBRANCH_VCC[N]Z
  // =>
  // S_CBRANCH_EXEC[N]Z

  bool Changed = false;
  MachineBasicBlock &MBB = *MI.getParent();
  const GCNSubtarget &ST = MBB.getParent()->getSubtarget<GCNSubtarget>();
  const bool IsWave32 = ST.isWave32();
  const unsigned CondReg = TRI->getVCC();
  const unsigned ExecReg = IsWave32 ? AMDGPU::EXEC_LO : AMDGPU::EXEC;
  const unsigned And = IsWave32 ? AMDGPU::S_AND_B32 : AMDGPU::S_AND_B64;
  const unsigned AndN2 = IsWave32 ? AMDGPU::S_ANDN2_B32 : AMDGPU::S_ANDN2_B64;
  const unsigned Mov = IsWave32 ? AMDGPU::S_MOV_B32 : AMDGPU::S_MOV_B64;

  MachineBasicBlock::reverse_iterator A = MI.getReverseIterator(),
                                      E = MBB.rend();
  bool ReadsCond = false;
  unsigned Threshold = 5;
  for (++A; A != E; ++A) {
    if (!--Threshold)
      return false;
    if (A->modifiesRegister(ExecReg, TRI))
      return false;
    if (A->modifiesRegister(CondReg, TRI)) {
      unsigned Opc = A->getOpcode();
      if ((Opc != And && Opc != AndN2 && Opc != Mov && Opc != AMDGPU::COPY) ||
          A->getOperand(0).getReg() != CondReg)
        return false;
      break;
    }
    ReadsCond |= A->readsRegister(CondReg, TRI);
  }
  if (A == E)
    return false;

  Register SReg;
  std::optional<int64_t> Match = matchVccMask(*A, SReg, Changed);
  if (!Match)
    return Changed;
  int64_t MaskValue = *Match;

  const bool IsAnd = A->getOpcode() == And || A->getOpcode() == AndN2;
  if (!ReadsCond &&
      (!IsAnd || A->registerDefIsDead(AMDGPU::SCC, /*TRI=*/nullptr))) {
    const bool KillsCond = MI.killsRegister(CondReg, TRI);
    if (IsAnd && !KillsCond) {
      // Replace AND with MOV
      if (MaskValue == 0) {
        BuildMI(*A->getParent(), *A, A->getDebugLoc(), TII->get(Mov), CondReg)
            .addImm(0);
      } else {
        BuildMI(*A->getParent(), *A, A->getDebugLoc(), TII->get(Mov), CondReg)
            .addReg(ExecReg);
      }
    }
    if (IsAnd || KillsCond)
      A->eraseFromParent();
  }

  bool IsVCCZ = MI.getOpcode() == AMDGPU::S_CBRANCH_VCCZ;
  // A constant EXEC used as both inputs to AND can be zero too.
  // Use the same CFG updates as for any other constant branch.
  const bool IsZero = MaskValue == 0;
  const bool IsConstant = IsZero || SReg == ExecReg;
  if (IsConstant && IsVCCZ == IsZero) {
    // Keep the taken edge even if the target is also the layout
    // successor or the target of a shadowed branch.
    MachineBasicBlock *Taken = MI.getOperand(0).getMBB();
    MachineBasicBlock *FallThrough = MBB.getFallThrough(false);
    SmallVector<MachineInstr *, 4> ToRemove;
    for (MachineInstr &Term : MBB.terminators())
      if (&Term != &MI && Term.isBranch())
        ToRemove.push_back(&Term);
    for (MachineInstr *Branch : ToRemove) {
      MachineBasicBlock *Dst = Branch->getOperand(0).getMBB();
      if (Dst != Taken && MBB.isSuccessor(Dst))
        MBB.removeSuccessor(Dst, /*NormalizeSuccProbs=*/true);
      Branch->eraseFromParent();
    }
    if (FallThrough && FallThrough != Taken && MBB.isSuccessor(FallThrough))
      MBB.removeSuccessor(FallThrough, /*NormalizeSuccProbs=*/true);
    MI.setDesc(TII->get(AMDGPU::S_BRANCH));
  } else if (IsConstant) {
    MachineBasicBlock *Dst = MI.getOperand(0).getMBB();
    MI.eraseFromParent();
    // The false path may also reach Dst.
    bool StillReferenced =
        any_of(MBB.terminators(), [&](const MachineInstr &T) {
          return T.isBranch() && T.getOperand(0).isMBB() &&
                 T.getOperand(0).getMBB() == Dst;
        });
    if (!StillReferenced && MBB.getFallThrough(false) != Dst)
      MBB.removeSuccessor(Dst, /*NormalizeSuccProbs=*/true);
    return true;
  } else if (MaskValue == -1) {
    // Depends only on EXEC
    MI.setDesc(
        TII->get(IsVCCZ ? AMDGPU::S_CBRANCH_EXECZ : AMDGPU::S_CBRANCH_EXECNZ));
  }

  MI.removeOperand(MI.findRegisterUseOperandIdx(CondReg, TRI, false /*Kill*/));
  MI.addImplicitDefUseOperands(*MBB.getParent());

  return true;
}

bool SIPreEmitPeephole::optimizeSetGPR(MachineInstr &First,
                                       MachineInstr &MI) const {
  MachineBasicBlock &MBB = *MI.getParent();
  const MachineFunction &MF = *MBB.getParent();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  MachineOperand *Idx = TII->getNamedOperand(MI, AMDGPU::OpName::src0);
  Register IdxReg = Idx->isReg() ? Idx->getReg() : Register();
  SmallVector<MachineInstr *, 4> ToRemove;
  bool IdxOn = true;

  if (!MI.isIdenticalTo(First))
    return false;

  // Scan back to find an identical S_SET_GPR_IDX_ON
  for (MachineBasicBlock::instr_iterator I = std::next(First.getIterator()),
                                         E = MI.getIterator();
       I != E; ++I) {
    if (I->isBundle() || I->isDebugInstr())
      continue;
    switch (I->getOpcode()) {
    case AMDGPU::S_SET_GPR_IDX_MODE:
      return false;
    case AMDGPU::S_SET_GPR_IDX_OFF:
      IdxOn = false;
      ToRemove.push_back(&*I);
      break;
    default:
      if (I->modifiesRegister(AMDGPU::M0, TRI))
        return false;
      if (IdxReg && I->modifiesRegister(IdxReg, TRI))
        return false;
      if (llvm::any_of(I->operands(), [&MRI, this](const MachineOperand &MO) {
            return MO.isReg() && TRI->isVectorRegister(MRI, MO.getReg());
          })) {
        // The only exception allowed here is another indirect vector move
        // with the same mode.
        if (!IdxOn || !(I->getOpcode() == AMDGPU::V_MOV_B32_indirect_write ||
                        I->getOpcode() == AMDGPU::V_MOV_B32_indirect_read))
          return false;
      }
    }
  }

  MI.eraseFromBundle();
  for (MachineInstr *RI : ToRemove)
    RI->eraseFromBundle();
  return true;
}

bool SIPreEmitPeephole::getBlockDestinations(
    MachineBasicBlock &SrcMBB, MachineBasicBlock *&TrueMBB,
    MachineBasicBlock *&FalseMBB, SmallVectorImpl<MachineOperand> &Cond) {
  if (TII->analyzeBranch(SrcMBB, TrueMBB, FalseMBB, Cond))
    return false;

  if (!FalseMBB)
    FalseMBB = SrcMBB.getNextNode();

  return true;
}

namespace {
class BranchWeightCostModel {
  const SIInstrInfo &TII;
  const TargetSchedModel &SchedModel;
  BranchProbability BranchProb;
  static constexpr uint64_t BranchNotTakenCost = 1;
  uint64_t BranchTakenCost;
  uint64_t ThenCyclesCost = 0;

public:
  BranchWeightCostModel(const SIInstrInfo &TII, const MachineInstr &Branch,
                        const MachineBasicBlock &Succ)
      : TII(TII), SchedModel(TII.getSchedModel()) {
    const MachineBasicBlock &Head = *Branch.getParent();
    const auto *FromIt = find(Head.successors(), &Succ);
    assert(FromIt != Head.succ_end());

    BranchProb = Head.getSuccProbability(FromIt);
    if (BranchProb.isUnknown())
      BranchProb = BranchProbability::getZero();
    BranchTakenCost = SchedModel.computeInstrLatency(&Branch);
  }

  bool isProfitable(const MachineInstr &MI) {
    if (TII.isWaitcnt(MI.getOpcode()))
      return false;

    ThenCyclesCost += SchedModel.computeInstrLatency(&MI);

    // Consider `P = N/D` to be the probability of execz being false (skipping
    // the then-block) The transformation is profitable if always executing the
    // 'then' block is cheaper than executing sometimes 'then' and always
    // executing s_cbranch_execz:
    // * ThenCost <= P*ThenCost + (1-P)*BranchTakenCost + P*BranchNotTakenCost
    // * (1-P) * ThenCost <= (1-P)*BranchTakenCost + P*BranchNotTakenCost
    // * (D-N)/D * ThenCost <= (D-N)/D * BranchTakenCost + N/D *
    // BranchNotTakenCost
    uint64_t Numerator = BranchProb.getNumerator();
    uint64_t Denominator = BranchProb.getDenominator();
    return (Denominator - Numerator) * ThenCyclesCost <=
           ((Denominator - Numerator) * BranchTakenCost +
            Numerator * BranchNotTakenCost);
  }
};

// Skipped VALUs need not issue. Keep the edge when a producer still
// needs intervening ALU instructions on the path around the region.
bool SIPreEmitPeephole::hasPendingVALUHazard(const MachineInstr &Branch) const {
  const auto &ST = Branch.getMF()->getSubtarget<GCNSubtarget>();
  const bool CheckWMMA = ST.hasWMMACoexecutionHazards();
  const unsigned PartialWriteWindow =
      ST.hasTransF16ToPartialVGPRWriteHazard()
          ? GCNHazardRecognizer::TransF16PartialWriteWaitStates
          : 0;
  const unsigned TransUseWindow =
      ST.hasVALUTransUseHazard() ? GCNHazardRecognizer::TransUseWaitStates : 0;
  const unsigned Window =
      CheckWMMA ? GCNHazardRecognizer::getMaxWMMACoexecutionWaitStates(ST)
                : std::max({PartialWriteWindow, TransUseWindow, 1u});

  // Compute reverse reachability lazily. Removing edges can only
  // shrink this set. A call or return can lead to an unseen consumer.
  auto Reaches = [&](auto &Reachable, auto IsConsumer) {
    if (!Reachable) {
      Reachable.emplace();
      SmallVector<const MachineBasicBlock *, 8> Worklist;
      for (const auto &BB : *Branch.getMF())
        if (llvm::any_of(BB.instrs(), IsConsumer))
          Worklist.push_back(&BB);
      while (!Worklist.empty()) {
        const auto *BB = Worklist.pop_back_val();
        if (Reachable->insert(BB).second)
          llvm::append_range(Worklist, BB->predecessors());
      }
    }
    return any_of(Branch.getParent()->successors(),
                  [&](const auto *Succ) { return Reachable->contains(Succ); });
  };
  auto IsMatrix = [](const MachineInstr &MI) {
    return SIInstrInfo::isWMMA(MI) || SIInstrInfo::isSWMMAC(MI);
  };

  auto MayConsumeMatrix = [&](const MachineInstr &MI) {
    return IsMatrix(MI) || MI.isCall() ||
           MI.getOpcode() == AMDGPU::S_SETPC_B64_return ||
           MI.getOpcode() == AMDGPU::SI_RETURN_TO_EPILOG;
  };

  auto MaySkip = [&](const MachineInstr &MI) {
    if (!PossiblySkipped)
      GCNHazardRecognizer::collectPossiblySkipped(*Branch.getMF(),
                                                  PossiblySkipped.emplace());
    return PossiblySkipped->contains(&MI);
  };
  auto Scan = [&](MachineBasicBlock::const_reverse_instr_iterator I,
                  MachineBasicBlock::const_reverse_instr_iterator E,
                  unsigned &VALUs, bool &Drained) {
    for (; I != E && VALUs < Window; ++I) {
      if (I->isBundle() || I->isMetaInstruction())
        continue;
      // A WMMA consumer needs the longest delay for this producer.
      // Continue past an expired producer to look for an older one.
      if (CheckWMMA && TII->isXDLWMMA(*I) &&
          VALUs < GCNHazardRecognizer::getWMMACoexecutionWaitStates(
                      *I, ST, /*ConsumerIsWMMA=*/true))
        return true;
      if (!VALUs) {
        // Non-XDL WMMA can still require one slot before another WMMA.
        if (IsMatrix(*I) && Reaches(CanReachWMMA, MayConsumeMatrix))
          return true;

        // Only an issuing VALU separates CMPX from a lane permute.
        // Ignore trailing V_NOPs conservatively in the other windows too.
        if (ST.hasVcmpxPermlaneHazard()) {
          unsigned Opc = I->getOpcode();
          if (Opc == AMDGPU::V_NOP_e32 || Opc == AMDGPU::V_NOP_e64 ||
              Opc == AMDGPU::V_NOP_sdwa)
            continue;
          if (SIInstrInfo::isVALU(*I, /*AllowLDSDMA=*/false) &&
              I->modifiesRegister(AMDGPU::EXEC, TRI) &&
              Reaches(CanReachPermlane, GCNHazardRecognizer::isPermlane))
            return true;
        }
      }
      if (VALUs < PartialWriteWindow && GCNHazardRecognizer::isTransF16(*I))
        return true;
      if (TransUseWindow &&
          (((SIInstrInfo::isVMEM(*I) || SIInstrInfo::isDS(*I) ||
             SIInstrInfo::isEXP(*I)) &&
            !MaySkip(*I)) ||
           (I->getOpcode() == AMDGPU::S_WAITCNT_DEPCTR &&
            AMDGPU::DepCtr::decodeFieldVaVdst(I->getOperand(0).getImm()) == 0)))
        Drained = true;
      if (SIInstrInfo::isTRANS(*I) &&
          ((!Drained && VALUs < TransUseWindow) ||
           (!VALUs && ST.hasTransCoexecutionHazard())))
        return true;
      if (SIInstrInfo::isVALU(*I, /*AllowLDSDMA=*/false) && !MaySkip(*I))
        ++VALUs;
      if (Drained && !CheckWMMA && VALUs >= std::max(PartialWriteWindow, 1u))
        VALUs = Window;
    }
    return false;
  };

  const MachineBasicBlock *MBB = Branch.getParent();
  unsigned VALUs = 0;
  bool Drained = false;
  if (Scan(std::next(Branch.getReverseIterator()), MBB->instr_rend(), VALUs,
           Drained))
    return true;
  if (VALUs >= Window)
    return false;

  // Fewest VALUs between the end of each visited block and Branch.
  DenseMap<const MachineBasicBlock *, unsigned> MinVALUsAtEnd[2];
  struct Arrival {
    const MachineBasicBlock *Block;
    unsigned Count;
    bool Drained;
  };
  SmallVector<Arrival, 8> Worklist;
  for (const MachineBasicBlock *Pred : MBB->predecessors())
    Worklist.push_back({Pred, VALUs, Drained});

  while (!Worklist.empty()) {
    auto [Block, Count, HadDrain] = Worklist.pop_back_val();
    auto [It, Inserted] = MinVALUsAtEnd[HadDrain].try_emplace(Block, Count);
    if (!Inserted) {
      if (It->second <= Count)
        continue;
      It->second = Count;
    }
    if (Scan(Block->instr_rbegin(), Block->instr_rend(), Count, HadDrain))
      return true;
    if (Count >= Window)
      continue;
    for (const MachineBasicBlock *Pred : Block->predecessors())
      Worklist.push_back({Pred, Count, HadDrain});
  }
  return false;
}

bool SIPreEmitPeephole::mustRetainExeczBranch(
    const MachineInstr &Branch, const MachineBasicBlock &From,
    const MachineBasicBlock &To) const {
  assert(is_contained(Branch.getParent()->successors(), &From));
  BranchWeightCostModel CostModel{*TII, Branch, From};
  bool HasSpacer = false;

  const MachineFunction *MF = From.getParent();
  const auto &ST = MF->getSubtarget<GCNSubtarget>();
  const bool CheckVALU = ST.getGeneration() >= AMDGPUSubtarget::GFX11 ||
                         ST.hasWMMACoexecutionHazards() ||
                         ST.hasVcmpxPermlaneHazard() ||
                         ST.hasTransF16ToPartialVGPRWriteHazard() ||
                         ST.hasTransCoexecutionHazard();
  for (MachineFunction::const_iterator MBBI(&From), ToI(&To), End = MF->end();
       MBBI != End && MBBI != ToI; ++MBBI) {
    const MachineBasicBlock &MBB = *MBBI;

    for (const MachineInstr &MI : MBB.instrs()) {
      // Tensor transfers access memory even with EXEC clear. Inspect
      // bundle members as well, without changing the branch cost model.
      // Keep this check here. SIWholeQuadMode uses
      // hasUnwantedEffectsWhenEXECEmpty to decide where to restore exact
      // execution for per-lane stores.
      if (SIInstrInfo::usesTENSOR_CNT(MI))
        return true;

      // Matrix operations can ignore EXEC. Transpose loads exchange
      // data across lanes, so do not speculate them at empty EXEC either.
      if (SIInstrInfo::isWMMA(MI) || SIInstrInfo::isSWMMAC(MI))
        return true;
      if (ST.hasGFX1250Insts()) {
        switch (MI.getOpcode()) {
        case AMDGPU::DS_LOAD_TR4_B64:
        case AMDGPU::DS_LOAD_TR6_B96:
        case AMDGPU::DS_LOAD_TR8_B64:
        case AMDGPU::DS_LOAD_TR16_B128:
          return true;
        }
      }

      // The hazard recognizer counts the members of a bundle.
      if (CheckVALU && !MI.isBundle() && !MI.isMetaInstruction())
        HasSpacer |= SIInstrInfo::isVALU(MI, /*AllowLDSDMA=*/false) ||
                     (ST.hasVALUTransUseHazard() &&
                      (SIInstrInfo::isVMEM(MI) || SIInstrInfo::isDS(MI) ||
                       SIInstrInfo::isEXP(MI)));

      if (MI.isBundledWithPred())
        continue;

      // When a uniform loop is inside non-uniform control flow, the branch
      // leaving the loop might never be taken when EXEC = 0.
      // Hence we should retain cbranch out of the loop lest it become infinite.
      if (MI.isConditionalBranch())
        return true;

      if (MI.isUnconditionalBranch() &&
          TII->getBranchDestBlock(MI) != MBB.getNextNode())
        return true;

      if (MI.isMetaInstruction())
        continue;

      if (TII->hasUnwantedEffectsWhenEXECEmpty(MI))
        return true;

      if (!CostModel.isProfitable(MI))
        return true;
    }
  }

  // Keep the skip so the hazard recognizer pads the path around the region
  // instead of counting VALUs that may be skipped as spacing.
  return HasSpacer && hasPendingVALUHazard(Branch);
}
} // namespace

// Returns true if the skip branch instruction is removed.
bool SIPreEmitPeephole::removeExeczBranch(MachineInstr &MI,
                                          MachineBasicBlock &SrcMBB) {

  if (!TII->getSchedModel().hasInstrSchedModel())
    return false;

  MachineBasicBlock *TrueMBB = nullptr;
  MachineBasicBlock *FalseMBB = nullptr;
  SmallVector<MachineOperand, 1> Cond;

  if (!getBlockDestinations(SrcMBB, TrueMBB, FalseMBB, Cond))
    return false;

  // Consider only the forward branches.
  if (SrcMBB.getNumber() >= TrueMBB->getNumber())
    return false;

  // Consider only when it is legal and profitable
  if (mustRetainExeczBranch(MI, *FalseMBB, *TrueMBB))
    return false;

  LLVM_DEBUG(dbgs() << "Removing the execz branch: " << MI);
  MI.eraseFromParent();
  SrcMBB.removeSuccessor(TrueMBB);

  return true;
}

/// Remove writes to the FP round mode and FP denorm mode that can never be
/// observed: either the value written is already live in MODE, or a mode write
/// replaces the whole mode field before anything reads it.
///
/// s_round_mode and s_denorm_mode each assign one field of MODE and preserve
/// the rest of the register, so the two fields are tracked independently and a
/// write to one is transparent to the other.
///
/// This is a purely intra-block analysis: the mode on entry to \p SrcMBB is
/// unknown, and a write that is still live at the end of the block is kept for
/// the benefit of the successors.
bool SIPreEmitPeephole::removeRedundantModeWrites(
    MachineBasicBlock &SrcMBB) const {
  bool Changed = false;
  ModeFieldState DenormMode;
  ModeFieldState RoundMode;

  for (MachineInstr &MI : make_early_inc_range(SrcMBB)) {
    if (MI.isDebugInstr())
      continue;

    unsigned Opc = MI.getOpcode();
    if (Opc == AMDGPU::S_DENORM_MODE || Opc == AMDGPU::S_ROUND_MODE) {
      ModeFieldState &Field =
          Opc == AMDGPU::S_DENORM_MODE ? DenormMode : RoundMode;
      int64_t NewValue = MI.getOperand(0).getImm();

      if (Field.PendingWrite) {
        LLVM_DEBUG(dbgs() << "Removing dead mode write: "
                          << *Field.PendingWrite);
        Field.PendingWrite->eraseFromParent();
        ++NumModeWritesRemoved;
        Changed = true;
        Field.PendingWrite = nullptr;
        Field.Value = Field.ValueBeforePendingWrite;
      }

      if (Field.Value == NewValue) {
        LLVM_DEBUG(dbgs() << "Removing redundant mode write: " << MI);
        MI.eraseFromParent();
        ++NumModeWritesRemoved;
        Changed = true;
        continue;
      }

      Field.ValueBeforePendingWrite = Field.Value;
      Field.PendingWrite = &MI;
      Field.Value = NewValue;
      continue;
    }

    // Nothing tracked yet; skip register checks below.
    if (!DenormMode.isTracked() && !RoundMode.isTracked())
      continue;

    // Inline asm cannot declare a MODE clobber, so assume it writes both.
    if (MI.isInlineAsm() || MI.modifiesRegister(AMDGPU::MODE, TRI)) {
      DenormMode = ModeFieldState();
      RoundMode = ModeFieldState();
      continue;
    }

    if (MI.readsRegister(AMDGPU::MODE, TRI) || MI.hasUnmodeledSideEffects()) {
      DenormMode.PendingWrite = nullptr;
      RoundMode.PendingWrite = nullptr;
    }
  }
  return Changed;
}

bool SIPreEmitPeephole::canUnpackingClobberRegister(const MachineInstr &MI) {
  unsigned OpCode = MI.getOpcode();
  Register DstReg = MI.getOperand(0).getReg();
  // Only the first register in the register pair needs to be checked due to the
  // unpacking order. Packed instructions are unpacked such that the lower 32
  // bits (i.e., the first register in the pair) are written first. This can
  // introduce dependencies if the first register is written in one instruction
  // and then read as part of the higher 32 bits in the subsequent instruction.
  // Such scenarios can arise due to specific combinations of op_sel and
  // op_sel_hi modifiers.
  Register UnpackedDstReg = TRI->getSubReg(DstReg, AMDGPU::sub0);

  const MachineOperand *Src0MO = TII->getNamedOperand(MI, AMDGPU::OpName::src0);
  if (Src0MO && Src0MO->isReg()) {
    Register SrcReg0 = Src0MO->getReg();
    unsigned Src0Mods =
        TII->getNamedOperand(MI, AMDGPU::OpName::src0_modifiers)->getImm();
    Register HiSrc0Reg = (Src0Mods & SISrcMods::OP_SEL_1)
                             ? TRI->getSubReg(SrcReg0, AMDGPU::sub1)
                             : TRI->getSubReg(SrcReg0, AMDGPU::sub0);
    // Check if the register selected by op_sel_hi is the same as the first
    // register in the destination register pair.
    if (TRI->regsOverlap(UnpackedDstReg, HiSrc0Reg))
      return true;
  }

  const MachineOperand *Src1MO = TII->getNamedOperand(MI, AMDGPU::OpName::src1);
  if (Src1MO && Src1MO->isReg()) {
    Register SrcReg1 = Src1MO->getReg();
    unsigned Src1Mods =
        TII->getNamedOperand(MI, AMDGPU::OpName::src1_modifiers)->getImm();
    Register HiSrc1Reg = (Src1Mods & SISrcMods::OP_SEL_1)
                             ? TRI->getSubReg(SrcReg1, AMDGPU::sub1)
                             : TRI->getSubReg(SrcReg1, AMDGPU::sub0);
    if (TRI->regsOverlap(UnpackedDstReg, HiSrc1Reg))
      return true;
  }

  // Applicable for packed instructions with 3 source operands, such as
  // V_PK_FMA.
  if (AMDGPU::hasNamedOperand(OpCode, AMDGPU::OpName::src2)) {
    const MachineOperand *Src2MO =
        TII->getNamedOperand(MI, AMDGPU::OpName::src2);
    if (Src2MO && Src2MO->isReg()) {
      Register SrcReg2 = Src2MO->getReg();
      unsigned Src2Mods =
          TII->getNamedOperand(MI, AMDGPU::OpName::src2_modifiers)->getImm();
      Register HiSrc2Reg = (Src2Mods & SISrcMods::OP_SEL_1)
                               ? TRI->getSubReg(SrcReg2, AMDGPU::sub1)
                               : TRI->getSubReg(SrcReg2, AMDGPU::sub0);
      if (TRI->regsOverlap(UnpackedDstReg, HiSrc2Reg))
        return true;
    }
  }
  return false;
}

uint32_t SIPreEmitPeephole::mapToUnpackedOpcode(MachineInstr &I) {
  unsigned Opcode = I.getOpcode();
  // Use 64 bit encoding to allow use of VOP3 instructions.
  // VOP3 e64 instructions allow source modifiers
  // e32 instructions don't allow source modifiers.
  switch (Opcode) {
  case AMDGPU::V_PK_ADD_F32:
  case AMDGPU::V_PK_ADD_F32_gfx1250:
    return AMDGPU::V_ADD_F32_e64;
  case AMDGPU::V_PK_MUL_F32:
  case AMDGPU::V_PK_MUL_F32_gfx1250:
    return AMDGPU::V_MUL_F32_e64;
  case AMDGPU::V_PK_FMA_F32:
  case AMDGPU::V_PK_FMA_F32_gfx1250:
    return AMDGPU::V_FMA_F32_e64;
  default:
    return std::numeric_limits<uint32_t>::max();
  }
  llvm_unreachable("Fully covered switch");
}

void SIPreEmitPeephole::addOperandAndMods(MachineInstrBuilder &NewMI,
                                          unsigned SrcMods, bool IsHiBits,
                                          const MachineOperand &SrcMO) {
  unsigned NewSrcMods = 0;
  unsigned NegModifier = IsHiBits ? SISrcMods::NEG_HI : SISrcMods::NEG;
  unsigned OpSelModifier = IsHiBits ? SISrcMods::OP_SEL_1 : SISrcMods::OP_SEL_0;
  // Packed instructions (VOP3P) do not support ABS. Hence, no checks are done
  // for ABS modifiers.
  // If NEG or NEG_HI is true, we need to negate the corresponding 32 bit
  // lane.
  // NEG_HI shares the same bit position with ABS. But packed instructions do
  // not support ABS. Therefore, NEG_HI must be translated to NEG source
  // modifier for the higher 32 bits. Unpacked VOP3 instructions support
  // ABS, but do not support NEG_HI. Therefore we need to explicitly add the
  // NEG modifier if present in the packed instruction.
  if (SrcMods & NegModifier)
    NewSrcMods |= SISrcMods::NEG;
  // Src modifiers. Only negative modifiers are added if needed. Unpacked
  // operations do not have op_sel, therefore it must be handled explicitly as
  // done below.
  NewMI.addImm(NewSrcMods);
  if (SrcMO.isImm()) {
    NewMI.addImm(SrcMO.getImm());
    return;
  }
  // If op_sel == 0, select register 0 of reg:sub0_sub1.
  Register UnpackedSrcReg = (SrcMods & OpSelModifier)
                                ? TRI->getSubReg(SrcMO.getReg(), AMDGPU::sub1)
                                : TRI->getSubReg(SrcMO.getReg(), AMDGPU::sub0);

  MachineOperand UnpackedSrcMO =
      MachineOperand::CreateReg(UnpackedSrcReg, /*isDef=*/false);
  if (SrcMO.isKill()) {
    // For each unpacked instruction, mark its source registers as killed if the
    // corresponding source register in the original packed instruction was
    // marked as killed.
    //
    // Exception:
    // If the op_sel and op_sel_hi modifiers require both unpacked instructions
    // to use the same register (e.g., due to overlapping access to low/high
    // bits of the same packed register), then only the *second* (latter)
    // instruction should mark the register as killed. This is because the
    // second instruction handles the higher bits and is effectively the last
    // user of the full register pair.

    bool OpSel = SrcMods & SISrcMods::OP_SEL_0;
    bool OpSelHi = SrcMods & SISrcMods::OP_SEL_1;
    bool KillState = true;
    if ((OpSel == OpSelHi) && !IsHiBits)
      KillState = false;
    UnpackedSrcMO.setIsKill(KillState);
  }
  NewMI.add(UnpackedSrcMO);
}

void SIPreEmitPeephole::collectUnpackingCandidates(
    MachineInstr &BeginMI, SetVector<MachineInstr *> &InstrsToUnpack,
    uint16_t NumMFMACycles) {
  auto *BB = BeginMI.getParent();
  auto E = BB->end();
  int TotalCyclesBetweenCandidates = 0;
  const TargetSchedModel &SchedModel = TII->getSchedModel();
  Register MFMADef = BeginMI.getOperand(0).getReg();

  for (auto I = std::next(BeginMI.getIterator()); I != E; ++I) {
    MachineInstr &Instr = *I;
    uint32_t UnpackedOpCode = mapToUnpackedOpcode(Instr);
    bool IsUnpackable =
        !(UnpackedOpCode == std::numeric_limits<uint32_t>::max());
    if (Instr.isMetaInstruction())
      continue;
    if ((Instr.isTerminator()) ||
        (TII->isNeverCoissue(Instr) && !IsUnpackable) ||
        (SIInstrInfo::modifiesModeRegister(Instr) &&
         Instr.modifiesRegister(AMDGPU::EXEC, TRI)))
      return;

    const MCSchedClassDesc *InstrSchedClassDesc =
        SchedModel.resolveSchedClass(&Instr);
    uint16_t Latency =
        SchedModel.getWriteProcResBegin(InstrSchedClassDesc)->ReleaseAtCycle;
    TotalCyclesBetweenCandidates += Latency;

    if (TotalCyclesBetweenCandidates >= NumMFMACycles - 1)
      return;
    // Identify register dependencies between those used by the MFMA
    // instruction and the following packed instructions. Also checks for
    // transitive dependencies between the MFMA def and candidate instruction
    // def and uses. Conservatively ensures that we do not incorrectly
    // read/write registers.
    for (const MachineOperand &InstrMO : Instr.operands()) {
      if (!InstrMO.isReg() || !InstrMO.getReg().isValid())
        continue;
      if (TRI->regsOverlap(MFMADef, InstrMO.getReg()))
        return;
    }
    if (!IsUnpackable)
      continue;

    if (canUnpackingClobberRegister(Instr))
      return;
    // If it's a packed instruction, adjust latency: remove the packed
    // latency, add latency of two unpacked instructions (currently estimated
    // as 2 cycles).
    TotalCyclesBetweenCandidates -= Latency;
    // TODO: improve latency handling based on instruction modeling.
    TotalCyclesBetweenCandidates += 2;
    // Subtract 1 to account for MFMA issue latency.
    if (TotalCyclesBetweenCandidates < NumMFMACycles - 1)
      InstrsToUnpack.insert(&Instr);
  }
}

void SIPreEmitPeephole::performF32Unpacking(MachineInstr &I) {
  const MachineOperand &DstOp = I.getOperand(0);

  uint32_t UnpackedOpcode = mapToUnpackedOpcode(I);
  assert(UnpackedOpcode != std::numeric_limits<uint32_t>::max() &&
         "Unsupported Opcode");

  MachineInstrBuilder Op0LOp1L =
      createUnpackedMI(I, UnpackedOpcode, /*IsHiBits=*/false);
  MachineOperand &LoDstOp = Op0LOp1L->getOperand(0);

  LoDstOp.setIsUndef(DstOp.isUndef());

  MachineInstrBuilder Op0HOp1H =
      createUnpackedMI(I, UnpackedOpcode, /*IsHiBits=*/true);
  MachineOperand &HiDstOp = Op0HOp1H->getOperand(0);

  uint32_t IFlags = I.getFlags();
  Op0LOp1L->setFlags(IFlags);
  Op0HOp1H->setFlags(IFlags);
  LoDstOp.setIsRenamable(DstOp.isRenamable());
  HiDstOp.setIsRenamable(DstOp.isRenamable());

  I.eraseFromParent();
}

MachineInstrBuilder SIPreEmitPeephole::createUnpackedMI(MachineInstr &I,
                                                        uint32_t UnpackedOpcode,
                                                        bool IsHiBits) {
  MachineBasicBlock &MBB = *I.getParent();
  const DebugLoc &DL = I.getDebugLoc();
  const MachineOperand *SrcMO0 = TII->getNamedOperand(I, AMDGPU::OpName::src0);
  const MachineOperand *SrcMO1 = TII->getNamedOperand(I, AMDGPU::OpName::src1);
  Register DstReg = I.getOperand(0).getReg();
  unsigned OpCode = I.getOpcode();
  Register UnpackedDstReg = IsHiBits ? TRI->getSubReg(DstReg, AMDGPU::sub1)
                                     : TRI->getSubReg(DstReg, AMDGPU::sub0);

  int64_t ClampVal = TII->getNamedOperand(I, AMDGPU::OpName::clamp)->getImm();
  unsigned Src0Mods =
      TII->getNamedOperand(I, AMDGPU::OpName::src0_modifiers)->getImm();
  unsigned Src1Mods =
      TII->getNamedOperand(I, AMDGPU::OpName::src1_modifiers)->getImm();

  MachineInstrBuilder NewMI = BuildMI(MBB, I, DL, TII->get(UnpackedOpcode));
  NewMI.addDef(UnpackedDstReg); // vdst
  addOperandAndMods(NewMI, Src0Mods, IsHiBits, *SrcMO0);
  addOperandAndMods(NewMI, Src1Mods, IsHiBits, *SrcMO1);

  if (AMDGPU::hasNamedOperand(OpCode, AMDGPU::OpName::src2)) {
    const MachineOperand *SrcMO2 =
        TII->getNamedOperand(I, AMDGPU::OpName::src2);
    unsigned Src2Mods =
        TII->getNamedOperand(I, AMDGPU::OpName::src2_modifiers)->getImm();
    addOperandAndMods(NewMI, Src2Mods, IsHiBits, *SrcMO2);
  }
  NewMI.addImm(ClampVal); // clamp
  // Packed instructions do not support output modifiers. safe to assign them 0
  // for this use case
  NewMI.addImm(0); // omod
  return NewMI;
}

PreservedAnalyses
llvm::SIPreEmitPeepholePass::run(MachineFunction &MF,
                                 MachineFunctionAnalysisManager &MFAM) {
  auto *MLI = MFAM.getCachedResult<MachineLoopAnalysis>(MF);
  SIPreEmitPeephole Impl;

  if (Impl.run(MF, MLI)) {
    auto PA = getMachineFunctionPassPreservedAnalyses();
    PA.preserve<MachineLoopAnalysis>();
    return PA;
  }

  return PreservedAnalyses::all();
}

namespace {

// How well a VALU can be co-issued with a VALU of another wave on the same
// SIMD, from A (best) to C (never). A SIMD co-issues VALUs of two waves: the
// oldest wave with a VALU ready to issue (the older wave) and a younger wave. A
// VALU of the younger wave, of class Y as given by getYoungerVALUClass, can
// be co-issued next to a VALU of the older wave, of class O as given by
// getOlderVALUClass, iff Y + O <= 1.
enum class VALUCoexecClass { A = 0, B = 1, C = 2 };

} // end anonymous namespace

static bool canCoissueVALUs(VALUCoexecClass Younger, VALUCoexecClass Older) {
  return static_cast<unsigned>(Younger) + static_cast<unsigned>(Older) <= 1;
}

static bool hasVectorOperandOf64Bits(const MachineInstr &MI) {
  return any_of(MI.explicit_operands(), [](const MachineOperand &MO) {
    return MO.isReg() && AMDGPU::AV_64RegClass.contains(MO.getReg());
  });
}

// The class from the co-execution fields of the VOP pseudo, or B if the VALU
// has none.
static VALUCoexecClass getVALUCoexecClass(const MachineInstr &MI,
                                          const GCNSubtarget &ST,
                                          bool Younger) {
  const AMDGPU::VOPCoexecClassInfo *Info =
      AMDGPU::getVOPCoexecClassInfo(MI.getOpcode());
  if (!Info)
    return VALUCoexecClass::B;
  const bool Has64BitAndMul32 = ST.hasCrossWaveVALUCoexec64BitAndMul32();
  return static_cast<VALUCoexecClass>(
      Younger ? (Has64BitAndMul32 ? Info->CoexecYounger64BitAndMul32
                                  : Info->CoexecYounger)
              : (Has64BitAndMul32 ? Info->CoexecOlder64BitAndMul32
                                  : Info->CoexecOlder));
}

// The class of a VALU of the younger wave.
static VALUCoexecClass getYoungerVALUClass(const MachineInstr &MI,
                                           const GCNSubtarget &ST) {
  if (SIInstrInfo::isDPP(MI) || SIInstrInfo::isSDWA(MI) ||
      SIInstrInfo::isTRANS(MI) || SIInstrInfo::isVOP3P(MI) ||
      SIInstrInfo::isDOT(MI))
    return VALUCoexecClass::C;
  return getVALUCoexecClass(MI, ST, /*Younger=*/true);
}

// The class of a VALU of the older wave.
static VALUCoexecClass getOlderVALUClass(const MachineInstr &MI,
                                         const GCNSubtarget &ST) {
  if (AMDGPU::getVOPCoexecClassInfo(MI.getOpcode()) == nullptr &&
      (SIInstrInfo::isTRANS(MI) || SIInstrInfo::isVOP3P(MI) ||
       SIInstrInfo::isDOT(MI)))
    return VALUCoexecClass::C;
  VALUCoexecClass Class = getVALUCoexecClass(MI, ST, /*Younger=*/false);
  // Without CrossWaveVALUCoexec64BitAndMul32, no VALU can be co-issued next to
  // a VALU with a 64-bit operand.
  if (Class == VALUCoexecClass::B &&
      !ST.hasCrossWaveVALUCoexec64BitAndMul32() && hasVectorOperandOf64Bits(MI))
    return VALUCoexecClass::C;
  return Class;
}

// The occupancy, further limited by the VGPRs and AGPRs actually allocated.
// The occupancy recorded in SIMachineFunctionInfo is only an estimate made
// before register allocation.
static unsigned getAllocatedOccupancy(const MachineFunction &MF,
                                      const GCNSubtarget &ST) {
  const SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();
  const SIRegisterInfo *TRI = ST.getRegisterInfo();
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  unsigned NumVGPRs = TRI->getNumUsedPhysRegs(MRI, AMDGPU::VGPR_32RegClass,
                                              /*IncludeCalls=*/false);
  unsigned NumAGPRs = TRI->getNumUsedPhysRegs(MRI, AMDGPU::AGPR_32RegClass,
                                              /*IncludeCalls=*/false);
  unsigned Total =
      AMDGPU::getTotalNumVGPRs(ST.hasGFX90AInsts(), NumAGPRs, NumVGPRs);
  return std::min(
      MFI->getOccupancy(),
      ST.getOccupancyWithNumVGPRs(Total, MFI->getDynamicVGPRBlockSize()));
}

// Very rough ballpark values that work for the cases measured so far. They can
// be adjusted up or down as needed.
static constexpr unsigned MinBlockingVALUs = 10;
static constexpr unsigned MinOlderABPct = 70;
static constexpr unsigned MinYoungerAPct = 50;
static constexpr unsigned MaxLoopInstrs = 500;

// Returns std::nullopt if L has more than MaxLoopInstrs instructions, otherwise
// whether at least MinOlderABPct percent of its instructions are VALUs of older
// class A or B and at least MinYoungerAPct percent are VALUs of younger class
// A.
static std::optional<bool> isCrossWaveVALUCoexecLoop(const MachineLoop &L,
                                                     const GCNSubtarget &ST) {
  unsigned NumInstrs = 0, NumOlderAB = 0, NumYoungerA = 0;
  for (const MachineBasicBlock *MBB : L.blocks()) {
    for (const MachineInstr &MI : MBB->instrs()) {
      if (MI.isMetaInstruction() || MI.isBundle())
        continue;
      if (++NumInstrs > MaxLoopInstrs)
        return std::nullopt;
      if (!SIInstrInfo::isVALU(MI, /*AllowLDSDMA=*/false) ||
          SIInstrInfo::isMFMA(MI))
        continue;
      if (canCoissueVALUs(VALUCoexecClass::A, getOlderVALUClass(MI, ST)))
        ++NumOlderAB;
      if (getYoungerVALUClass(MI, ST) == VALUCoexecClass::A)
        ++NumYoungerA;
    }
  }
  return NumOlderAB * 100 >= NumInstrs * MinOlderABPct &&
         NumYoungerA * 100 >= NumInstrs * MinYoungerAPct;
}

namespace {

// Inserts s_nop 0 into the blocks of a loop, scanned one at a time (see
// SIPreEmitPeephole::optimizeCrossWaveVALUCoexec).
class CrossWaveVALUCoexecScanner {
  const GCNSubtarget &ST;
  const SIInstrInfo &TII;
  // The older class of each VALU in the current VALU sequence.
  SmallVector<VALUCoexecClass, 64> VALUSeq;
  // Candidate insertion points in the current VALU sequence: the first of at
  // least 2 younger class A VALUs immediately following a VALU X of another
  // younger class, its index in VALUSeq, and the younger class of X.
  struct Candidate {
    MachineInstr *MI;
    size_t Idx;
    VALUCoexecClass XClass;
  };
  SmallVector<Candidate, 4> Candidates;

  unsigned getPasses(const MachineInstr &MI) const;
  bool closeVALUSeq();

public:
  explicit CrossWaveVALUCoexecScanner(const GCNSubtarget &ST)
      : ST(ST), TII(*ST.getInstrInfo()) {}

  // Returns whether s_nop 0 has been inserted into MBB.
  bool scanBlock(MachineBasicBlock &MBB);
};

} // end anonymous namespace

unsigned CrossWaveVALUCoexecScanner::getPasses(const MachineInstr &MI) const {
  const TargetSchedModel &SchedModel = TII.getSchedModel();
  const MCSchedClassDesc *SC = SchedModel.resolveSchedClass(&MI);
  const MCWriteProcResEntry *WPR = SchedModel.getWriteProcResBegin(SC);
  return WPR != SchedModel.getWriteProcResEnd(SC) ? WPR->ReleaseAtCycle : 1;
}

// Inserts s_nop 0 before each candidate in the current VALU sequence that is
// followed by at least MinBlockingVALUs VALUs of older class A or B before the
// first VALU with which its X can be co-issued. Returns whether any was
// inserted.
bool CrossWaveVALUCoexecScanner::closeVALUSeq() {
  bool Inserted = false;
  for (const Candidate &C : Candidates) {
    unsigned NumBlocking = 0;
    for (VALUCoexecClass OC : drop_begin(VALUSeq, C.Idx)) {
      if (NumBlocking >= MinBlockingVALUs || canCoissueVALUs(C.XClass, OC))
        break;
      if (canCoissueVALUs(VALUCoexecClass::A, OC))
        ++NumBlocking;
    }
    if (NumBlocking >= MinBlockingVALUs) {
      BuildMI(*C.MI->getParent(), C.MI, C.MI->getDebugLoc(),
              TII.get(AMDGPU::S_NOP))
          .addImm(0);
      Inserted = true;
    }
  }
  Candidates.clear();
  VALUSeq.clear();
  return Inserted;
}

bool CrossWaveVALUCoexecScanner::scanBlock(MachineBasicBlock &MBB) {
  bool Inserted = false;
  // VALUs issued within the expected duration of an MFMA are not part of a
  // VALU sequence, so that the wave's own VALUs that execute alongside the
  // MFMA, which is more predictable than cross-wave co-issue, are left
  // undisturbed.
  unsigned MFMAPassesLeft = 0;
  // The younger class of the previous VALU if it is not A.
  std::optional<VALUCoexecClass> PrevXClass;
  // After a VALU X whose younger class is not A, the first instruction of the
  // immediately following sequence of younger class A VALUs, the length of
  // that sequence so far, and the younger class of X.
  MachineInstr *ASeqStart = nullptr;
  unsigned ASeqLen = 0;
  VALUCoexecClass ASeqXClass = VALUCoexecClass::B;
  for (MachineInstr &MI : MBB.instrs()) {
    if (MI.isMetaInstruction() || MI.isBundle())
      continue;
    bool InMFMAShadow = MFMAPassesLeft > 0;
    bool IsMFMA = SIInstrInfo::isMFMA(MI);
    if (IsMFMA)
      MFMAPassesLeft = std::max(MFMAPassesLeft, getPasses(MI));
    else if (InMFMAShadow)
      MFMAPassesLeft -= std::min(MFMAPassesLeft, getPasses(MI));
    if (!SIInstrInfo::isVALU(MI, /*AllowLDSDMA=*/false) || IsMFMA ||
        InMFMAShadow) {
      Inserted |= closeVALUSeq();
      PrevXClass.reset();
      ASeqStart = nullptr;
      continue;
    }
    VALUCoexecClass YC = getYoungerVALUClass(MI, ST);
    VALUSeq.push_back(getOlderVALUClass(MI, ST));
    if (YC != VALUCoexecClass::A || MI.isInsideBundle()) {
      ASeqStart = nullptr;
    } else if (PrevXClass) {
      ASeqStart = &MI;
      ASeqLen = 0;
      ASeqXClass = *PrevXClass;
    }
    if (ASeqStart && ++ASeqLen == 2)
      Candidates.push_back({ASeqStart, VALUSeq.size() - 2, ASeqXClass});
    if (YC != VALUCoexecClass::A)
      PrevXClass = YC;
    else
      PrevXClass.reset();
  }
  Inserted |= closeVALUSeq();
  return Inserted;
}

// A SIMD can co-issue VALUs of two waves (see VALUCoexecClass). Assuming
// that the waves run the same code, while the older wave issues a sequence S
// of VALUs, a younger wave's next VALU X stalls unless X can be co-issued
// with S, and so do the VALUs S' that follow X, even if S' could be co-issued
// with S, until the older wave issues a VALU next to which X can be co-issued
// or a non-VALU instruction. An s_nop 0 in the older wave lets the younger wave
// issue X while the older wave issues the s_nop 0. It is inserted between a
// VALU X and an immediately following sequence S' of VALUs if 1) X is of
// younger class B or C, 2) S' starts with at least 2 VALUs of younger class A,
// to amortize the s_nop 0, and 3) S' has at least MinBlockingVALUs VALUs of
// older class A or B before the first VALU with which X can be co-issued. It
// is inserted only outside MFMA shadows and when the occupancy is not known to
// be 1.
//
// This is applied only to relatively small loops (see MaxLoopInstrs) whose
// bodies consist mostly of VALUs that are likely to be co-issued (see
// MinOlderABPct and MinYoungerAPct), where unblocking the younger wave's class
// B or C VALU pays off on every iteration. Loops are processed from the
// innermost outward, and a loop is skipped if s_nop 0 has been inserted into
// one of its subloops.
bool SIPreEmitPeephole::optimizeCrossWaveVALUCoexec(MachineFunction &MF) const {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  if (!ST.hasCrossWaveVALUCoexecution() || !MLI || MLI->empty() ||
      getAllocatedOccupancy(MF, ST) < 2)
    return false;

  // Subloops come before the loops containing them. The blocks of a loop L that
  // are not in a subloop of L are scanned one at a time unless processing of L
  // is given up. Processing of the loops containing L is given up if s_nop 0 is
  // inserted into L or a subloop of L, or if L is too large.
  CrossWaveVALUCoexecScanner Scanner(ST);
  bool Changed = false;
  SmallPtrSet<const MachineLoop *, 8> GivenUp;
  SmallVector<MachineLoop *, 4> Loops = MLI->getLoopsInPreorder();
  for (MachineLoop *L : reverse(Loops)) {
    if (any_of(L->getSubLoops(),
               [&](const MachineLoop *Sub) { return GivenUp.contains(Sub); })) {
      GivenUp.insert(L);
      continue;
    }
    std::optional<bool> IsCoexec = isCrossWaveVALUCoexecLoop(*L, ST);
    if (!IsCoexec) {
      GivenUp.insert(L);
      continue;
    }
    if (!*IsCoexec)
      continue;
    bool Inserted = false;
    for (MachineBasicBlock *MBB : L->blocks())
      if (MLI->getLoopFor(MBB) == L)
        Inserted |= Scanner.scanBlock(*MBB);
    if (Inserted) {
      GivenUp.insert(L);
      Changed = true;
    }
  }
  return Changed;
}

bool SIPreEmitPeephole::run(MachineFunction &MF, MachineLoopInfo *LoopInfo) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  TII = ST.getInstrInfo();
  CanReachPermlane.reset();
  CanReachWMMA.reset();
  PossiblySkipped.reset();
  TRI = &TII->getRegisterInfo();
  MLI = LoopInfo;
  bool Changed = false;
  bool FoldedEdge = false;

  MF.RenumberBlocks();

  for (MachineBasicBlock &MBB : MF) {
    Changed |= removeRedundantModeWrites(MBB);

    MachineBasicBlock::iterator TermI = MBB.getFirstTerminator();
    // Check first terminator for branches to optimize
    if (TermI != MBB.end()) {
      MachineInstr &MI = *TermI;
      switch (MI.getOpcode()) {
      case AMDGPU::S_CBRANCH_VCCZ:
      case AMDGPU::S_CBRANCH_VCCNZ: {
        unsigned NumSuccs = MBB.succ_size();
        Changed |= optimizeVccBranch(MI);
        FoldedEdge |= MBB.succ_size() != NumSuccs;
        break;
      }
      case AMDGPU::S_CBRANCH_EXECZ:
        Changed |= removeExeczBranch(MI, MBB);
        break;
      }
    }

    if (!ST.hasVGPRIndexMode())
      continue;

    MachineInstr *SetGPRMI = nullptr;
    const unsigned Threshold = 20;
    unsigned Count = 0;
    // Scan the block for two S_SET_GPR_IDX_ON instructions to see if a
    // second is not needed. Do expensive checks in the optimizeSetGPR()
    // and limit the distance to 20 instructions for compile time purposes.
    // Note: this needs to work on bundles as S_SET_GPR_IDX* instructions
    // may be bundled with the instructions they modify.
    for (auto &MI : make_early_inc_range(MBB.instrs())) {
      if (Count == Threshold)
        SetGPRMI = nullptr;
      else
        ++Count;

      if (MI.getOpcode() != AMDGPU::S_SET_GPR_IDX_ON)
        continue;

      Count = 0;
      if (!SetGPRMI) {
        SetGPRMI = &MI;
        continue;
      }

      if (optimizeSetGPR(*SetGPRMI, MI))
        Changed = true;
      else
        SetGPRMI = &MI;
    }
  }

  // A constant branch can also make a latch unreachable by removing
  // an edge in the body of a loop. Update loop information once before
  // cross-wave optimization or a later pass can use it.
  if (FoldedEdge && MLI) {
    MachineDominatorTree MDT(MF);
    MLI->releaseMemory();
    MLI->calculate(MDT);
  }

  // TODO: Fold this into previous block, if possible. Evaluate and handle any
  // side effects.

  // Perform the extra MF scans only for supported archs
  if (!ST.hasGFX940Insts())
    return Changed;
  for (MachineBasicBlock &MBB : MF) {
    // Unpack packed instructions overlapped by MFMAs. This allows the
    // compiler to co-issue unpacked instructions with MFMA
    const TargetSchedModel &SchedModel = TII->getSchedModel();
    SetVector<MachineInstr *> InstrsToUnpack;
    for (auto &MI : make_early_inc_range(MBB.instrs())) {
      if (!SIInstrInfo::isMFMA(MI))
        continue;
      const MCSchedClassDesc *SchedClassDesc =
          SchedModel.resolveSchedClass(&MI);
      uint16_t NumMFMACycles =
          SchedModel.getWriteProcResBegin(SchedClassDesc)->ReleaseAtCycle;
      collectUnpackingCandidates(MI, InstrsToUnpack, NumMFMACycles);
    }
    for (MachineInstr *MI : InstrsToUnpack) {
      performF32Unpacking(*MI);
    }
    if (!InstrsToUnpack.empty())
      Changed = true;
  }

  Changed |= optimizeCrossWaveVALUCoexec(MF);

  return Changed;
}
