//===-- SparcLeon5LoopAlign.cpp - Align loops for LEON5 dual issue --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LEON5 fetches two instructions at a time from an eight-byte aligned
// address, and only the two instructions of one fetch word can issue
// together. Where a loop starts within a fetch word therefore decides which
// instructions of its body pair, which for a short loop can change the
// cycles per iteration by one or more.
//
// This pass runs last, when the final instruction sizes are known. For each
// innermost loop that is laid out as one run of blocks ending in its backward
// branch, it estimates the cycles per iteration at both offsets in a fetch
// word, using the scheduling model for latencies and resources and the LEON5
// pairing rules. If one offset is cheaper, it aligns a block before the loop
// to eight bytes, chosen so that the loop gets that offset. The assembler
// then pads there if needed.
//
//===----------------------------------------------------------------------===//

#include "Sparc.h"
#include "SparcInstrInfo.h"
#include "SparcSubtarget.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineBranchProbabilityInfo.h"
#include "llvm/CodeGen/MachineCycleAnalysis.h"
#include "llvm/CodeGen/MachineDominators.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/TargetSchedule.h"
#include "llvm/IR/Analysis.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Target/TargetMachine.h"

#include <optional>

using namespace llvm;

#define DEBUG_TYPE "sparc-leon5-loop-align"

STATISTIC(NumAligned, "Number of loops given an offset by an alignment");

namespace {

class SparcLeon5LoopAlignImpl {
public:
  bool run(MachineFunction &MF, MachineLoopInfo &LI,
           function_ref<MachineBlockFrequencyInfo &()> GetBFI);

private:
  /// A loop the pass can move: its first and last block in the layout, and
  /// its body in layout order up to and including the delay slot of the
  /// backward branch.
  struct Candidate {
    MachineBasicBlock *Top;
    MachineBasicBlock *Bottom;
    SmallVector<MachineInstr *, 32> Body;
    /// The instructions of Body in the delay slot of an annulled forward
    /// branch. They do not execute when the loop goes on to its backward
    /// branch.
    SmallPtrSet<const MachineInstr *, 4> Annulled;
  };

  const SparcInstrInfo *TII = nullptr;
  const TargetRegisterInfo *TRI = nullptr;
  MachineBlockFrequencyInfo *MBFI = nullptr;
  TargetSchedModel SchedModel;

  bool getCandidate(MachineBasicBlock *Top, MachineBasicBlock *Bottom,
                    Candidate &C) const;
  bool alignBlockBefore(MachineFunction &MF, const Candidate &C,
                        MachineFunction::iterator RegionBegin,
                        unsigned WantOffset, unsigned Saved);
  bool chooseLoopOffset(MachineFunction &MF, const Candidate &C,
                        MachineFunction::iterator RegionBegin);
  unsigned instSize(const MachineInstr &MI) const;
  unsigned iterationCost(const Candidate &C, unsigned Start) const;
  bool isRegisterAccess(const MachineOperand &MO) const;
  bool feeds(const MachineInstr &First, const MachineInstr &Second) const;
  bool canPair(const MachineInstr &First, bool FirstLate,
               const MachineInstr &Second) const;
};

class SparcLeon5LoopAlignLegacy : public MachineFunctionPass {
public:
  static char ID;
  SparcLeon5LoopAlignLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "Sparc LEON5 loop alignment";
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoVRegs();
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // end anonymous namespace

char SparcLeon5LoopAlignLegacy::ID = 0;

INITIALIZE_PASS(SparcLeon5LoopAlignLegacy, DEBUG_TYPE,
                "Sparc LEON5 loop alignment", false, false)

FunctionPass *llvm::createSparcLeon5LoopAlignLegacyPass() {
  return new SparcLeon5LoopAlignLegacy();
}

/// Bytes that MI takes.
unsigned SparcLeon5LoopAlignImpl::instSize(const MachineInstr &MI) const {
  // getInstSizeInBytes counts the delay slot of a delayed instruction for
  // branch relaxation, but here the delay slot is filled and counted as an
  // instruction of its own.
  return MI.hasDelaySlot() ? TII->get(MI.getOpcode()).getSize()
                           : TII->getInstSizeInBytes(MI);
}

/// A branch with the annul bit, which executes its delay slot only when it is
/// a conditional branch that is taken. LEON5 only has the V8 branches.
static bool isAnnulledBranch(unsigned Opc) {
  return Opc == SP::BCONDA || Opc == SP::FBCONDA;
}

/// A logic operation that does not set the condition codes.
static bool isLogicOp(unsigned Opc) {
  switch (Opc) {
  case SP::ANDrr:
  case SP::ANDri:
  case SP::ANDNrr:
  case SP::ANDNri:
  case SP::ORrr:
  case SP::ORri:
  case SP::ORNrr:
  case SP::ORNri:
  case SP::XORrr:
  case SP::XORri:
  case SP::XNORrr:
  case SP::XNORri:
    return true;
  default:
    return false;
  }
}

/// An add or subtract that does not set the condition codes.
static bool isAddSub(unsigned Opc) {
  return Opc == SP::ADDrr || Opc == SP::ADDri || Opc == SP::SUBrr ||
         Opc == SP::SUBri;
}

/// An ALU operation that sets the integer condition codes.
static bool isCCOp(unsigned Opc) {
  switch (Opc) {
  case SP::ADDCCrr:
  case SP::ADDCCri:
  case SP::SUBCCrr:
  case SP::SUBCCri:
  case SP::ANDCCrr:
  case SP::ANDCCri:
  case SP::ANDNCCrr:
  case SP::ANDNCCri:
  case SP::ORCCrr:
  case SP::ORCCri:
  case SP::ORNCCrr:
  case SP::ORNCCri:
  case SP::XORCCrr:
  case SP::XORCCri:
  case SP::XNORCCrr:
  case SP::XNORCCri:
    return true;
  default:
    return false;
  }
}

/// Operations that the LEON5 late ALU can execute.
static bool isLateALUOp(unsigned Opc) {
  switch (Opc) {
  case SP::SLLrr:
  case SP::SLLri:
  case SP::SRLrr:
  case SP::SRLri:
  case SP::SRArr:
  case SP::SRAri:
    return true;
  default:
    return isLogicOp(Opc) || isAddSub(Opc) || isCCOp(Opc);
  }
}

/// The data operand of an integer store, or null for other instructions.
static const MachineOperand *getStoreData(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case SP::STBrr:
  case SP::STBri:
  case SP::STHrr:
  case SP::STHri:
  case SP::STrr:
  case SP::STri:
  case SP::STDrr:
  case SP::STDri:
    return &MI.getOperand(2);
  default:
    return nullptr;
  }
}

/// An integer load or multiply, whose result the late ALU can take.
static bool isIntLoadOrMul(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case SP::UMULrr:
  case SP::UMULri:
  case SP::SMULrr:
  case SP::SMULri:
  case SP::UMULCCrr:
  case SP::UMULCCri:
  case SP::SMULCCrr:
  case SP::SMULCCri:
    return true;
  default:
    break;
  }
  if (!MI.mayLoad() || MI.mayStore() || MI.getNumExplicitDefs() != 1)
    return false;
  Register Def = MI.getOperand(0).getReg();
  return SP::IntRegsRegClass.contains(Def) || SP::IntPairRegClass.contains(Def);
}

/// The second integer source register of a register-register instruction,
/// or none.
static Register getIntRS2(const MachineInstr &MI) {
  unsigned Seen = 0;
  for (const MachineOperand &MO : MI.explicit_uses()) {
    if (!MO.isReg())
      return Register();
    if (++Seen == 2)
      return SP::IntRegsRegClass.contains(MO.getReg()) ? MO.getReg()
                                                       : Register();
  }
  return Register();
}

/// Whether First and Second together need more than the four integer
/// register-file read ports: a register-register store with a data register,
/// and a register-register operation.
static bool needsTooManyReadPorts(const MachineInstr &First,
                                  const MachineInstr &Second) {
  auto IsThreeRegStore = [](const MachineInstr &MI) {
    const MachineOperand *Data = getStoreData(MI);
    Register RS2 = getIntRS2(MI);
    return Data && RS2 && RS2 != SP::G0 && Data->getReg() != SP::G0;
  };
  auto UsesRS2 = [](const MachineInstr &MI) {
    Register RS2 = getIntRS2(MI);
    return RS2 && RS2 != SP::G0;
  };
  return (IsThreeRegStore(First) && UsesRS2(Second)) ||
         (IsThreeRegStore(Second) && UsesRS2(First));
}

/// Whether the register operand MO is a read or write of a register. %g0 is
/// not, and an implicit operand with an allocatable register only keeps the
/// liveness of a register pair and does not access the register.
bool SparcLeon5LoopAlignImpl::isRegisterAccess(const MachineOperand &MO) const {
  Register Reg = MO.getReg();
  return Reg && Reg != SP::G0 &&
         !(MO.isImplicit() && TRI->isInAllocatableClass(Reg));
}

/// Whether First writes a register that Second reads.
bool SparcLeon5LoopAlignImpl::feeds(const MachineInstr &First,
                                    const MachineInstr &Second) const {
  for (const MachineOperand &Def : First.all_defs())
    if (isRegisterAccess(Def))
      for (const MachineOperand &Use : Second.all_uses())
        if (isRegisterAccess(Use) &&
            TRI->regsOverlap(Def.getReg(), Use.getReg()))
          return true;
  return false;
}

/// Whether Second issues in the late ALU when it pairs with First, which it
/// depends on: after a load, or as a condition-code operation after an ALU
/// operation. A multiply never pairs with an instruction that reads its
/// result.
static bool isLatePair(const MachineInstr &First, const MachineInstr &Second) {
  unsigned O2 = Second.getOpcode();
  return (First.mayLoad() && isIntLoadOrMul(First) && isLateALUOp(O2)) ||
         (isLateALUOp(First.getOpcode()) && isCCOp(O2));
}

/// Whether First and Second, the two halves of one fetch word, can issue in
/// the same cycle as far as their registers are concerned.
/// FirstLate says whether First itself executes in the late ALU.
bool SparcLeon5LoopAlignImpl::canPair(const MachineInstr &First, bool FirstLate,
                                      const MachineInstr &Second) const {
  if (needsTooManyReadPorts(First, Second))
    return false;
  for (const MachineOperand &Def : First.all_defs()) {
    if (!isRegisterAccess(Def))
      continue;
    for (const MachineOperand &Use : Second.all_uses()) {
      if (!isRegisterAccess(Use) ||
          !TRI->regsOverlap(Def.getReg(), Use.getReg()))
        continue;
      unsigned O1 = First.getOpcode(), O2 = Second.getOpcode();
      // Store data is read late, and the pairing check only compares the
      // address registers of a store, so an ALU operation that does not run
      // late can feed the data of a store in the same pair.
      bool StoreData = &Use == getStoreData(Second);
      // Dependent pairs that LEON5 can issue together: a load feeding the
      // late ALU, an ALU operation feeding a condition-code operation (which
      // then runs late), logic or add/sub or SETHI feeding logic, and
      // condition codes feeding a branch.
      bool Cascade =
          (StoreData && isLateALUOp(O1) && !FirstLate) ||
          (isLatePair(First, Second) && !(FirstLate && isCCOp(O2))) ||
          ((isLogicOp(O1) || isAddSub(O1) || O1 == SP::SETHIi) &&
           isLogicOp(O2)) ||
          (Def.getReg() == SP::ICC && Second.isConditionalBranch());
      if (!Cascade)
        return false;
    }
  }
  return true;
}

/// Estimated cycles per iteration of the loop Body when its first instruction
/// is at byte offset Start (modulo 8), in steady state.
unsigned SparcLeon5LoopAlignImpl::iterationCost(const Candidate &C,
                                                unsigned Start) const {
  ArrayRef<MachineInstr *> Body = C.Body;
  // An annulled instruction takes its place in the fetch word, but does not
  // wait for operands or resources and writes nothing.
  auto IsAnnulled = [&](const MachineInstr &MI) {
    return C.Annulled.contains(&MI);
  };
  struct Producer {
    const MachineInstr *MI = nullptr;
    unsigned OpIdx = 0;
    int Cycle = 0;
    bool Late = false;
    bool Held = false;     // Waited for one of its operands.
    bool Cascaded = false; // Late in the same pair as its producer.
  };
  DenseMap<unsigned, Producer> RegState; // Keyed by register unit.
  // Cycle at which each unit of each processor resource becomes free.
  SmallVector<SmallVector<int, 2>, 8> ResFree(
      SchedModel.getMCSchedModel()->getNumProcResourceKinds());
  for (unsigned I = 1, E = ResFree.size(); I != E; ++I)
    ResFree[I].assign(SchedModel.getProcResource(I)->NumUnits, 0);

  auto SchedClass = [&](const MachineInstr &MI) {
    return SchedModel.resolveSchedClass(&MI);
  };
  auto HasSchedClass = [](const MCSchedClassDesc *SC) {
    return SC && SC->isValid();
  };
  auto SingleIssue = [&](const MachineInstr &MI) {
    const MCSchedClassDesc *SC = SchedClass(MI);
    return !HasSchedClass(SC) || SC->BeginGroup || SC->EndGroup ||
           SC->NumMicroOps > 1;
  };

  // Earliest cycle at which MI's operands are available. LateUntil is set to
  // the cycle up to which MI, if issued, executes in the late ALU.
  // ProducerLateUntil is set to the cycle up to which an operand comes from a
  // late-ALU operation or a multiply still in the pipeline.
  auto OperandReady = [&](const MachineInstr &MI, int &LateUntil,
                          int &ProducerLateUntil, bool &AfterHeldLoad) {
    int Ready = 0;
    LateUntil = ProducerLateUntil = 0;
    AfterHeldLoad = false;
    if (IsAnnulled(MI))
      return Ready;
    bool LateCapable = isLateALUOp(MI.getOpcode());
    for (const MachineOperand &MO : MI.all_uses()) {
      if (!isRegisterAccess(MO))
        continue;
      for (MCRegUnit U : TRI->regunits(MO.getReg())) {
        auto It = RegState.find(static_cast<unsigned>(U));
        if (It == RegState.end())
          continue;
        const Producer &P = It->second;
        int Lat = SchedModel.computeOperandLatency(P.MI, P.OpIdx, &MI,
                                                   MO.getOperandNo());
        if (P.Late && !LateCapable && !MI.isBranch()) {
          // A late-ALU result reaches store data after two cycles and other
          // consumers that cannot run late after three. The condition codes
          // reach an add or subtract with carry after two cycles, unless the
          // late operation paired with its producer. Branches resolve late
          // and do not wait.
          bool StoreData = &MO == getStoreData(MI);
          bool Carry = MO.getReg() == SP::ICC && !P.Cascaded;
          Lat = std::max(Lat, StoreData || Carry ? 2 : 3);
        }
        Ready = std::max(Ready, P.Cycle + Lat);
        if (P.Late)
          ProducerLateUntil = std::max(ProducerLateUntil, P.Cycle + 3);
        else if (isIntLoadOrMul(*P.MI) && !P.MI->mayLoad())
          ProducerLateUntil = std::max(ProducerLateUntil, P.Cycle + 2);
        if (LateCapable && P.Late)
          LateUntil = std::max(LateUntil, P.Cycle + 3);
        else if (LateCapable && isIntLoadOrMul(*P.MI) && Lat <= 1) {
          LateUntil = std::max(LateUntil, P.Cycle + 2);
          AfterHeldLoad |= P.Held;
        }
      }
    }
    return Ready;
  };

  auto ProcRes = [&](const MCSchedClassDesc *SC) {
    return make_range(SchedModel.getWriteProcResBegin(SC),
                      SchedModel.getWriteProcResEnd(SC));
  };
  // Earliest cycle at which MI's resources are free. A store keeps the
  // memory port for two cycles, so a load cannot follow it directly.
  auto ResourcesReady = [&](const MachineInstr &MI) {
    int Ready = 0;
    const MCSchedClassDesc *SC = SchedClass(MI);
    if (HasSchedClass(SC) && !IsAnnulled(MI))
      for (const MCWriteProcResEntry &PRE : ProcRes(SC))
        Ready = std::max(Ready, *min_element(ResFree[PRE.ProcResourceIdx]));
    return Ready;
  };
  auto ReserveResources = [&](const MachineInstr &MI, int Cycle) {
    const MCSchedClassDesc *SC = SchedClass(MI);
    if (!HasSchedClass(SC) || IsAnnulled(MI))
      return;
    for (const MCWriteProcResEntry &PRE : ProcRes(SC)) {
      auto &Units = ResFree[PRE.ProcResourceIdx];
      *min_element(Units) = Cycle + std::max<int>(PRE.ReleaseAtCycle, 1);
    }
  };
  // Whether the pair needs more units of a resource than there are.
  auto ResourceConflict = [&](const MachineInstr &A, const MachineInstr &B) {
    SmallVector<unsigned, 8> Need(ResFree.size());
    for (const MachineInstr *MI : {&A, &B}) {
      const MCSchedClassDesc *SC = SchedClass(*MI);
      if (!HasSchedClass(SC))
        return true;
      for (const MCWriteProcResEntry &PRE : ProcRes(SC))
        if (++Need[PRE.ProcResourceIdx] > ResFree[PRE.ProcResourceIdx].size())
          return true;
    }
    return false;
  };
  auto RecordDefs = [&](const MachineInstr &MI, int Cycle, bool Late, bool Held,
                        bool Cascaded = false) {
    if (IsAnnulled(MI))
      return;
    for (const MachineOperand &MO : MI.all_defs())
      if (isRegisterAccess(MO))
        for (MCRegUnit U : TRI->regunits(MO.getReg()))
          RegState[static_cast<unsigned>(U)] = {
              &MI, MO.getOperandNo(), Cycle, Late, Held, Cascaded};
  };

  // Simulate three iterations and measure the last one.
  int Cycle = 0, IterStart = 0;
  for (unsigned Iter = 0; Iter != 3; ++Iter) {
    IterStart = Cycle;
    unsigned Addr = Start;
    for (size_t I = 0, E = Body.size(); I != E;) {
      const MachineInstr &MI = *Body[I];
      int LateUntil = 0, ProducerLateUntil = 0;
      bool AfterHeldLoad = false;
      int Ready = OperandReady(MI, LateUntil, ProducerLateUntil, AfterHeldLoad);
      int Issue = std::max({Cycle, Ready, ResourcesReady(MI)});
      bool Late = Issue < LateUntil;
      bool Held = Ready > Cycle;
      unsigned Count = 1;
      // The two instructions of a fetch word issue together unless they
      // conflict, and then wait for each other: a stall on either holds both.
      // An annulled instruction has no registers or resources that conflict,
      // but an instruction that always issues alone still does so next to it.
      bool PairHasAnnulled =
          I + 1 != E && (IsAnnulled(MI) || IsAnnulled(*Body[I + 1]));
      if (Addr % 8 == 0 && I + 1 != E && !SingleIssue(MI) &&
          !SingleIssue(*Body[I + 1]) &&
          (PairHasAnnulled || !ResourceConflict(MI, *Body[I + 1]))) {
        const MachineInstr &Next = *Body[I + 1];
        // The second instruction sees the first one's results only through
        // the cascades accepted by canPair, so evaluate it beforehand.
        int NextLateUntil = 0, NextProducerLateUntil = 0;
        bool NextAfterHeldLoad = false;
        int NextReady = OperandReady(Next, NextLateUntil, NextProducerLateUntil,
                                     NextAfterHeldLoad);
        int PairIssue = std::max({Issue, NextReady, ResourcesReady(Next)});
        Late = PairIssue < LateUntil;
        // An ALU operation that would run late instead waits until it runs
        // normally when the other instruction of the pair stores its result,
        // and the two then issue together (measured on the GR765).
        const MachineOperand *Data = getStoreData(Next);
        if (Late && !PairHasAnnulled && Data &&
            MI.modifiesRegister(Data->getReg(), TRI) &&
            canPair(MI, false, Next)) {
          PairIssue = std::max(PairIssue, LateUntil);
          Late = false;
        }
        // A condition-code operation does not pair with the branch that
        // reads its condition codes if it takes a late-ALU or multiply
        // result still in the pipeline, or the result of a load in the
        // cycle after it when that load was itself held for an operand (the
        // latter measured on the GR765).
        bool SplitBranch =
            isCCOp(MI.getOpcode()) && Next.isConditionalBranch() &&
            feeds(MI, Next) &&
            (PairIssue < ProducerLateUntil || (Late && AfterHeldLoad));
        if (PairHasAnnulled || (!SplitBranch && canPair(MI, Late, Next))) {
          Issue = PairIssue;
          ReserveResources(MI, Issue);
          ReserveResources(Next, Issue);
          RecordDefs(MI, Issue, Late, Held || NextReady > Cycle);
          // An annulled instruction feeds nothing.
          bool Cascaded =
              !PairHasAnnulled && feeds(MI, Next) && isLatePair(MI, Next);
          RecordDefs(Next, Issue, Issue < NextLateUntil || Cascaded,
                     Held || NextReady > Cycle, Cascaded);
          Count = 2;
        } else {
          Late = Issue < LateUntil;
        }
      }
      if (Count == 1) {
        ReserveResources(MI, Issue);
        RecordDefs(MI, Issue, Late, Held);
      }
      I += Count;
      Addr += 4 * Count;
      Cycle = Issue + 1;
    }
  }
  return Cycle - IterStart;
}

/// Whether the blocks from Top to Bottom, which are all the blocks of an
/// innermost loop, are a loop the pass can estimate and move, and if so its
/// body.
bool SparcLeon5LoopAlignImpl::getCandidate(MachineBasicBlock *Top,
                                           MachineBasicBlock *Bottom,
                                           Candidate &C) const {
  auto Skip = [&](const char *Reason) {
    LLVM_DEBUG(dbgs() << Top->getParent()->getName() << " loop at "
                      << printMBBReference(*Top) << ": skipped, " << Reason
                      << "\n");
    return false;
  };
  if (Top->isEntryBlock())
    return Skip("starts at the entry block");

  // The backward branch at the end, with a filled delay slot.
  MachineInstr *Branch = nullptr;
  for (MachineInstr &MI : Bottom->terminators())
    if (MI.isBranch() && !MI.isIndirectBranch() && MI.isBundledWithSucc() &&
        MI.getOperand(0).isMBB() && MI.getOperand(0).getMBB() == Top) {
      Branch = &MI;
      break;
    }
  if (!Branch)
    return Skip("no backward branch with a filled delay slot at the end");

  C.Top = Top;
  C.Bottom = Bottom;
  C.Body.clear();
  C.Annulled.clear();
  for (auto BB = Top->getIterator();; ++BB) {
    for (MachineInstr &MI : BB->instrs()) {
      if (MI.isMetaInstruction() || MI.getOpcode() == TargetOpcode::BUNDLE)
        continue;
      if (MI.isBundledWithPred() && !C.Body.empty() &&
          isAnnulledBranch(C.Body.back()->getOpcode()))
        C.Annulled.insert(&MI);
      // Calls and returns dominate the cost of a loop, and the estimate
      // assumes four-byte instructions.
      if (MI.isCall() || MI.isReturn())
        return Skip("contains a call or return");
      if (instSize(MI) != 4)
        return Skip("contains an instruction that is not four bytes");
      C.Body.push_back(&MI);
      if (&MI == Branch)
        break;
    }
    // The estimate assumes that the blocks follow each other without padding.
    if (&*BB != Top && BB->getAlignment() > Align(4))
      return Skip("contains an aligned block");
    if (&*BB == Bottom)
      break;
    // An iteration is taken to be the straight-line code from the first block
    // to the backward branch, so every block has to go on to the next one.
    // Conditional branches out of the loop or forward in it are allowed.
    MachineBasicBlock::iterator Last = BB->getLastNonDebugInstr();
    if (Last != BB->end() && Last->isBarrier())
      return Skip("a block does not fall through to the next one");
  }
  // The delay slot of the backward branch executes, since the branch is
  // taken.
  C.Body.push_back(&*std::next(Branch->getIterator()));
  return C.Body.size() >= 3;
}

/// Put the loop C at offset WantOffset (0 or 4) in a fetch word, which saves
/// Saved cycles per iteration over the other offset. This aligns a block
/// between RegionBegin and the loop to eight bytes, so that the assembler pads
/// there if needed. The block has to have code of the right size between it and
/// the loop. The nearest such block that is not reached by falling through is
/// preferred, since padding there never executes. Otherwise it is the block
/// where padding executes least often, if that costs fewer cycles than the
/// loop saves.
bool SparcLeon5LoopAlignImpl::alignBlockBefore(
    MachineFunction &MF, const Candidate &C,
    MachineFunction::iterator RegionBegin, unsigned WantOffset,
    unsigned Saved) {
  // The saving applies to the iterations that reach the last block, not to
  // those that leave the loop early.
  uint64_t Gain =
      SaturatingMultiply(MBFI->getBlockFreq(C.Bottom).getFrequency(),
                         static_cast<uint64_t>(Saved));
  // The best block to align and how often padding there executes.
  MachineBasicBlock *BestMBB = nullptr;
  uint64_t BestCost = Gain;

  uint64_t Size = 0; // Bytes from the block to the loop.
  for (MachineFunction::iterator MBB = C.Top->getIterator();; --MBB) {
    bool RightSize = Size % 8 == WantOffset;
    // An aligned block already fixes the offset of the loop.
    if (MBB->getAlignment() >= Align(8)) {
      if (RightSize) {
        LLVM_DEBUG(dbgs() << "  already at that offset by the alignment of "
                          << printMBBReference(*MBB) << "\n");
        return false;
      }
      break;
    }
    // The padding executes when the previous block falls through.
    MachineBasicBlock *Prev = MBB == MF.begin() ? nullptr : &*std::prev(MBB);
    uint64_t Cost = 0;
    if (Prev && Prev->isSuccessor(&*MBB)) {
      MachineBasicBlock::iterator Last = Prev->getLastNonDebugInstr();
      if (Last == Prev->end() || !Last->isBarrier())
        Cost = (MBFI->getBlockFreq(Prev) *
                MBFI->getMBPI()->getEdgeProbability(Prev, &*MBB))
                   .getFrequency();
    }
    if (RightSize && Cost < BestCost) {
      BestMBB = &*MBB;
      BestCost = Cost;
      if (!Cost)
        break;
    }
    if (!Prev || MBB == RegionBegin)
      break;
    for (const MachineInstr &MI : Prev->instrs())
      if (!MI.isMetaInstruction() && MI.getOpcode() != TargetOpcode::BUNDLE)
        Size += instSize(MI);
  }

  if (!BestMBB) {
    LLVM_DEBUG(dbgs() << "  not aligned, no block where padding costs less "
                         "than it saves\n");
    return false;
  }
  LLVM_DEBUG(dbgs() << "  aligned " << printMBBReference(*BestMBB)
                    << (BestCost ? "" : ", padding never executed") << "\n");
  BestMBB->setAlignment(Align(8));
  return true;
}

/// Estimate the loop C at both offsets in a fetch word and, if one is cheaper,
/// align a block before the loop so that it gets that offset.
bool SparcLeon5LoopAlignImpl::chooseLoopOffset(
    MachineFunction &MF, const Candidate &C,
    MachineFunction::iterator RegionBegin) {
  unsigned At0 = iterationCost(C, 0);
  unsigned At4 = iterationCost(C, 4);
  LLVM_DEBUG(dbgs() << MF.getName() << " loop at " << printMBBReference(*C.Top)
                    << ": " << At0 << " cycles at offset 0, " << At4
                    << " at offset 4\n");
  if (At0 == At4 || !alignBlockBefore(MF, C, RegionBegin, At0 < At4 ? 0 : 4,
                                      At0 < At4 ? At4 - At0 : At0 - At4))
    return false;
  ++NumAligned;
  return true;
}

/// Whether the pass applies to MF.
static bool shouldAlignLoops(const MachineFunction &MF) {
  const SparcSubtarget &ST = MF.getSubtarget<SparcSubtarget>();
  // The pairing rules are those of LEON5, and the cost estimate needs the
  // latencies and resources of its scheduling model.
  if (!ST.useLeon5LoopAlign() || !ST.getSchedModel().hasInstrSchedModel())
    return false;
  // The padding adds code.
  if (MF.getFunction().hasOptSize())
    return false;
  // The LEON errata workarounds have already run and depend on which
  // instructions follow each other. The TN0011 workaround aligns instructions
  // when they are printed, which changes their addresses.
  if (ST.hasLeonErrataWorkaround())
    return false;
  // Inline assembly sizes are only estimates, and basic block sections and
  // function splitting move blocks after this pass.
  const TargetMachine &TM = MF.getTarget();
  if (MF.hasInlineAsm() || TM.getBBSectionsType() != BasicBlockSection::None ||
      TM.Options.FunctionSplitting == FunctionSplittingMode::All)
    return false;
  return true;
}

bool SparcLeon5LoopAlignImpl::run(
    MachineFunction &MF, MachineLoopInfo &LI,
    function_ref<MachineBlockFrequencyInfo &()> GetBFI) {
  if (LI.empty())
    return false;
  const SparcSubtarget &ST = MF.getSubtarget<SparcSubtarget>();
  TII = ST.getInstrInfo();
  TRI = ST.getRegisterInfo();
  SchedModel.init(&ST);

  // Collect the innermost loops that are laid out as one run of blocks, in
  // layout order. Block placement may rotate a loop, so its first block need
  // not be the header.
  SmallVector<Candidate, 4> Candidates;
  for (MachineFunction::iterator BB = MF.begin(), E = MF.end(); BB != E;) {
    MachineLoop *L = LI.getLoopFor(&*BB);
    MachineFunction::iterator Top = BB;
    unsigned NumBlocks = 0;
    for (; BB != E && LI.getLoopFor(&*BB) == L; ++BB)
      ++NumBlocks;
    Candidate C;
    if (L && L->isInnermost() && NumBlocks == L->getNumBlocks() &&
        getCandidate(&*Top, &*std::prev(BB), C))
      Candidates.push_back(std::move(C));
  }
  if (Candidates.empty())
    return false;

  // Branch relaxation has already run, so only align when no branch can get
  // out of range. The function alignment and each loop add at most four
  // bytes.
  uint64_t FunctionSize = 4 * (Candidates.size() + 1);
  for (const MachineBasicBlock &MBB : MF) {
    FunctionSize += MBB.getAlignment().value();
    for (const MachineInstr &MI : MBB.instrs())
      FunctionSize += TII->getInstSizeInBytes(MI);
  }
  FunctionSize = alignTo(FunctionSize, 4);
  for (const MachineBasicBlock &MBB : MF)
    for (const MachineInstr &MI : MBB.terminators())
      if (MI.isBranch() && !MI.isIndirectBranch() && MI.getOperand(0).isMBB() &&
          !TII->isBranchOffsetInRange(MI.getOpcode(), FunctionSize))
        return false;

  // The alignment for a loop goes after the previous loop, so that its
  // padding does not move a loop that has already been handled.
  MBFI = &GetBFI();
  bool Changed = false;
  MachineFunction::iterator RegionBegin = MF.begin();
  for (const Candidate &C : Candidates) {
    Changed |= chooseLoopOffset(MF, C, RegionBegin);
    RegionBegin = std::next(C.Bottom->getIterator());
  }
  // A function is aligned at least as much as its blocks.
  if (Changed)
    MF.ensureAlignment(Align(8));
  return Changed;
}

bool SparcLeon5LoopAlignLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()) || !shouldAlignLoops(MF))
    return false;
  // Compute the analyses here, so that functions the pass does not apply to
  // do not pay for them, and the block frequencies only when there is a loop
  // to align.
  MachineDominatorTree MDT(MF);
  MachineLoopInfo MLI(MDT);
  MachineCycleInfo MCI;
  MachineBranchProbabilityInfo MBPI;
  std::optional<MachineBlockFrequencyInfo> MBFI;
  return SparcLeon5LoopAlignImpl().run(MF, MLI,
                                       [&]() -> MachineBlockFrequencyInfo & {
                                         MCI.compute(MF);
                                         return MBFI.emplace(MF, MBPI, MCI);
                                       });
}

PreservedAnalyses
SparcLeon5LoopAlignPass::run(MachineFunction &MF,
                             MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  if (!shouldAlignLoops(MF))
    return PreservedAnalyses::all();
  // The block frequencies are only computed when there is a loop to align.
  auto GetBFI = [&]() -> MachineBlockFrequencyInfo & {
    return MFAM.getResult<MachineBlockFrequencyAnalysis>(MF);
  };
  if (!SparcLeon5LoopAlignImpl().run(
          MF, MFAM.getResult<MachineLoopAnalysis>(MF), GetBFI))
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
