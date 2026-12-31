//===- MipsDelaySlotFiller.cpp - Mips Delay Slot Filler -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Simple pass to fill delay slots with useful instructions.
//
//===----------------------------------------------------------------------===//

#include "Mips.h"
#include "MipsInstrInfo.h"
#include "MipsSubtarget.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineBranchProbabilityInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineOperand.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/PseudoSourceValue.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include <cassert>
#include <iterator>
#include <memory>
#include <utility>

using namespace llvm;

#define DEBUG_TYPE "mips-delay-slot-filler"

STATISTIC(FilledSlots, "Number of delay slots filled");
STATISTIC(UsefulSlots, "Number of delay slots filled with instructions that"
                       " are not NOP.");
STATISTIC(R5900ShortLoopNops, "Number of delay slots left as NOP for R5900 "
                              "short loop fix");

namespace {

  using Iter = MachineBasicBlock::iterator;
  using ReverseIter = MachineBasicBlock::reverse_iterator;
  using BB2BrMap = SmallDenseMap<MachineBasicBlock *, MachineInstr *, 2>;

  // Holds information about one branch instruction
  // This is used by the MIPS1 target to easily find all paths of a branch to
  // then check the first instruction for possible load delay hazards
  class BranchInformation {
  private:
    // The pointer to the actual branch instruction
    const MachineInstr *BranchInstr = nullptr;
    // The pointer to the instruction after the branch (= the `else` case)
    const MachineInstr *ElseBranchInstr = nullptr;

    // Check if `Adr` is a pseudo instruction and if so, then treat it as non
    // existing
    static const MachineInstr *filterPseudoInstr(const MachineInstr *Adr) {
      if (Adr && !Adr->isPseudo()) {
        return Adr;
      }
      return nullptr;
    }

  public:
    // Creates a new `BranchInformation` from the branch candidate `CurrentSlot`
    // together with the end (`MBBEnd`) of the current MBB and the first
    // instruction of the next MBB `NextMBBInstr`
    BranchInformation(MachineInstrBundleIterator<MachineInstr> CurrentSlot,
                      MachineInstrBundleIterator<MachineInstr> MBBEnd,
                      const MachineInstr *NextMBBInstr)
        : BranchInstr(
              CurrentSlot->isBranch()
                  ? BranchInformation::filterPseudoInstr(&(*CurrentSlot))
                  : nullptr),
          ElseBranchInstr(
              (++CurrentSlot) == MBBEnd
                  ? BranchInformation::filterPseudoInstr(NextMBBInstr)
                  : BranchInformation::filterPseudoInstr(&(*CurrentSlot))) {}

    // Checks if we have a branch
    constexpr bool hasBranchInstr() const { return this->BranchInstr; }

    // Checks if we have an else branch
    constexpr bool hasBranchElseInstr() const { return this->ElseBranchInstr; }

    // Checks if we have an indirect branch
    constexpr bool isIndirectBranch() const {
      if (this->BranchInstr) {
        return this->BranchInstr->isIndirectBranch();
      }
      return false;
    }

    // Checks if we have an unconditional branch
    constexpr bool isUnconditionalBranch() const {
      if (this->BranchInstr) {
        return this->BranchInstr->isUnconditionalBranch();
      }
      return false;
    }

    // Accesses the branch instruction
    const MachineInstr *getBranchInstr() const { return this->BranchInstr; }

    // Accesses the instruction after the branch
    const MachineInstr *getBranchElseInstr() const {
      return this->ElseBranchInstr;
    }

    // Gets the target of the branch
    const MachineBasicBlock *getBranchTarget() const {
      if (this->isIndirectBranch() || !this->hasBranchInstr()) {
        // Indirect branch has no known target
        return nullptr;
      }

      for (const MachineOperand &MO : this->BranchInstr->operands()) {
        if (MO.isMBB()) {
          return MO.getMBB();
        }
      }
      return nullptr;
    }
  };

  class RegDefsUses {
  public:
    RegDefsUses(const TargetRegisterInfo &TRI);

    void init(const MachineInstr &MI);

    /// This function sets all caller-saved registers in Defs.
    void setCallerSaved(const MachineInstr &MI);

    /// This function sets all unallocatable registers in Defs.
    void setUnallocatableRegs(const MachineFunction &MF);

    /// Set bits in Uses corresponding to MBB's live-out registers except for
    /// the registers that are live-in to SuccBB.
    void addLiveOut(const MachineBasicBlock &MBB,
                    const MachineBasicBlock &SuccBB);

    bool update(const MachineInstr &MI, unsigned Begin, unsigned End);

  private:
    bool checkRegDefsUses(BitVector &NewDefs, BitVector &NewUses, unsigned Reg,
                          bool IsDef) const;

    /// Returns true if Reg or its alias is in RegSet.
    bool isRegInSet(const BitVector &RegSet, unsigned Reg) const;

    const TargetRegisterInfo &TRI;
    BitVector Defs, Uses;
  };

  /// Base class for inspecting loads and stores.
  class InspectMemInstr {
  public:
    InspectMemInstr(bool ForbidMemInstr_) : ForbidMemInstr(ForbidMemInstr_) {}
    virtual ~InspectMemInstr() = default;

    /// Return true if MI cannot be moved to delay slot.
    bool hasHazard(const MachineInstr &MI);

  protected:
    /// Flags indicating whether loads or stores have been seen.
    bool OrigSeenLoad = false;
    bool OrigSeenStore = false;
    bool SeenLoad = false;
    bool SeenStore = false;

    /// Memory instructions are not allowed to move to delay slot if this flag
    /// is true.
    bool ForbidMemInstr;

  private:
    virtual bool hasHazard_(const MachineInstr &MI) = 0;
  };

  /// This subclass rejects any memory instructions.
  class NoMemInstr : public InspectMemInstr {
  public:
    NoMemInstr() : InspectMemInstr(true) {}

  private:
    bool hasHazard_(const MachineInstr &MI) override { return true; }
  };

  /// This subclass accepts loads from stacks and constant loads.
  class LoadFromStackOrConst : public InspectMemInstr {
  public:
    LoadFromStackOrConst() : InspectMemInstr(false) {}

  private:
    bool hasHazard_(const MachineInstr &MI) override;
  };

  /// This subclass uses memory dependence information to determine whether a
  /// memory instruction can be moved to a delay slot.
  class MemDefsUses : public InspectMemInstr {
  public:
    explicit MemDefsUses(const MachineFrameInfo *MFI);

  private:
    using ValueType = PointerUnion<const Value *, const PseudoSourceValue *>;

    bool hasHazard_(const MachineInstr &MI) override;

    /// Update Defs and Uses. Return true if there exist dependences that
    /// disqualify the delay slot candidate between V and values in Uses and
    /// Defs.
    bool updateDefsUses(ValueType V, bool MayStore);

    /// Get the list of underlying objects of MI's memory operand.
    bool getUnderlyingObjects(const MachineInstr &MI,
                              SmallVectorImpl<ValueType> &Objects) const;

    const MachineFrameInfo *MFI;
    SmallPtrSet<ValueType, 4> Uses, Defs;

    /// Flags indicating whether loads or stores with no underlying objects have
    /// been seen.
    bool SeenNoObjLoad = false;
    bool SeenNoObjStore = false;
  };

  class MipsDelaySlotFillerLegacy : public MachineFunctionPass {
  public:
    MipsDelaySlotFillerLegacy() : MachineFunctionPass(ID) {}

    StringRef getPassName() const override { return "Mips Delay Slot Filler"; }

    bool runOnMachineFunction(MachineFunction &F) override;

    MachineFunctionProperties getRequiredProperties() const override {
      return MachineFunctionProperties().setNoVRegs();
    }

    void getAnalysisUsage(AnalysisUsage &AU) const override {
      AU.addRequired<MachineBranchProbabilityInfoWrapperPass>();
      AU.setPreservesCFG();
      MachineFunctionPass::getAnalysisUsage(AU);
    }

    static char ID;
  };

} // end anonymous namespace

char MipsDelaySlotFillerLegacy::ID = 0;

static bool hasUnoccupiedSlot(const MachineInstr *MI) {
  return MI->hasDelaySlot() && !MI->isBundledWithSucc();
}

/// A lower bound on the number of instructions an inline asm statement
/// assembles to. Labels, directives, assignments, comments and empty
/// statements emit no instructions, and a macro may expand to more than one,
/// so count only the statements that start with a mnemonic, once each.
static unsigned countInlineAsmInstrs(const MachineInstr &MI) {
  const MCAsmInfo &MAI = MI.getMF()->getTarget().getMCAsmInfo();
  StringRef Str = MI.getOperand(InlineAsm::MIOp_AsmString).getSymbolName();
  StringRef Sep = MAI.getSeparatorString();
  StringRef Comment = MAI.getCommentString();
  unsigned Count = 0;
  SmallVector<StringRef, 16> Lines;
  Str.split(Lines, '\n');
  for (StringRef Line : Lines) {
    Line = Line.take_front(Line.find(Comment));
    SmallVector<StringRef, 4> Stmts;
    Line.split(Stmts, Sep);
    for (StringRef Stmt : Stmts) {
      Stmt = Stmt.trim();
      // Skip the labels in front of an instruction.
      while (true) {
        size_t Colon = Stmt.find(':');
        if (Colon == StringRef::npos || Colon == 0 ||
            !all_of(Stmt.take_front(Colon), [](char C) {
              return isAlnum(C) || C == '_' || C == '.' || C == '$';
            }))
          break;
        Stmt = Stmt.drop_front(Colon + 1).ltrim();
      }
      if (!Stmt.empty() && isAlpha(Stmt.front()) && !Stmt.contains('='))
        ++Count;
    }
  }
  return Count;
}

/// Check if a branch is a short backward loop that triggers the R5900 erratum.
/// Quote from binutils-gdb/gas/config/tc-mips.c:
///
/// On the R5900 short loops need to be fixed by inserting a NOP in the
/// branch delay slot.
///
/// The short loop bug under certain conditions causes loops to execute
/// only once or twice.  We must ensure that the assembler never
/// generates loops that satisfy all of the following conditions:
///
/// - a loop consists of less than or equal to six instructions
///   (including the branch delay slot);
/// - a loop contains only one conditional branch instruction at the end
///   of the loop;
/// - a loop does not contain any other branch or jump instructions;
/// - a branch delay slot of the loop is not NOP (EE 2.9 or later).
///
/// We need to do this because of a hardware bug in the R5900 chip.
static bool isR5900ShortLoopBranch(const MachineInstr *MI,
                                   const MachineBasicBlock &MBB) {
  // Must be a conditional branch (not jump or indirect branch)
  if (!MI->isBranch() || MI->isIndirectBranch())
    return false;

  // Check if this is a conditional branch by looking for an MBB operand
  const MachineBasicBlock *TargetMBB = nullptr;
  for (const MachineOperand &MO : MI->operands()) {
    if (MO.isMBB()) {
      TargetMBB = MO.getMBB();
      break;
    }
  }

  if (!TargetMBB)
    return false;

  // Count the instructions from the branch target to the branch. Like GNU as,
  // which only looks at the distance back to the target, the loop can span
  // several blocks that fall through into each other.
  // Add 1 for the branch itself, +1 for delay slot = InstrCount + 2
  // Erratum triggers when total <= 6, so InstrCount + 2 <= 6 => InstrCount <= 4
  // But we're conservative: if InstrCount <= 5 (total <= 7), skip filling
  // to match the exact condition from r5900check: offset -5 to -1 (2-6 instrs)
  unsigned InstrCount = 0;
  MachineFunction::const_iterator BB = MBB.getIterator();
  MachineBasicBlock::const_iterator End(MI);
  while (true) {
    for (const MachineInstr &Instr : make_range(BB->begin(), End)) {
      // Skip debug and pseudo instructions
      if (Instr.isDebugInstr() || Instr.isTransient())
        continue;

      // If there's another branch in the loop, the erratum doesn't apply
      if (Instr.isBranch() || Instr.isCall() || Instr.hasDelaySlot())
        return false;

      // An inline asm statement can emit any number of instructions, including
      // none. Counting more than it emits could miss a short loop.
      InstrCount += Instr.isInlineAsm() ? countInlineAsmInstrs(Instr) : 1;
      if (InstrCount > 5)
        return false;
    }

    if (&*BB == TargetMBB)
      return true;

    // Not a backward branch.
    if (BB == MBB.getParent()->begin())
      return false;
    End = (--BB)->end();
  }
}

INITIALIZE_PASS(MipsDelaySlotFillerLegacy, DEBUG_TYPE,
                "Fill delay slot for MIPS", false, false)

/// This function inserts clones of Filler into predecessor blocks.
static void insertDelayFiller(Iter Filler, const BB2BrMap &BrMap) {
  MachineFunction *MF = Filler->getParent()->getParent();

  for (const auto &I : BrMap) {
    if (I.second) {
      MIBundleBuilder(I.second).append(MF->CloneMachineInstr(&*Filler));
      ++UsefulSlots;
    } else {
      I.first->push_back(MF->CloneMachineInstr(&*Filler));
    }
  }
}

/// This function adds registers Filler defines to MBB's live-in register list.
static void addLiveInRegs(Iter Filler, MachineBasicBlock &MBB) {
  for (const MachineOperand &MO : Filler->operands()) {
    unsigned R;

    if (!MO.isReg() || !MO.isDef() || !(R = MO.getReg()))
      continue;

#ifndef NDEBUG
    const MachineFunction &MF = *MBB.getParent();
    assert(MF.getSubtarget().getRegisterInfo()->getAllocatableSet(MF).test(R) &&
           "Shouldn't move an instruction with unallocatable registers across "
           "basic block boundaries.");
#endif

    if (!MBB.isLiveIn(R))
      MBB.addLiveIn(R);
  }
}

RegDefsUses::RegDefsUses(const TargetRegisterInfo &TRI)
    : TRI(TRI), Defs(TRI.getNumRegs(), false), Uses(TRI.getNumRegs(), false) {}

void RegDefsUses::init(const MachineInstr &MI) {
  // Add all register operands which are explicit and non-variadic.
  update(MI, 0, MI.getDesc().getNumOperands());

  // If MI is a call, add RA to Defs to prevent users of RA from going into
  // delay slot.
  if (MI.isCall())
    Defs.set(Mips::RA);

  // Add all implicit register operands of branch instructions except
  // register AT.
  if (MI.isBranch()) {
    update(MI, MI.getDesc().getNumOperands(), MI.getNumOperands());
    Defs.reset(Mips::R1);
  }
}

void RegDefsUses::setCallerSaved(const MachineInstr &MI) {
  assert(MI.isCall());

  // Add RA/RA_64 to Defs to prevent users of RA/RA_64 from going into
  // the delay slot. The reason is that RA/RA_64 must not be changed
  // in the delay slot so that the callee can return to the caller.
  if (MI.definesRegister(Mips::RA, /*TRI=*/nullptr) ||
      MI.definesRegister(Mips::RA_64, /*TRI=*/nullptr)) {
    Defs.set(Mips::RA);
    Defs.set(Mips::RA_64);
  }

  // If MI is a call, add all caller-saved registers to Defs.
  BitVector CallerSavedRegs(TRI.getNumRegs(), true);

  CallerSavedRegs.reset(Mips::R0);
  CallerSavedRegs.reset(Mips::R0_64);

  for (const MCPhysReg *R = TRI.getCalleeSavedRegs(MI.getParent()->getParent());
       *R; ++R)
    for (MCRegAliasIterator AI(*R, &TRI, true); AI.isValid(); ++AI)
      CallerSavedRegs.reset(*AI);

  Defs |= CallerSavedRegs;
}

void RegDefsUses::setUnallocatableRegs(const MachineFunction &MF) {
  BitVector AllocSet = TRI.getAllocatableSet(MF);

  for (unsigned R : AllocSet.set_bits())
    for (MCRegAliasIterator AI(R, &TRI, false); AI.isValid(); ++AI)
      AllocSet.set(*AI);

  AllocSet.set(Mips::R0);
  AllocSet.set(Mips::R0_64);

  Defs |= AllocSet.flip();
}

void RegDefsUses::addLiveOut(const MachineBasicBlock &MBB,
                             const MachineBasicBlock &SuccBB) {
  for (const MachineBasicBlock *S : MBB.successors())
    if (S != &SuccBB)
      for (const auto &LI : S->liveins())
        Uses.set(LI.PhysReg.id());
}

bool RegDefsUses::update(const MachineInstr &MI, unsigned Begin, unsigned End) {
  BitVector NewDefs(TRI.getNumRegs()), NewUses(TRI.getNumRegs());
  bool HasHazard = false;

  for (unsigned I = Begin; I != End; ++I) {
    const MachineOperand &MO = MI.getOperand(I);

    if (MO.isReg() && MO.getReg()) {
      if (checkRegDefsUses(NewDefs, NewUses, MO.getReg(), MO.isDef())) {
        LLVM_DEBUG(dbgs() << DEBUG_TYPE ": found register hazard for operand "
                          << I << ": ";
                   MO.dump());
        HasHazard = true;
      }
    }
  }

  Defs |= NewDefs;
  Uses |= NewUses;

  return HasHazard;
}

bool RegDefsUses::checkRegDefsUses(BitVector &NewDefs, BitVector &NewUses,
                                   unsigned Reg, bool IsDef) const {
  if (IsDef) {
    NewDefs.set(Reg);
    // check whether Reg has already been defined or used.
    return (isRegInSet(Defs, Reg) || isRegInSet(Uses, Reg));
  }

  NewUses.set(Reg);
  // check whether Reg has already been defined.
  return isRegInSet(Defs, Reg);
}

bool RegDefsUses::isRegInSet(const BitVector &RegSet, unsigned Reg) const {
  // Check Reg and all aliased Registers.
  for (MCRegAliasIterator AI(Reg, &TRI, true); AI.isValid(); ++AI)
    if (RegSet.test(*AI))
      return true;
  return false;
}

bool InspectMemInstr::hasHazard(const MachineInstr &MI) {
  if (!MI.mayStore() && !MI.mayLoad())
    return false;

  if (ForbidMemInstr)
    return true;

  OrigSeenLoad = SeenLoad;
  OrigSeenStore = SeenStore;
  SeenLoad |= MI.mayLoad();
  SeenStore |= MI.mayStore();

  // If MI is an ordered or volatile memory reference, disallow moving
  // subsequent loads and stores to delay slot.
  if (MI.hasOrderedMemoryRef() && (OrigSeenLoad || OrigSeenStore)) {
    ForbidMemInstr = true;
    return true;
  }

  return hasHazard_(MI);
}

bool LoadFromStackOrConst::hasHazard_(const MachineInstr &MI) {
  if (MI.mayStore())
    return true;

  if (!MI.hasOneMemOperand() || !(*MI.memoperands_begin())->getPseudoValue())
    return true;

  if (const PseudoSourceValue *PSV =
      (*MI.memoperands_begin())->getPseudoValue()) {
    if (isa<FixedStackPseudoSourceValue>(PSV))
      return false;
    return !PSV->isConstant(nullptr) && !PSV->isStack();
  }

  return true;
}

MemDefsUses::MemDefsUses(const MachineFrameInfo *MFI_)
    : InspectMemInstr(false), MFI(MFI_) {}

bool MemDefsUses::hasHazard_(const MachineInstr &MI) {
  bool HasHazard = false;

  // Check underlying object list.
  SmallVector<ValueType, 4> Objs;
  if (getUnderlyingObjects(MI, Objs)) {
    for (ValueType VT : Objs)
      HasHazard |= updateDefsUses(VT, MI.mayStore());
    return HasHazard;
  }

  // No underlying objects found.
  HasHazard = MI.mayStore() && (OrigSeenLoad || OrigSeenStore);
  HasHazard |= MI.mayLoad() && OrigSeenStore;

  SeenNoObjLoad |= MI.mayLoad();
  SeenNoObjStore |= MI.mayStore();

  return HasHazard;
}

bool MemDefsUses::updateDefsUses(ValueType V, bool MayStore) {
  if (MayStore)
    return !Defs.insert(V).second || Uses.count(V) || SeenNoObjStore ||
           SeenNoObjLoad;

  Uses.insert(V);
  return Defs.count(V) || SeenNoObjStore;
}

bool MemDefsUses::
getUnderlyingObjects(const MachineInstr &MI,
                     SmallVectorImpl<ValueType> &Objects) const {
  if (!MI.hasOneMemOperand())
    return false;

  auto & MMO = **MI.memoperands_begin();

  if (const PseudoSourceValue *PSV = MMO.getPseudoValue()) {
    if (PSV->isAliased(MFI))
      return false;
    Objects.push_back(PSV);
    return true;
  }

  if (const Value *V = MMO.getValue()) {
    SmallVector<const Value *, 4> Objs;
    ::getUnderlyingObjects(V, Objs);

    for (const Value *UValue : Objs) {
      if (!isIdentifiedObject(V))
        return false;

      Objects.push_back(UValue);
    }
    return true;
  }

  return false;
}

// Replace Branch with the compact branch instruction.
static Iter replaceWithCompactBranch(MachineBasicBlock &MBB, Iter Branch,
                                     const DebugLoc &DL) {
  const MipsSubtarget &STI = MBB.getParent()->getSubtarget<MipsSubtarget>();
  const MipsInstrInfo *TII = STI.getInstrInfo();

  unsigned NewOpcode = TII->getEquivalentCompactForm(Branch);
  Branch = TII->genInstrWithNewOpc(NewOpcode, Branch);

  auto *ToErase = cast<MachineInstr>(&*std::next(Branch));
  // Update call info for the Branch.
  if (ToErase->shouldUpdateAdditionalCallInfo())
    ToErase->getMF()->moveAdditionalCallInfo(ToErase,
                                             cast<MachineInstr>(&*Branch));
  ToErase->eraseFromParent();
  return Branch;
}

// For given opcode returns opcode of corresponding instruction with short
// delay slot.
// For the pseudo TAILCALL*_MM instructions return the short delay slot
// form. Unfortunately, TAILCALL<->b16 is denied as b16 has a limited range
// that is too short to make use of for tail calls.
static int getEquivalentCallShort(int Opcode) {
  switch (Opcode) {
  case Mips::BGEZAL:
    return Mips::BGEZALS_MM;
  case Mips::BLTZAL:
    return Mips::BLTZALS_MM;
  case Mips::JAL:
  case Mips::JAL_MM:
    return Mips::JALS_MM;
  case Mips::JALR:
    return Mips::JALRS_MM;
  case Mips::JALR16_MM:
    return Mips::JALRS16_MM;
  case Mips::TAILCALL_MM:
    llvm_unreachable("Attempting to shorten the TAILCALL_MM pseudo!");
  case Mips::TAILCALLREG:
    return Mips::JR16_MM;
  default:
    llvm_unreachable("Unexpected call instruction for microMIPS.");
  }
}

static bool terminateSearch(const MachineInstr &Candidate) {
  return (Candidate.isTerminator() || Candidate.isCall() ||
          Candidate.isPosition() || Candidate.isInlineAsm() ||
          Candidate.hasUnmodeledSideEffects());
}

/// Return the first instruction of MBB that emits code, or null if there is
/// none. Instructions that emit no code, such as debug instructions or the
/// MEMBARRIER of a fence on MIPS I, do not separate a delay slot from it.
static const MachineInstr *getFirstRealInstr(const MachineBasicBlock &MBB) {
  auto I = llvm::find_if_not(
      MBB.instrs(), [](const MachineInstr &MI) { return MI.isTransient(); });
  return I == MBB.instr_end() ? nullptr : &*I;
}

/// Returns true if putting the candidate in the delay slot could let the
/// branch target, or the instruction after the slot, read its result too
/// early, or if those cannot be determined.
static bool delayExposesHazard(
    const BranchInformation &BranchInfo, const MachineInstr &Candidate,
    function_ref<bool(const MachineInstr &, const MachineInstr &)> IsSafe) {
  // With no branch, or a branch whose target we cannot see, we do not know
  // which instruction executes next. Assume the worst.
  if (!BranchInfo.hasBranchInstr() || BranchInfo.isIndirectBranch())
    return true;

  // Look at the first real instruction of the target.
  const MachineBasicBlock *TargetMBB = BranchInfo.getBranchTarget();
  if (!TargetMBB)
    return true;
  const MachineInstr *TargetMI = getFirstRealInstr(*TargetMBB);
  if (!TargetMI)
    return true;

  bool Exposed = !IsSafe(*TargetMI, Candidate);

  // A conditional branch also falls through, so the instruction after the
  // delay slot can be the one that reads the result.
  if (!BranchInfo.isUnconditionalBranch()) {
    if (!BranchInfo.hasBranchElseInstr())
      return true;
    Exposed |= !IsSafe(*BranchInfo.getBranchElseInstr(), Candidate);
  }

  return Exposed;
}

/// This function checks if it is valid to move Candidate to the delay slot
/// and returns true if it isn't. It also updates memory and register
/// dependence information.
static bool delayHasHazard(const MipsSubtarget &STI,
                           const MachineInstr &Candidate,
                           const BranchInformation &BranchInfo,
                           RegDefsUses &RegDU, InspectMemInstr &IM) {
  assert(!Candidate.isKill() &&
         "KILL instructions should have been eliminated at this point.");

  bool HasHazard = Candidate.isImplicitDef();

  HasHazard |= IM.hasHazard(Candidate);
  HasHazard |= RegDU.update(Candidate, 0, Candidate.getNumOperands());

  if (!HasHazard) {
    const MipsInstrInfo *TII = STI.getInstrInfo();

    // MIPS-I has no load-use interlock: the instruction executed after a load
    // must not read the loaded register.
    if (STI.hasMips1() && !STI.hasMips2() && TII->HasLoadDelaySlot(Candidate))
      return delayExposesHazard(
          BranchInfo, Candidate,
          [TII](const MachineInstr &InShadow, const MachineInstr &Cand) {
            return TII->SafeInLoadDelaySlot(InShadow, Cand);
          });

    // MIPS-I through MIPS-III have the same problem when a value is moved
    // out of the floating point unit:
    if (!STI.hasMips32() && !STI.hasMips4() && TII->HasFPUDelaySlot(Candidate))
      return delayExposesHazard(
          BranchInfo, Candidate,
          [TII](const MachineInstr &InShadow, const MachineInstr &Cand) {
            return TII->SafeInFPUDelaySlot(InShadow, Cand);
          });
  }

  return HasHazard;
}

/// This function searches range [Begin, End) for an instruction that can be
/// moved to the delay slot. Returns true on success.
template <typename IterTy>
static bool searchRange(MachineBasicBlock &MBB, IterTy Begin, IterTy End,
                        const BranchInformation &BranchInfo, RegDefsUses &RegDU,
                        InspectMemInstr &IM, Iter Slot, IterTy &Filler) {
  for (IterTy I = Begin; I != End;) {
    IterTy CurrI = I;
    ++I;
    LLVM_DEBUG(dbgs() << DEBUG_TYPE ": checking instruction: "; CurrI->dump());

    if (terminateSearch(*CurrI)) {
      LLVM_DEBUG(dbgs() << DEBUG_TYPE ": should terminate search: ";
                 CurrI->dump());
      break;
    }
    // Skip debug and pseudo instructions.
    // Instruction TargetOpcode::JUMP_TABLE_DEBUG_INFO is only used to note
    // jump table debug info.
    if (CurrI->isDebugInstr() || CurrI->isJumpTableDebugInfo() ||
        CurrI->isMetaInstruction()) {
      LLVM_DEBUG(dbgs() << DEBUG_TYPE ": ignoring debug instruction: ";
                 CurrI->dump());
      continue;
    }

    if (CurrI->isBundle()) {
      LLVM_DEBUG(dbgs() << DEBUG_TYPE ": ignoring BUNDLE instruction: ";
                 CurrI->dump());
      // However, we still need to update the register def-use information.
      RegDU.update(*CurrI, 0, CurrI->getNumOperands());
      continue;
    }

    assert((!CurrI->isCall() && !CurrI->isReturn() && !CurrI->isBranch()) &&
           "Cannot put calls, returns or branches in delay slot.");

    if (CurrI->isKill()) {
      CurrI->eraseFromParent();
      continue;
    }

    const MipsSubtarget &STI = MBB.getParent()->getSubtarget<MipsSubtarget>();
    if (delayHasHazard(STI, *CurrI, BranchInfo, RegDU, IM))
      continue;

    bool InMicroMipsMode = STI.inMicroMipsMode();
    const MipsInstrInfo *TII = STI.getInstrInfo();
    unsigned Opcode = (*Slot).getOpcode();

    // In mips1-4, should not put mflo into the delay slot for the return.
    if ((IsMFLOMFHI(CurrI->getOpcode())) &&
        (!STI.hasMips32() && !STI.hasMips5()))
      continue;

    // With -mfix4300, keep FP multiplications out of delay slots. If the
    // instruction at the branch target is a multiplication, it can give a wrong
    // result on the VR4300, and MipsMulMulBugFix cannot put a nop between them
    // there.
    if (STI.getCLOpts().mfix4300 && TII->triggersVR4300MulMulBug(*CurrI))
      continue;

    // This is complicated by the tail call optimization. For non-PIC code
    // there is only a 32bit sized unconditional branch which can be assumed
    // to be able to reach the target. b16 only has a range of +/- 1 KB.
    // It's entirely possible that the target function is reachable with b16
    // but we don't have enough information to make that decision.
    if (InMicroMipsMode && TII->getInstSizeInBytes(*CurrI) == 2 &&
        (Opcode == Mips::JR || Opcode == Mips::PseudoIndirectBranch ||
         Opcode == Mips::PseudoIndirectBranch_MM ||
         Opcode == Mips::PseudoReturn || Opcode == Mips::TAILCALL_MM ||
         Opcode == Mips::TAILCALLREG_MM))
      continue;
     // Instructions LWP/SWP and MOVEP should not be in a delay slot as that
     // results in unpredictable behaviour
     if (InMicroMipsMode && (Opcode == Mips::LWP_MM || Opcode == Mips::SWP_MM ||
                             Opcode == Mips::MOVEP_MM))
       continue;

    Filler = CurrI;
    LLVM_DEBUG(dbgs() << DEBUG_TYPE ": found instruction for delay slot: ";
               CurrI->dump());

    return true;
  }

  return false;
}

/// This function searches in the backward direction for an instruction that
/// can be moved to the delay slot. Returns true on success.
static bool searchBackward(MachineBasicBlock &MBB, MachineInstr &Slot,
                           const BranchInformation &BranchInfo) {
  const MipsOptions &CLOpts =
      MBB.getParent()->getSubtarget<MipsSubtarget>().getCLOpts();
  if (CLOpts.disable_mips_df_backward_search)
    return false;

  auto *Fn = MBB.getParent();
  RegDefsUses RegDU(*Fn->getSubtarget().getRegisterInfo());
  MemDefsUses MemDU(&Fn->getFrameInfo());
  ReverseIter Filler;

  RegDU.init(Slot);

  MachineBasicBlock::iterator SlotI = Slot;
  if (!searchRange(MBB, ++SlotI.getReverse(), MBB.rend(), BranchInfo, RegDU,
                   MemDU, Slot, Filler)) {
    LLVM_DEBUG(dbgs() << DEBUG_TYPE ": could not find instruction for delay "
                                    "slot using backwards search.\n");
    return false;
  }

  MBB.splice(std::next(SlotI), &MBB, Filler.getReverse());
  MIBundleBuilder(MBB, SlotI, std::next(SlotI, 2));
  ++UsefulSlots;
  return true;
}

/// This function searches MBB in the forward direction for an instruction
/// that can be moved to the delay slot. Returns true on success.
static bool searchForward(MachineBasicBlock &MBB, Iter Slot,
                          const BranchInformation &BranchInfo) {
  const MipsOptions &CLOpts =
      MBB.getParent()->getSubtarget<MipsSubtarget>().getCLOpts();
  // Can handle only calls.
  if (CLOpts.disable_mips_df_forward_search || !Slot->isCall())
    return false;

  RegDefsUses RegDU(*MBB.getParent()->getSubtarget().getRegisterInfo());
  NoMemInstr NM;
  Iter Filler;

  RegDU.setCallerSaved(*Slot);

  if (!searchRange(MBB, std::next(Slot), MBB.end(), BranchInfo, RegDU, NM, Slot,
                   Filler)) {
    LLVM_DEBUG(dbgs() << DEBUG_TYPE ": could not find instruction for delay "
                                    "slot using forwards search.\n");
    return false;
  }

  MBB.splice(std::next(Slot), &MBB, Filler);
  MIBundleBuilder(MBB, Slot, std::next(Slot, 2));
  ++UsefulSlots;
  return true;
}

/// Pick a successor block of MBB. Return NULL if MBB doesn't have a
/// successor block that is not a landing pad.
static MachineBasicBlock *
selectSuccBB(MachineBasicBlock &B,
             function_ref<MachineBranchProbabilityInfo &()> GetMBPI) {
  if (B.succ_empty())
    return nullptr;

  // Select the successor with the larget edge weight.
  MachineBranchProbabilityInfo &Prob = GetMBPI();
  MachineBasicBlock *S =
      *llvm::max_element(B.successors(), [&](const MachineBasicBlock *Dst0,
                                             const MachineBasicBlock *Dst1) {
        return Prob.getEdgeProbability(&B, Dst0) <
               Prob.getEdgeProbability(&B, Dst1);
      });
  return S->isEHPad() ? nullptr : S;
}

/// This function analyzes MBB and returns an instruction with an unoccupied
/// slot that branches to Dst.
static std::pair<MipsInstrInfo::BranchType, MachineInstr *>
getBranch(MachineBasicBlock &MBB, const MachineBasicBlock &Dst) {
  const MipsInstrInfo *TII =
      MBB.getParent()->getSubtarget<MipsSubtarget>().getInstrInfo();
  MachineBasicBlock *TrueBB = nullptr, *FalseBB = nullptr;
  SmallVector<MachineInstr*, 2> BranchInstrs;
  SmallVector<MachineOperand, 2> Cond;

  MipsInstrInfo::BranchType R =
      TII->analyzeBranch(MBB, TrueBB, FalseBB, Cond, false, BranchInstrs);

  if ((R == MipsInstrInfo::BT_None) || (R == MipsInstrInfo::BT_NoBranch))
    return std::make_pair(R, nullptr);

  if (R != MipsInstrInfo::BT_CondUncond) {
    if (!hasUnoccupiedSlot(BranchInstrs[0]))
      return std::make_pair(MipsInstrInfo::BT_None, nullptr);

    assert(((R != MipsInstrInfo::BT_Uncond) || (TrueBB == &Dst)));

    return std::make_pair(R, BranchInstrs[0]);
  }

  assert((TrueBB == &Dst) || (FalseBB == &Dst));

  // Examine the conditional branch. See if its slot is occupied.
  if (hasUnoccupiedSlot(BranchInstrs[0]))
    return std::make_pair(MipsInstrInfo::BT_Cond, BranchInstrs[0]);

  // If that fails, try the unconditional branch.
  if (hasUnoccupiedSlot(BranchInstrs[1]) && (FalseBB == &Dst))
    return std::make_pair(MipsInstrInfo::BT_Uncond, BranchInstrs[1]);

  return std::make_pair(MipsInstrInfo::BT_None, nullptr);
}

/// Examine Pred and see if it is possible to insert an instruction into
/// one of its branches delay slot or its end.
static bool examinePred(MachineBasicBlock &Pred, const MachineBasicBlock &Succ,
                        RegDefsUses &RegDU, bool &HasMultipleSuccs,
                        BB2BrMap &BrMap) {
  std::pair<MipsInstrInfo::BranchType, MachineInstr *> P =
      getBranch(Pred, Succ);

  // Return if either getBranch wasn't able to analyze the branches or there
  // were no branches with unoccupied slots.
  if (P.first == MipsInstrInfo::BT_None)
    return false;

  // The delay slot of an R5900 short loop branch must stay a nop.
  const MipsSubtarget &STI = Pred.getParent()->getSubtarget<MipsSubtarget>();
  if (P.second && STI.fixR5900() && isR5900ShortLoopBranch(P.second, Pred))
    return false;

  if ((P.first != MipsInstrInfo::BT_Uncond) &&
      (P.first != MipsInstrInfo::BT_NoBranch)) {
    HasMultipleSuccs = true;
    RegDU.addLiveOut(Pred, Succ);
  }

  BrMap[&Pred] = P.second;
  return true;
}

/// This function searches one of MBB's successor blocks for an instruction
/// that can be moved to the delay slot and inserts clones of the
/// instruction into the successor's predecessor blocks.
static bool
searchSuccBBs(MachineBasicBlock &MBB, Iter Slot,
              const BranchInformation &BranchInfo,
              function_ref<MachineBranchProbabilityInfo &()> GetMBPI) {
  const MipsOptions &CLOpts =
      MBB.getParent()->getSubtarget<MipsSubtarget>().getCLOpts();
  if (CLOpts.disable_mips_df_succbb_search)
    return false;

  MachineBasicBlock *SuccBB = selectSuccBB(MBB, GetMBPI);

  if (!SuccBB)
    return false;

  RegDefsUses RegDU(*MBB.getParent()->getSubtarget().getRegisterInfo());
  bool HasMultipleSuccs = false;
  BB2BrMap BrMap;
  std::unique_ptr<InspectMemInstr> IM;
  Iter Filler;
  auto *Fn = MBB.getParent();

  // Iterate over SuccBB's predecessor list.
  for (MachineBasicBlock *Pred : SuccBB->predecessors())
    if (!examinePred(*Pred, *SuccBB, RegDU, HasMultipleSuccs, BrMap))
      return false;

  // Do not allow moving instructions which have unallocatable register operands
  // across basic block boundaries.
  RegDU.setUnallocatableRegs(*Fn);

  // Only allow moving loads from stack or constants if any of the SuccBB's
  // predecessors have multiple successors.
  if (HasMultipleSuccs) {
    IM.reset(new LoadFromStackOrConst());
  } else {
    const MachineFrameInfo &MFI = Fn->getFrameInfo();
    IM.reset(new MemDefsUses(&MFI));
  }

  if (!searchRange(MBB, SuccBB->begin(), SuccBB->end(), BranchInfo, RegDU, *IM,
                   Slot, Filler))
    return false;

  insertDelayFiller(Filler, BrMap);
  addLiveInRegs(Filler, *SuccBB);
  Filler->eraseFromParent();

  return true;
}

/// runOnMachineBasicBlock - Fill in delay slots for the given basic block.
/// We assume there is only one delay slot per delayed instruction.
static bool
runOnMachineBasicBlock(MachineBasicBlock &MBB,
                       const MachineInstr *FirstNextMBBInstr,
                       function_ref<MachineBranchProbabilityInfo &()> GetMBPI) {
  const MipsOptions &CLOpts =
      MBB.getParent()->getSubtarget<MipsSubtarget>().getCLOpts();
  const TargetMachine &TM = MBB.getParent()->getTarget();
  bool Changed = false;
  const MipsSubtarget &STI = MBB.getParent()->getSubtarget<MipsSubtarget>();
  bool InMicroMipsMode = STI.inMicroMipsMode();
  const MipsInstrInfo *TII = STI.getInstrInfo();

  for (Iter I = MBB.begin(); I != MBB.end(); ++I) {
    if (!hasUnoccupiedSlot(&*I))
      continue;

    // R5900 short loop erratum fix: skip delay slot filling for short backward
    // loops to avoid triggering a hardware bug where short loops may exit
    // early. The fix can be controlled with -mfix-r5900 / -mno-fix-r5900.
    bool SkipForFixR5900 = false;
    if (STI.fixR5900() && isR5900ShortLoopBranch(&*I, MBB)) {
      LLVM_DEBUG(dbgs() << DEBUG_TYPE ": skipping delay slot fill for R5900 "
                                      "short loop branch.\n");
      ++R5900ShortLoopNops;
      SkipForFixR5900 = true;
    }

    // Delay slot filling is disabled at -O0, in microMIPS32R6, or for R5900
    // short loop branches.
    if (!CLOpts.disable_mips_delay_filler &&
        (TM.getOptLevel() != CodeGenOptLevel::None) &&
        !(InMicroMipsMode && STI.hasMips32r6()) && !SkipForFixR5900) {

      bool Filled = false;
      const auto BranchInfo =
          BranchInformation(I, MBB.end(), FirstNextMBBInstr);

      if (CLOpts.compact_branches != CompactBranchPolicy::Always ||
          !TII->getEquivalentCompactForm(I)) {
        if (searchBackward(MBB, *I, BranchInfo)) {
          LLVM_DEBUG(dbgs() << DEBUG_TYPE ": found instruction for delay slot"
                                          " in backwards search.\n");
          Filled = true;
        } else if (I->isTerminator()) {
          if (searchSuccBBs(MBB, I, BranchInfo, GetMBPI)) {
            Filled = true;
            LLVM_DEBUG(dbgs() << DEBUG_TYPE ": found instruction for delay slot"
                                            " in successor BB search.\n");
          }
        } else if (searchForward(MBB, I, BranchInfo)) {
          LLVM_DEBUG(dbgs() << DEBUG_TYPE ": found instruction for delay slot"
                                          " in forwards search.\n");
          Filled = true;
        }
      }

      if (Filled) {
        // Get instruction with delay slot.
        MachineBasicBlock::instr_iterator DSI = I.getInstrIterator();

        if (InMicroMipsMode && TII->getInstSizeInBytes(*std::next(DSI)) == 2 &&
            DSI->isCall()) {
          // If instruction in delay slot is 16b change opcode to
          // corresponding instruction with short delay slot.

          // TODO: Implement an instruction mapping table of 16bit opcodes to
          // 32bit opcodes so that an instruction can be expanded. This would
          // save 16 bits as a TAILCALL_MM pseudo requires a fullsized nop.
          // TODO: Permit b16 when branching backwards to the same function
          // if it is in range.
          DSI->setDesc(TII->get(getEquivalentCallShort(DSI->getOpcode())));
        }
        ++FilledSlots;
        Changed = true;
        continue;
      }
    }

    // For microMIPS if instruction is BEQ or BNE with one ZERO register, then
    // instead of adding NOP replace this instruction with the corresponding
    // compact branch instruction, i.e. BEQZC or BNEZC. Additionally
    // PseudoReturn and PseudoIndirectBranch are expanded to JR_MM, so they can
    // be replaced with JRC16_MM.

    // For MIPSR6 attempt to produce the corresponding compact (no delay slot)
    // form of the CTI. For indirect jumps this will not require inserting a
    // NOP and for branches will hopefully avoid requiring a NOP.
    if ((InMicroMipsMode ||
         (STI.hasMips32r6() &&
          CLOpts.compact_branches != CompactBranchPolicy::Never)) &&
        TII->getEquivalentCompactForm(I)) {
      I = replaceWithCompactBranch(MBB, I, I->getDebugLoc());
      Changed = true;
      continue;
    }

    // Bundle the NOP to the instruction with the delay slot.
    LLVM_DEBUG(dbgs() << DEBUG_TYPE << ": could not fill delay slot for ";
               I->dump());
    TII->insertNop(MBB, std::next(I), I->getDebugLoc());
    MIBundleBuilder(MBB, I, std::next(I, 2));
    ++FilledSlots;
    Changed = true;
  }
  return Changed;
}

/// createMipsDelaySlotFillerPass - Returns a pass that fills in delay
/// slots in Mips MachineFunctions
FunctionPass *llvm::createMipsDelaySlotFillerLegacyPass() {
  return new MipsDelaySlotFillerLegacy();
}

static bool runDelaySlotFillerOnFunction(
    MachineFunction &MF,
    function_ref<MachineBranchProbabilityInfo &()> GetMBPI) {
  bool Changed = false;
  for (auto MBB = MF.begin(); MBB != MF.end();) {
    auto curMBB = MBB;
    MBB++;

    Changed |= runOnMachineBasicBlock(
        *curMBB, MBB != MF.end() ? getFirstRealInstr(*MBB) : nullptr, GetMBPI);
  }

  // This pass invalidates liveness information when it reorders
  // instructions to fill delay slot. Without this, -verify-machineinstrs
  // will fail.
  if (Changed)
    MF.getRegInfo().invalidateLiveness();

  return Changed;
}

bool MipsDelaySlotFillerLegacy::runOnMachineFunction(MachineFunction &MF) {
  return runDelaySlotFillerOnFunction(
      MF, [&]() -> MachineBranchProbabilityInfo & {
        return getAnalysis<MachineBranchProbabilityInfoWrapperPass>().getMBPI();
      });
}

PreservedAnalyses
MipsDelaySlotFillerPass::run(MachineFunction &MF,
                             MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  bool Changed =
      runDelaySlotFillerOnFunction(MF, [&]() -> MachineBranchProbabilityInfo & {
        return MFAM.getResult<MachineBranchProbabilityAnalysis>(MF);
      });
  if (!Changed)
    return PreservedAnalyses::all();
  return getMachineFunctionPassPreservedAnalyses().preserveSet<CFGAnalyses>();
}
