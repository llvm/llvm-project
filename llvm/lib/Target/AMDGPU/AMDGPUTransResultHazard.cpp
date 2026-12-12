//===- AMDGPUTransResultHazard.cpp - TRANS result hazard ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Workaround for a gfx1250 hazard: a VALU instruction reading the result of a
/// TRANS instruction can get the old value of the register. After a TRANS
/// producer, 3 TRANS and then 5 VALU instructions, or a va_vdst(0) wait, must
/// come before any read of its result:
///
///   v_exp_f32 v27, v103   ; producer
///   <3 TRANS>
///   <5 VALU>
///   v_mov_b32 v92, v27    ; reader
///
/// The 3 TRANS form the TRANS sequence of the producer, and the 5 VALU must
/// follow the third one, the closing TRANS. The sequence and the 5 VALU
/// together are the padding of the producer. Only a TRANS with a VGPR result of
/// at most 32 bits can be part of a sequence.
///
/// Existing instructions count toward the padding. Missing TRANS of the
/// sequence are added as duplicates of the producer right after it. The number
/// of duplicates is chosen to insert the fewest instructions, so it may exceed
/// the number of missing TRANS. A duplicate writes the same value to the same
/// register, so it needs no free register. The sources may be redefined later,
/// so a duplicate is only valid right after the producer. Missing VALU
/// instructions are added as V_NOPs before the reader. A producer with a result
/// wider than 32 bits, or that reads its own destination, cannot be duplicated;
/// if it lacks TRANS of its sequence, it gets a s_wait_alu depctr_va_vdst(0)
/// before the reader instead, which also resolves every other pending producer.
///
/// The walk is per block on physical registers. A reader is any instruction
/// that reads or writes a register unit of the producer's destination. Writes
/// are treated as reads as a precaution, and only within the block. Calls and
/// inline asm are treated as readers. At the end of the block a producer is
/// resolved if its destination is live into a successor or used by a
/// terminator: a producer whose destination was overwritten is already
/// resolved at the write, so the register still holds the producer's value.
///
/// The pass runs right before the post-RA hazard recognizer, so the other
/// hazard fixes see the instructions it inserts. The passes after it do not
/// move or remove VALU instructions, so the padding stays in place.
///
/// With fake16, when the real-true16 feature is disabled, the hazard recognizer
/// cannot tell the halves of a VGPR apart, so it adds a wait between the
/// duplicates of an F16 or BF16 TRANS. The code stays correct, only slower;
/// gfx1250 enables real-true16 by default.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUTransResultHazard.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/CodeGen/LiveRegUnits.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-trans-result-hazard"

// TRANS instructions needed after a TRANS producer, and VALU instructions
// needed after them, before its result may be read.
static constexpr unsigned RequiredTrans = 3;
static constexpr unsigned RequiredVALU = 5;

namespace {

// A TRANS producer and what follows it so far.
struct Producer {
  MachineInstr *MI;
  MCRegister Def;
  // VALU after MI. A TRANS is a VALU too.
  unsigned NumVALU = 0;
  // For each TRANS of the sequence so far, the number of VALU instructions
  // between MI and it, including the TRANS itself.
  SmallVector<unsigned, RequiredTrans> NumVALUToTrans;

  Producer(MachineInstr *MI, MCRegister Def) : MI(MI), Def(Def) {}
  // A duplicate of MI counts as a TRANS and writes the same value only if
  // the result is up to 32 bits and MI does not read it.
  bool canDuplicate(const SIRegisterInfo &TRI,
                    const MachineRegisterInfo &MRI) const {
    return TRI.getRegSizeInBits(Def, MRI) <= 32 &&
           !MI->readsRegister(Def, &TRI);
  }
  void addVALU(bool CanBeSequenceTrans);
  void addSequenceTransAfter(unsigned NumVALUBefore, unsigned NumInserted);
  unsigned getNumVALUAfterTrans(unsigned N) const;
  bool isPadded() const;
  std::pair<unsigned, unsigned> getCheapestFix() const;
  unsigned getNumNops(unsigned D = 0) const;
};

} // namespace

// Counts a VALU after the producer. A TRANS that can be part of a sequence
// joins it if the sequence is not complete yet.
void Producer::addVALU(bool CanBeSequenceTrans) {
  ++NumVALU;
  if (CanBeSequenceTrans && NumVALUToTrans.size() < RequiredTrans)
    NumVALUToTrans.push_back(NumVALU);
}

// The number of VALU after the N-th TRANS of the sequence, counted from 1, or
// after MI if N is 0.
unsigned Producer::getNumVALUAfterTrans(unsigned N) const {
  assert(N <= NumVALUToTrans.size());
  return N == 0 ? NumVALU : NumVALU - NumVALUToTrans[N - 1];
}

bool Producer::isPadded() const {
  return NumVALUToTrans.size() == RequiredTrans &&
         getNumVALUAfterTrans(RequiredTrans) >= RequiredVALU;
}

// The cheapest fix for the producer: the pair (number of duplicates of the
// producer, number of V_NOPs).
// - Duplicates are inserted right after the producer.
// - V_NOPs are inserted before the reader, after the closing TRANS.
//
// For every possible number of duplicates D the overall number of inserted
// instructions is computed, and the smallest one is chosen; on a tie, the one
// with fewer duplicates. D affects which TRANS is the closing TRANS and the
// number of VALU after it.
//
// More duplicates can mean fewer instructions, because an earlier closing
// TRANS has more VALU after it. Here one duplicate P' replaces 5 V_NOPs
// (inserted instructions are in brackets, closing TRANS ends with |):
//
//   Original: P, T1, T2, V, V, V, V, T3, MI
//   D = 0:    P, T1, T2, V, V, V, V, T3|, [5 x V_NOP], MI
//   D = 1:    P, [P'], T1, T2|, V, V, V, V, T3, MI
std::pair<unsigned, unsigned> Producer::getCheapestFix() const {
  unsigned D = RequiredTrans - NumVALUToTrans.size();
  std::pair<unsigned, unsigned> Best = {D, getNumNops(D)};
  while (++D <= RequiredTrans) {
    unsigned Nops = getNumNops(D);
    // D ascends, so on a tie the fix with fewer duplicates stays.
    if (D + Nops < Best.first + Best.second)
      Best = {D, Nops};
  }
  return Best;
}

// The V_NOPs needed with D duplicates of the producer. At least 3 TRANS must
// follow the producer, duplicates included. The duplicates go right after the
// producer, so the closing TRANS is the (3 - D)-th existing one, or the last
// duplicate if D is 3.
unsigned Producer::getNumNops(unsigned D) const {
  assert(D + NumVALUToTrans.size() >= RequiredTrans);
  unsigned NumVALUAfterClosing = getNumVALUAfterTrans(RequiredTrans - D);
  return RequiredVALU - std::min(NumVALUAfterClosing, RequiredVALU);
}

// Whether I reads or writes the result of P, or may do so.
static bool accessesResult(const MachineInstr &I, const Producer &P,
                           const SIRegisterInfo &TRI) {
  return I.isCall() || I.isInlineAsm() || I.readsRegister(P.Def, &TRI) ||
         I.modifiesRegister(P.Def, &TRI);
}

static bool fixBlock(MachineBasicBlock &MBB) {
  MachineFunction &MF = *MBB.getParent();
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo &TII = *ST.getInstrInfo();
  const SIRegisterInfo &TRI = TII.getRegisterInfo();
  const MachineRegisterInfo &MRI = MF.getRegInfo();

  SmallVector<Producer, 4> Pending;
  bool Changed = false;

  // Pad producer Pending[Idx]. Insert the V_NOPs before Before, with debug
  // location DL. Does not change the size of Pending.
  auto Pad = [&](unsigned Idx, MachineBasicBlock::iterator Before,
                 const DebugLoc &DL) {
    Producer &P = Pending[Idx];
    auto [NumDups, NumNops] = P.canDuplicate(TRI, MRI)
                                  ? P.getCheapestFix()
                                  : std::pair(0u, P.getNumNops());
    if (NumDups > 0) {
      // Duplicates are never walked: they are inserted before the current
      // position.
      P.MI->clearKillInfo();
      for (unsigned K = 0; K < NumDups; ++K)
        MBB.insertAfter(P.MI->getIterator(), MF.CloneMachineInstr(P.MI));
      // The duplicates also follow every older producer Q, and may join its
      // sequence. Without this, Q would miss them and get more padding than
      // it needs. They go in the middle of what Q has counted, not at its
      // end, so addVALU does not fit. Younger producers come after P and do
      // not see them.
      //
      // Every pending producer counts the same VALU from the moment it is
      // added, and an older one counted P too. So Q.NumVALU - P.NumVALU is
      // the number of VALU from Q to P, P included.
      for (Producer &Q : make_range(Pending.begin(), Pending.begin() + Idx))
        Q.addSequenceTransAfter(Q.NumVALU - P.NumVALU, NumDups);
    }
    // The V_NOPs count for every pending producer, including P, which the
    // caller removes afterwards.
    for (unsigned K = 0; K < NumNops; ++K) {
      BuildMI(MBB, Before, DL, TII.get(AMDGPU::V_NOP_e32));
      for (Producer &Q : Pending)
        Q.addVALU(/*CanBeSequenceTrans=*/false);
    }
  };

  // Resolve every pending producer for which MustResolve is true. The wait
  // and the V_NOPs go before Before, with debug location DL; the duplicates
  // go right after their producer. If one of them cannot be
  // duplicated and lacks TRANS of its sequence, a single va_vdst(0) wait
  // resolves all pending producers. Otherwise pad each of them.
  auto Resolve = [&](MachineBasicBlock::iterator Before, const DebugLoc &DL,
                     function_ref<bool(const Producer &)> MustResolve) {
    // Collect the producers to resolve. One that cannot be duplicated and
    // lacks TRANS needs the wait, which resolves all of them.
    SmallVector<unsigned, 4> ToResolve;
    for (auto [Idx, P] : enumerate(Pending)) {
      if (P.isPadded() || !MustResolve(P))
        continue;
      if (P.NumVALUToTrans.size() < RequiredTrans &&
          !P.canDuplicate(TRI, MRI)) {
        BuildMI(MBB, Before, DL, TII.get(AMDGPU::S_WAITCNT_DEPCTR))
            .addImm(AMDGPU::DepCtr::encodeFieldVaVdst(0, ST));
        Pending.clear();
        Changed = true;
        return;
      }
      ToResolve.push_back(Idx);
    }
    if (ToResolve.empty())
      return;
    Changed = true;
    // Pad does not change the size of Pending, so the indices stay valid. The
    // newest producer is padded first, because its duplicates may join the
    // sequences of the older producers, so the older ones need less padding.
    for (unsigned Idx : reverse(ToResolve))
      Pad(Idx, Before, DL);
    for (unsigned Idx : reverse(ToResolve))
      Pending.erase(Pending.begin() + Idx);
  };

  // Nothing reads a result after the end of the program.
  auto IsEndPgm = [](const MachineInstr &I) {
    return I.getOpcode() == AMDGPU::S_ENDPGM ||
           I.getOpcode() == AMDGPU::S_ENDPGM_SAVED;
  };

  // The terminators are handled at the end of the block.
  MachineBasicBlock::iterator End = MBB.getFirstTerminator();
  for (MachineInstr &I : make_range(MBB.begin(), End)) {
    if (I.isMetaInstruction())
      continue;

    // A va_vdst(0) wait resolves every pending producer.
    if (I.getOpcode() == AMDGPU::S_WAITCNT_DEPCTR &&
        AMDGPU::DepCtr::decodeFieldVaVdst(I.getOperand(0).getImm()) == 0) {
      Pending.clear();
      continue;
    }

    // The VGPR result of a TRANS instruction, or none. Only a TRANS with a
    // result up to 32 bits counts toward the TRANS after a producer.
    MCRegister TransDef;
    if (SIInstrInfo::isTRANS(I)) {
      const MachineOperand *Dst = TII.getNamedOperand(I, AMDGPU::OpName::vdst);
      if (Dst && Dst->isReg() && TRI.isVGPR(MRI, Dst->getReg()))
        TransDef = Dst->getReg().asMCReg();
    }
    bool CountsAsTrans = TransDef && TRI.getRegSizeInBits(TransDef, MRI) <= 32;

    // Resolve every pending producer whose result I reads or writes, or may
    // do so.
    Resolve(I.getIterator(), I.getDebugLoc(),
            [&](const Producer &P) { return accessesResult(I, P, TRI); });

    // Count I for the remaining producers.
    if (SIInstrInfo::isVALU(I, /*AllowLDSDMA=*/false)) {
      for (Producer &P : Pending)
        P.addVALU(CountsAsTrans);
      erase_if(Pending, [](const Producer &P) { return P.isPadded(); });
    }

    // I itself may be a new producer. The walk sees a bundle as one
    // instruction: the VALU inside it are not counted, and a TRANS inside it
    // is not a producer. Post-RA bundles are not expected to hold TRANS.
    if (TransDef && !I.isBundled())
      Pending.emplace_back(&I, TransDef);
  }

  if (Pending.empty() || (End != MBB.end() && IsEndPgm(*End)))
    return Changed;

  // Resolve before the first terminator the producers whose result is live
  // into a successor or read or written by a terminator. Without liveness (MIR
  // input with tracksRegLiveness: false), assume every pending result is
  // live-out.
  const bool TracksLiveness = MRI.tracksLiveness();
  LiveRegUnits LiveOuts(TRI);
  if (TracksLiveness)
    for (const MachineBasicBlock *Succ : MBB.successors())
      LiveOuts.addLiveIns(*Succ);
  DebugLoc EndDL = End != MBB.end() ? End->getDebugLoc() : DebugLoc();
  Resolve(End, EndDL, [&](const Producer &P) {
    return !TracksLiveness || !LiveOuts.available(P.Def) ||
           any_of(make_range(End.getInstrIterator(), MBB.instr_end()),
                  [&](const MachineInstr &T) {
                    return !IsEndPgm(T) && accessesResult(T, P, TRI);
                  });
  });
  return Changed;
}

// Updates the counts for NumInserted TRANS inserted after the producer, with
// NumVALUBefore VALU between the producer and them. Those that fit join the
// sequence, and later TRANS of the sequence may drop out of it. For example,
// addSequenceTransAfter(1, 1):
//
//   Before:                      After:
//   producer                     producer
//   v_log   VALU 1, TRANS 1      v_log   VALU 1, TRANS 1
//                                v_log   VALU 2, TRANS 2 (inserted)
//   v_sqrt  VALU 2, TRANS 2      v_sqrt  VALU 3, TRANS 3
//   v_add   VALU 3               v_add   VALU 4
//   v_rsq   VALU 4, TRANS 3      v_rsq   VALU 5
//
// NumVALUToTrans goes from {1, 2, 4} to {1, 2, 3}, and NumVALU from 4 to 5.
void Producer::addSequenceTransAfter(unsigned NumVALUBefore,
                                     unsigned NumInserted) {
  unsigned NumTransBefore =
      upper_bound(NumVALUToTrans, NumVALUBefore) - NumVALUToTrans.begin();
  // Only the new TRANS that fit into the sequence.
  unsigned NumInSequence =
      std::min(NumInserted, RequiredTrans - NumTransBefore);
  unsigned Size =
      std::min<unsigned>(NumVALUToTrans.size() + NumInSequence, RequiredTrans);
  NumVALUToTrans.resize(Size);
  // The TRANS of the sequence after the inserted ones that still fit move by
  // NumInSequence, and NumInserted more VALU come before each of them.
  for (unsigned I = Size; I-- > NumTransBefore + NumInSequence;)
    NumVALUToTrans[I] = NumVALUToTrans[I - NumInSequence] + NumInserted;
  // The new TRANS have NumVALUBefore + 1, + 2, ... VALU up to them.
  for (unsigned J = 0; J < NumInSequence; ++J)
    NumVALUToTrans[NumTransBefore + J] = NumVALUBefore + 1 + J;
  NumVALU += NumInserted;
}

static bool fixTransResultHazards(MachineFunction &MF) {
  if (!MF.getSubtarget<GCNSubtarget>().hasTransResultHazard())
    return false;
  bool Changed = false;
  for (MachineBasicBlock &MBB : MF)
    Changed |= fixBlock(MBB);
  return Changed;
}

namespace {

class AMDGPUTransResultHazardLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPUTransResultHazardLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    return fixTransResultHazards(MF);
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // namespace

char AMDGPUTransResultHazardLegacy::ID = 0;

char &llvm::AMDGPUTransResultHazardLegacyID = AMDGPUTransResultHazardLegacy::ID;

INITIALIZE_PASS(AMDGPUTransResultHazardLegacy, DEBUG_TYPE,
                "AMDGPU TRANS result hazard", false, false)

PreservedAnalyses
AMDGPUTransResultHazardPass::run(MachineFunction &MF,
                                 MachineFunctionAnalysisManager &MFAM) {
  if (!fixTransResultHazards(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
