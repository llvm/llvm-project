//===- HexagonAccVariableExpansion.cpp - Accumulator variable expansion ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass breaks the loop-carried dependence through an accumulator register
// in single-block loops. Such loops are typically reductions that have been
// unrolled, so that several accumulating instructions update the same value in
// every iteration:
//
//   preheader:
//     ...
//   loop:
//     %acc  = PHI %init, %preheader, %acc2, %loop
//     %acc1 = M2_maci %acc,  %a0, %b0       ; acc1 = acc  + a0 * b0
//     %acc2 = M2_maci %acc1, %a1, %b1       ; acc2 = acc1 + a1 * b1
//     ...
//   exit:
//     ... = use %acc2
//
// Each accumulating instruction has to wait for the result of the previous
// one, so the chain limits how tightly the loop can be scheduled or software
// pipelined. The pass gives every instruction in the chain its own partial
// accumulator and adds the partial sums together after the loop:
//
//   preheader:
//     %zero = A2_tfrsi 0
//   loop:
//     %acc  = PHI %init, %preheader, %acc1, %loop
//     %part = PHI %zero, %preheader, %acc2, %loop
//     %acc1 = M2_maci %acc,  %a0, %b0
//     %acc2 = M2_maci %part, %a1, %b1
//     ...
//   new.exit:
//     %sum = A2_add %acc1, %acc2
//   exit:
//     ... = use %sum
//
// The first instruction keeps the original accumulator, together with its
// initial value. The others start from the identity of the addition.
//
// Splitting only pays off when the accumulator recurrence is what limits the
// loop. The pass compares the latency of the recurrence with the number of
// packets that the loop body needs for its resources alone, the same bound
// (ResMII) that the machine pipeliner computes, and uses just enough partial
// accumulators to bring the recurrence down to that bound. A loop that is
// already limited by its resources, for example by its loads, is left alone:
// the extra accumulators would only add register pressure. With more
// accumulating instructions than partial accumulators, the instructions are
// dealt out to the partial accumulators in turn.
//
// The transformation changes the order in which the contributions are added
// up. That is only correct when the addition is associative and commutative:
//
//  - The integer instructions handled here wrap around on overflow, so the
//    result is exactly the same. Saturating and rounding forms are not
//    handled: sat(sat(a + b) + c) differs from sat(a + sat(b + c)) when an
//    intermediate value overflows.
//  - For floating point, every instruction in the chain must carry the
//    reassoc fast-math flag. The partial sums start at -0.0, which is the exact
//    identity of the floating-point addition; +0.0 is used instead when all
//    the instructions also carry nsz, the same rule as the loop vectorizer
//    uses for its reduction identity. Floating-point chains in strictfp
//    functions are not split: the rounding mode may not be round-to-nearest,
//    and the order of the floating-point exceptions must be kept.
//
// The partial sums are added with the instruction that matches the lane
// structure of the accumulator: a 64-bit register pair holding a single i64
// value is added with A2_addp, but a pair holding two independent i32 lanes
// needs A2_vaddw, so that no carry crosses from the low lane into the high
// one. All the instructions of a chain must therefore compute the same kind of
// value.
//
//===----------------------------------------------------------------------===//

#include "HexagonAccVariableExpansion.h"
#include "Hexagon.h"
#include "HexagonInstrInfo.h"
#include "HexagonSubtarget.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/DFAPacketizer.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/MC/MCInstrItineraries.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "hexagon-acc-var-expansion"

namespace {

/// The kind of value that an accumulating instruction computes. It decides
/// how the partial accumulators are initialized and how they are added up.
enum class AccKind {
  I32,   ///< One i32 value in a 32-bit register.
  I64,   ///< One i64 value in a register pair.
  V2I32, ///< Two independent i32 lanes in a register pair.
  F32,   ///< One float in a 32-bit register.
  V2F32, ///< Two independent float lanes in a register pair.
};

bool isFloatKind(AccKind K) { return K == AccKind::F32 || K == AccKind::V2F32; }

/// An accumulator chain in a single-block loop: the PHI of the accumulator in
/// the loop header, and the accumulating instructions that update it, in
/// program order. The tied accumulator input of the first instruction is the
/// PHI, the input of every other instruction is the result of the previous
/// one, and the result of the last instruction flows back into the PHI.
struct AccChain {
  MachineInstr *Phi = nullptr;
  /// Operand index of the PHI's incoming value from the loop itself.
  unsigned LoopInIdx = 0;
  SmallVector<MachineInstr *, 4> Insts;
  AccKind Kind = AccKind::I32;
  /// The number of partial accumulators that the chain is split into.
  unsigned NumPartials = 0;
};

class HexagonAccVariableExpansion {
public:
  explicit HexagonAccVariableExpansion(MachineLoopInfo &MLI) : MLI(MLI) {}
  bool run(MachineFunction &MF);

private:
  MachineLoopInfo &MLI;
  MachineRegisterInfo *MRI = nullptr;
  const HexagonInstrInfo *HII = nullptr;
  const HexagonSubtarget *HST = nullptr;
  unsigned MaxPartials = 0;
  /// The function may depend on the floating-point environment.
  bool StrictFP = false;

  bool processLoop(MachineLoop &L);
  std::optional<AccKind> getAccKind(const MachineInstr &MI) const;
  bool findChain(MachineInstr &Phi, AccChain &Chain) const;
  unsigned estimateResMII(MachineBasicBlock &MBB) const;
  unsigned getChainLatency(const AccChain &Chain) const;
  void expandChain(AccChain &Chain, MachineBasicBlock &Preheader,
                   MachineBasicBlock &NewExit);
  Register buildIdentity(AccKind Kind, bool NoSignedZeros,
                         MachineBasicBlock &MBB,
                         MachineBasicBlock::iterator InsertPt);
  Register buildSum(AccKind Kind, ArrayRef<Register> Partials,
                    MachineBasicBlock &MBB,
                    MachineBasicBlock::iterator InsertPt, const DebugLoc &DL,
                    uint32_t Flags);
};

} // end anonymous namespace

/// Return the kind of value computed by \p MI if it is an accumulating
/// instruction that this pass can split, i.e. "Rx += ..." or "Rxx += ..."
/// whose accumulation is a plain, non-saturating and non-rounding addition.
/// Everything else returns std::nullopt.
std::optional<AccKind>
HexagonAccVariableExpansion::getAccKind(const MachineInstr &MI) const {
  switch (MI.getOpcode()) {
  // Rx += op(...) on one i32 value.
  case Hexagon::M2_acci:          // Rx += add(Rs,Rt)
  case Hexagon::M2_accii:         // Rx += add(Rs,#s8)
  case Hexagon::M2_subacc:        // Rx += sub(Rt,Rs)
  case Hexagon::M2_maci:          // Rx += mpyi(Rs,Rt)
  case Hexagon::M2_macsip:        // Rx += mpyi(Rs,#u8)
  case Hexagon::M2_mpy_acc_ll_s0: // Rx += mpy(Rs.l,Rt.l)
  case Hexagon::M2_mpy_acc_lh_s0:
  case Hexagon::M2_mpy_acc_hl_s0:
  case Hexagon::M2_mpy_acc_hh_s0:
  case Hexagon::M2_mpy_acc_ll_s1: // Rx += mpy(Rs.l,Rt.l):<<1
  case Hexagon::M2_mpy_acc_lh_s1:
  case Hexagon::M2_mpy_acc_hl_s1:
  case Hexagon::M2_mpy_acc_hh_s1:
  case Hexagon::M2_mpyu_acc_ll_s0: // Rx += mpyu(Rs.l,Rt.l)
  case Hexagon::M2_mpyu_acc_lh_s0:
  case Hexagon::M2_mpyu_acc_hl_s0:
  case Hexagon::M2_mpyu_acc_hh_s0:
  case Hexagon::M2_mpyu_acc_ll_s1: // Rx += mpyu(Rs.l,Rt.l):<<1
  case Hexagon::M2_mpyu_acc_lh_s1:
  case Hexagon::M2_mpyu_acc_hl_s1:
  case Hexagon::M2_mpyu_acc_hh_s1:
  case Hexagon::S2_asl_i_r_acc: // Rx += asl(Rs,#u5)
  case Hexagon::S2_asr_i_r_acc:
  case Hexagon::S2_lsr_i_r_acc:
  case Hexagon::S6_rol_i_r_acc:
  case Hexagon::S2_asl_r_r_acc: // Rx += asl(Rs,Rt)
  case Hexagon::S2_asr_r_r_acc:
  case Hexagon::S2_lsl_r_r_acc:
  case Hexagon::S2_lsr_r_r_acc:
    return AccKind::I32;

  // Rxx += op(...) on one i64 value.
  case Hexagon::M2_dpmpyss_acc_s0: // Rxx += mpy(Rs,Rt)
  case Hexagon::M2_dpmpyuu_acc_s0: // Rxx += mpyu(Rs,Rt)
  case Hexagon::M2_mpyd_acc_ll_s0: // Rxx += mpy(Rs.l,Rt.l)
  case Hexagon::M2_mpyd_acc_lh_s0:
  case Hexagon::M2_mpyd_acc_hl_s0:
  case Hexagon::M2_mpyd_acc_hh_s0:
  case Hexagon::M2_mpyd_acc_ll_s1: // Rxx += mpy(Rs.l,Rt.l):<<1
  case Hexagon::M2_mpyd_acc_lh_s1:
  case Hexagon::M2_mpyd_acc_hl_s1:
  case Hexagon::M2_mpyd_acc_hh_s1:
  case Hexagon::M2_mpyud_acc_ll_s0: // Rxx += mpyu(Rs.l,Rt.l)
  case Hexagon::M2_mpyud_acc_lh_s0:
  case Hexagon::M2_mpyud_acc_hl_s0:
  case Hexagon::M2_mpyud_acc_hh_s0:
  case Hexagon::M2_mpyud_acc_ll_s1: // Rxx += mpyu(Rs.l,Rt.l):<<1
  case Hexagon::M2_mpyud_acc_lh_s1:
  case Hexagon::M2_mpyud_acc_hl_s1:
  case Hexagon::M2_mpyud_acc_hh_s1:
  case Hexagon::M2_vrmac_s0:    // Rxx += vrmpyh(Rss,Rtt), a sum of 4 products
  case Hexagon::S2_asl_i_p_acc: // Rxx += asl(Rss,#u6)
  case Hexagon::S2_asr_i_p_acc:
  case Hexagon::S2_lsr_i_p_acc:
  case Hexagon::S6_rol_i_p_acc:
  case Hexagon::S2_asl_r_p_acc: // Rxx += asl(Rss,Rt)
  case Hexagon::S2_asr_r_p_acc:
  case Hexagon::S2_lsl_r_p_acc:
  case Hexagon::S2_lsr_r_p_acc:
    return AccKind::I64;

  // Rxx += op(...) on two independent i32 lanes.
  case Hexagon::M2_vmac2:   // Rxx += vmpyh(Rs,Rt)
  case Hexagon::M2_vmac2es: // Rxx += vmpyeh(Rss,Rtt)
    return AccKind::V2I32;

  // Rx += sfmpy(Rs,Rt), a fused multiply-add.
  case Hexagon::F2_sffma:
    return AccKind::F32;

  // Rxx += vsfmpy(Rss,Rtt), two fused multiply-adds. The partial sums are
  // added with F7_vsfadd, which needs the same subtarget features.
  case Hexagon::F7_vsffma:
    if (!HST->hasV83WithAudioOps())
      return std::nullopt;
    return AccKind::V2F32;

  default:
    return std::nullopt;
  }
}

/// Try to find an accumulator chain that starts at \p Phi, a PHI in the
/// header of a single-block loop. On success, fill in \p Chain and return
/// true.
bool HexagonAccVariableExpansion::findChain(MachineInstr &Phi,
                                            AccChain &Chain) const {
  MachineBasicBlock *Header = Phi.getParent();
  Register PhiR = Phi.getOperand(0).getReg();

  // Find the value that comes back into the PHI from the loop. The loop has
  // a single block, so the header is its own latch.
  Chain.LoopInIdx = 0;
  for (unsigned I = 1, E = Phi.getNumOperands(); I != E; I += 2) {
    if (Phi.getOperand(I + 1).getMBB() != Header)
      continue;
    if (Chain.LoopInIdx || Phi.getOperand(I).getSubReg())
      return false;
    Chain.LoopInIdx = I;
  }
  if (!Chain.LoopInIdx)
    return false;
  Register LoopInR = Phi.getOperand(Chain.LoopInIdx).getReg();

  // Follow the accumulator from the PHI through the loop. Every value before
  // the last one must be used exactly once, as the tied accumulator input of
  // the next instruction. After the transformation these values hold partial
  // sums, so any other use would see a different value.
  Register CurR = PhiR;
  Chain.Insts.clear();
  while (CurR != LoopInR) {
    if (!MRI->hasOneNonDBGUse(CurR))
      return false;
    MachineOperand &UseMO = *MRI->use_nodbg_begin(CurR);
    MachineInstr &MI = *UseMO.getParent();
    if (MI.getParent() != Header || UseMO.getSubReg())
      return false;

    std::optional<AccKind> Kind = getAccKind(MI);
    if (!Kind || (!Chain.Insts.empty() && *Kind != Chain.Kind))
      return false;
    // Reordering floating-point additions needs the reassoc flag. In a strictfp
    // function the rounding mode may differ from round-to-nearest, where -0.0
    // is not the identity of the addition, and the order of the exceptions
    // must be kept.
    if (isFloatKind(*Kind) &&
        (StrictFP || !MI.getFlag(MachineInstr::FmReassoc)))
      return false;

    // The value must be the accumulator input, not a source operand.
    const MachineOperand &DefMO = MI.getOperand(0);
    if (!DefMO.isReg() || !DefMO.isDef() || !DefMO.getReg().isVirtual() ||
        DefMO.getSubReg() || !DefMO.isTied() ||
        MI.findTiedOperandIdx(0) != UseMO.getOperandNo())
      return false;

    Chain.Kind = *Kind;
    Chain.Insts.push_back(&MI);
    CurR = DefMO.getReg();
  }

  // A single instruction has nothing to run in parallel with.
  if (Chain.Insts.size() < 2)
    return false;

  // Inside the loop, the final value may only flow back into the PHI. Its
  // uses after the loop are rewritten to the sum of the partial accumulators.
  for (const MachineInstr &UseMI : MRI->use_nodbg_instructions(LoopInR))
    if (UseMI.getParent() == Header && &UseMI != &Phi)
      return false;

  Chain.Phi = &Phi;
  return true;
}

/// Materialize the identity of the addition for \p Kind before \p InsertPt.
Register HexagonAccVariableExpansion::buildIdentity(
    AccKind Kind, bool NoSignedZeros, MachineBasicBlock &MBB,
    MachineBasicBlock::iterator InsertPt) {
  // The bit pattern of -0.0f.
  constexpr int64_t NegZeroF32 = INT32_MIN;
  DebugLoc DL;
  Register R;
  switch (Kind) {
  case AccKind::I32:
  case AccKind::F32: {
    int64_t Imm = (Kind == AccKind::F32 && !NoSignedZeros) ? NegZeroF32 : 0;
    R = MRI->createVirtualRegister(&Hexagon::IntRegsRegClass);
    BuildMI(MBB, InsertPt, DL, HII->get(Hexagon::A2_tfrsi), R).addImm(Imm);
    break;
  }
  case AccKind::I64:
  case AccKind::V2I32:
    R = MRI->createVirtualRegister(&Hexagon::DoubleRegsRegClass);
    BuildMI(MBB, InsertPt, DL, HII->get(Hexagon::A2_tfrpi), R).addImm(0);
    break;
  case AccKind::V2F32: {
    R = MRI->createVirtualRegister(&Hexagon::DoubleRegsRegClass);
    if (NoSignedZeros) {
      BuildMI(MBB, InsertPt, DL, HII->get(Hexagon::A2_tfrpi), R).addImm(0);
      break;
    }
    // -0.0 in both lanes.
    Register Lane = MRI->createVirtualRegister(&Hexagon::IntRegsRegClass);
    BuildMI(MBB, InsertPt, DL, HII->get(Hexagon::A2_tfrsi), Lane)
        .addImm(NegZeroF32);
    BuildMI(MBB, InsertPt, DL, HII->get(Hexagon::A2_combinew), R)
        .addReg(Lane)
        .addReg(Lane);
    break;
  }
  }
  return R;
}

/// Add up \p Partials before \p InsertPt and return the register that holds
/// the sum. The additions form a balanced tree, so that independent additions
/// can execute in parallel.
Register HexagonAccVariableExpansion::buildSum(
    AccKind Kind, ArrayRef<Register> Partials, MachineBasicBlock &MBB,
    MachineBasicBlock::iterator InsertPt, const DebugLoc &DL, uint32_t Flags) {
  if (Partials.size() == 1)
    return Partials.front();

  size_t Half = Partials.size() / 2;
  Register LHS =
      buildSum(Kind, Partials.take_front(Half), MBB, InsertPt, DL, Flags);
  Register RHS =
      buildSum(Kind, Partials.drop_front(Half), MBB, InsertPt, DL, Flags);

  unsigned Opc;
  const TargetRegisterClass *RC = &Hexagon::DoubleRegsRegClass;
  switch (Kind) {
  case AccKind::I32:
    Opc = Hexagon::A2_add;
    RC = &Hexagon::IntRegsRegClass;
    break;
  case AccKind::I64:
    Opc = Hexagon::A2_addp;
    break;
  case AccKind::V2I32:
    Opc = Hexagon::A2_vaddw;
    break;
  case AccKind::F32:
    Opc = Hexagon::F2_sfadd;
    RC = &Hexagon::IntRegsRegClass;
    break;
  case AccKind::V2F32:
    Opc = Hexagon::F7_vsfadd;
    break;
  }
  Register Sum = MRI->createVirtualRegister(RC);
  BuildMI(MBB, InsertPt, DL, HII->get(Opc), Sum)
      .addReg(LHS)
      .addReg(RHS)
      .setMIFlags(Flags);
  return Sum;
}

/// Rewrite \p Chain to use one partial accumulator per instruction. The
/// partial accumulators other than the original one are initialized in
/// \p Preheader, and their sum is computed in \p NewExit, a new block on the
/// edge from the loop to its exit block.
void HexagonAccVariableExpansion::expandChain(AccChain &Chain,
                                              MachineBasicBlock &Preheader,
                                              MachineBasicBlock &NewExit) {
  MachineInstr &Phi = *Chain.Phi;
  MachineBasicBlock &Header = *Phi.getParent();
  Register PhiR = Phi.getOperand(0).getReg();
  MachineInstr &LastMI = *Chain.Insts.back();
  Register LastR = LastMI.getOperand(0).getReg();

  // The fast-math flags that all the floating-point instructions agree on.
  // They decide the identity and are copied to the additions after the loop.
  uint32_t Flags = 0;
  if (isFloatKind(Chain.Kind)) {
    Flags = MachineInstr::FmNoNans | MachineInstr::FmNoInfs |
            MachineInstr::FmNsz | MachineInstr::FmArcp |
            MachineInstr::FmContract | MachineInstr::FmAfn |
            MachineInstr::FmReassoc;
    for (const MachineInstr *MI : Chain.Insts)
      Flags &= MI->getFlags();
  }

  // The PHI and all the instructions except the last one only fed the next
  // accumulating instruction. Their values now hold partial sums, so the
  // debug values that refer to them would show the wrong value. The same
  // holds for the uses of the final value inside the loop.
  SmallVector<MachineInstr *, 8> DbgUsers;
  for (MachineInstr &UseMI : MRI->use_instructions(PhiR))
    if (UseMI.isDebugValue())
      DbgUsers.push_back(&UseMI);
  for (const MachineInstr *MI : Chain.Insts)
    for (MachineInstr &UseMI :
         MRI->use_instructions(MI->getOperand(0).getReg()))
      if (UseMI.isDebugValue() &&
          (MI != &LastMI || UseMI.getParent() == &Header))
        DbgUsers.push_back(&UseMI);
  for (MachineInstr *DbgMI : DbgUsers)
    DbgMI->setDebugValueUndef();

  // Deal the instructions out to NumPartials partial accumulators in turn:
  // instruction I adds to partial accumulator I % NumPartials. Partial 0 is
  // the original accumulator, with its initial value; the others start at the
  // identity and are carried around the loop by new PHIs. Within one
  // iteration, the instructions of a partial accumulator still form a chain.
  unsigned NumPartials = Chain.NumPartials;
  Register Identity = buildIdentity(Chain.Kind, Flags & MachineInstr::FmNsz,
                                    Preheader, Preheader.getFirstTerminator());
  SmallVector<Register, 4> Partials(NumPartials);
  SmallVector<MachineInstr *, 4> PartialPhis(NumPartials);
  PartialPhis[0] = &Phi;
  for (unsigned P = 1; P != NumPartials; ++P) {
    Register DefR = Chain.Insts[P]->getOperand(0).getReg();
    Register NewPhiR = MRI->createVirtualRegister(MRI->getRegClass(DefR));
    PartialPhis[P] = BuildMI(Header, Header.getFirstNonPHI(), Phi.getDebugLoc(),
                             HII->get(TargetOpcode::PHI), NewPhiR)
                         .addReg(Identity)
                         .addMBB(&Preheader)
                         .addReg(NewPhiR) // Set below.
                         .addMBB(&Header);
    Partials[P] = NewPhiR;
  }
  Partials[0] = PhiR;
  for (auto [I, MI] : enumerate(Chain.Insts)) {
    Register &Cur = Partials[I % NumPartials];
    MI->getOperand(MI->findTiedOperandIdx(0)).setReg(Cur);
    Cur = MI->getOperand(0).getReg();
  }
  // Close the loop of every partial accumulator: its last value in this
  // iteration is its value at the start of the next one.
  Phi.getOperand(Chain.LoopInIdx).setReg(Partials[0]);
  for (unsigned P = 1; P != NumPartials; ++P)
    PartialPhis[P]->getOperand(3).setReg(Partials[P]);

  // Add up the partial sums after the loop, and use the sum wherever the
  // final value of the accumulator was used outside the loop.
  Register Sum =
      buildSum(Chain.Kind, Partials, NewExit, NewExit.getFirstTerminator(),
               LastMI.getDebugLoc(), Flags);
  MRI->constrainRegClass(Sum, MRI->getRegClass(LastR));
  for (MachineOperand &MO : make_early_inc_range(MRI->use_operands(LastR))) {
    MachineBasicBlock *UseMBB = MO.getParent()->getParent();
    if (UseMBB != &Header && UseMBB != &NewExit)
      MO.setReg(Sum);
  }
  // The partial sums are now also used after the loop.
  for (Register R : Partials)
    MRI->clearKillFlags(R);

  LLVM_DEBUG(dbgs() << "  Expanded the accumulator " << printReg(PhiR)
                    << " into " << Partials.size() << " partial sums\n");
}

/// Estimate how many packets one iteration of \p MBB needs because of the
/// processor's resources alone. This is the resource-constrained minimum
/// initiation interval (ResMII) that the machine pipeliner computes: the
/// instructions are packed greedily into packets, the ones that can go into
/// the fewest slots first.
unsigned
HexagonAccVariableExpansion::estimateResMII(MachineBasicBlock &MBB) const {
  const InstrItineraryData *IID = HST->getInstrItineraryData();
  auto NumUnits = [IID](const MachineInstr *MI) {
    const InstrStage *IS = IID->beginStage(MI->getDesc().getSchedClass());
    return llvm::popcount(IS->getUnits());
  };

  SmallVector<MachineInstr *, 32> Insts;
  for (MachineInstr &MI : MBB)
    if (!MI.isTerminator() && !HII->isZeroCost(MI.getOpcode()) &&
        !MI.isMetaInstruction())
      Insts.push_back(&MI);
  llvm::stable_sort(Insts, [&](const MachineInstr *A, const MachineInstr *B) {
    return NumUnits(A) < NumUnits(B);
  });

  SmallVector<std::unique_ptr<DFAPacketizer>, 8> Packets;
  for (MachineInstr *MI : Insts) {
    auto It = find_if(Packets, [MI](const std::unique_ptr<DFAPacketizer> &P) {
      return P->canReserveResources(*MI);
    });
    if (It == Packets.end()) {
      Packets.emplace_back(HII->CreateTargetScheduleState(*HST));
      It = std::prev(Packets.end());
      // An instruction that no packet can take still needs one of its own.
      if (!(*It)->canReserveResources(*MI))
        continue;
    }
    (*It)->reserveResources(*MI);
  }
  return std::max<unsigned>(Packets.size(), 1);
}

/// Return the length of the recurrence that the accumulator forms: the sum of
/// the latencies along the chain and back to its start through the PHI. The
/// latencies are computed the way the scheduler and the machine pipeliner see
/// them (including the adjustment for back-to-back scheduling), so that they
/// can be compared with estimateResMII.
unsigned
HexagonAccVariableExpansion::getChainLatency(const AccChain &Chain) const {
  const InstrItineraryData *IID = HST->getInstrItineraryData();
  unsigned Latency = 0;
  for (auto [I, Def] : enumerate(Chain.Insts)) {
    MachineInstr *Use = Chain.Insts[(I + 1) % Chain.Insts.size()];
    unsigned L =
        HII->getOperandLatency(IID, *Def, 0, *Use, Use->findTiedOperandIdx(0))
            .value_or(1);
    Latency += std::max(HST->updateLatency(*Def, *Use, false, L), 1);
  }
  return Latency;
}

bool HexagonAccVariableExpansion::processLoop(MachineLoop &L) {
  bool Changed = false;
  for (MachineLoop *Inner : L)
    Changed |= processLoop(*Inner);

  // Only single-block loops are handled: all the accumulating instructions
  // execute in every iteration.
  if (L.getNumBlocks() != 1)
    return Changed;

  MachineBasicBlock *Header = L.getHeader();
  MachineBasicBlock *Preheader = L.getLoopPreheader();
  MachineBasicBlock *Exit = L.getExitBlock();
  if (!Preheader || !Exit || !Header->canSplitCriticalEdge(Exit, &MLI))
    return Changed;

  // Splitting an accumulator only helps when its recurrence is longer than
  // what the loop's resources allow anyway. Split it into just enough partial
  // accumulators to bring the recurrence down to that bound: every extra one
  // only adds register pressure. With a recurrence that is no longer than the
  // bound, the split cannot shorten the loop and leaves it alone.
  SmallVector<AccChain, 2> Chains;
  unsigned ResMII = 0;
  for (MachineInstr &Phi : Header->phis()) {
    AccChain Chain;
    if (!findChain(Phi, Chain))
      continue;
    if (!ResMII)
      ResMII = estimateResMII(*Header);
    unsigned Latency = getChainLatency(Chain);
    Chain.NumPartials =
        std::min<unsigned>({unsigned(Chain.Insts.size()), MaxPartials,
                            unsigned(divideCeil(Latency, ResMII))});
    LLVM_DEBUG(
        dbgs() << "  Accumulator " << printReg(Phi.getOperand(0).getReg())
               << ": " << Chain.Insts.size() << " instructions, "
               << "recurrence " << Latency << " cycles, ResMII " << ResMII
               << ", " << Chain.NumPartials << " partial accumulator(s)\n");
    if (Chain.NumPartials >= 2)
      Chains.push_back(std::move(Chain));
  }
  if (Chains.empty())
    return Changed;

  LLVM_DEBUG(dbgs() << "Loop " << printMBBReference(*Header) << ": found "
                    << Chains.size() << " accumulator chain(s)\n");

  // The partial sums are added in a new block on the exit edge, where the
  // loop has completed but no other path joins yet.
  MachineBasicBlock *NewExit = Header->SplitCriticalEdge(
      Exit,
      MachineBasicBlock::SplitCriticalEdgeAnalyses{nullptr, nullptr, &MLI});
  assert(NewExit && "canSplitCriticalEdge promised a new block");

  for (AccChain &Chain : Chains)
    expandChain(Chain, *Preheader, *NewExit);
  return true;
}

bool HexagonAccVariableExpansion::run(MachineFunction &MF) {
  HST = &MF.getSubtarget<HexagonSubtarget>();
  HII = HST->getInstrInfo();
  MRI = &MF.getRegInfo();
  MaxPartials = HST->getCLOpts().acc_var_max_partials;
  StrictFP = MF.getFunction().hasFnAttribute(Attribute::StrictFP);

  // The transformation adds instructions before and after the loop.
  if (MF.getFunction().hasOptSize())
    return false;

  LLVM_DEBUG(dbgs() << "********** Hexagon Accumulator Variable Expansion: "
                    << MF.getName() << " **********\n");
  bool Changed = false;
  for (MachineLoop *L : MLI)
    Changed |= processLoop(*L);
  return Changed;
}

namespace {

class HexagonAccVariableExpansionLegacy : public MachineFunctionPass {
public:
  static char ID;

  HexagonAccVariableExpansionLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "Hexagon Accumulator Variable Expansion";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<MachineLoopInfoWrapperPass>();
    // The new exit blocks are added to MachineLoopInfo when they are created.
    AU.addPreserved<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setIsSSA();
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (skipFunction(MF.getFunction()))
      return false;
    MachineLoopInfo &MLI = getAnalysis<MachineLoopInfoWrapperPass>().getLI();
    return HexagonAccVariableExpansion(MLI).run(MF);
  }
};

} // end anonymous namespace

char HexagonAccVariableExpansionLegacy::ID = 0;

INITIALIZE_PASS_BEGIN(HexagonAccVariableExpansionLegacy, DEBUG_TYPE,
                      "Hexagon Accumulator Variable Expansion", false, false)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_END(HexagonAccVariableExpansionLegacy, DEBUG_TYPE,
                    "Hexagon Accumulator Variable Expansion", false, false)

FunctionPass *llvm::createHexagonAccVariableExpansionLegacyPass() {
  return new HexagonAccVariableExpansionLegacy();
}

PreservedAnalyses
HexagonAccVariableExpansionPass::run(MachineFunction &MF,
                                     MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  MachineLoopInfo &MLI = MFAM.getResult<MachineLoopAnalysis>(MF);
  if (!HexagonAccVariableExpansion(MLI).run(MF))
    return PreservedAnalyses::all();
  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserve<MachineLoopAnalysis>();
  return PA;
}
