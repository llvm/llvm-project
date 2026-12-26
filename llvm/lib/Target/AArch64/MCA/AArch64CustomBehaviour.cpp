//===------------------- AArch64CustomBehaviour.cpp -------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
///
/// This file implements the AArch64CustomBehaviour class.
///
//===----------------------------------------------------------------------===//

#include "AArch64CustomBehaviour.h"
#include "MCTargetDesc/AArch64MCTargetDesc.h"
#include "TargetInfo/AArch64TargetInfo.h"
#include "llvm-c/Visibility.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"

namespace llvm {
namespace mca {

AArch64CustomBehaviour::AArch64CustomBehaviour(const MCSubtargetInfo &STI,
                                               const SourceMgr &SrcMgr,
                                               const MCInstrInfo &MCII)
    : CustomBehaviour(STI, SrcMgr, MCII),
      IsCortexA53(STI.getCPU() == "cortex-a53") {}

// The Cortex-A53 forwards a multiply-accumulate result to the accumulator of
// the next multiply-accumulate only if at most one issue slot is used between
// the two, as AArch64_MC::getA53MACForwardingSlots counts them. A forwarded
// consumer then issues one cycle after its producer, as the model gives it,
// but only if the producer did not issue that way itself: the accumulate
// stage takes the next link three cycles later, which keeps a chain at two
// cycles per link. Without the forwarding the accumulator is also read three
// cycles after the producer issued.
unsigned AArch64CustomBehaviour::checkCustomHazard(ArrayRef<InstRef> IssuedInst,
                                                   const InstRef &IR) {
  if (!IsCortexA53)
    return 0;
  const Instruction &IS = *IR.getInstruction();
  if (!AArch64_MC::isA53AccumulatingMAC(IS.getOpcode()))
    return 0;
  const unsigned To = IR.getSourceIndex();
  Early.erase(To);
  ArrayRef<SourceMgr::UniqueInst> Insts = SrcMgr.getInstructions();
  const unsigned N = Insts.size();
  for (const ReadState &RS : IS.getUses()) {
    // The accumulator is operand 3 of MADD/MSUB and of the widening forms.
    if (RS.getDescriptor().OpIndex != 3)
      continue;
    // The producer is the last instruction before in program order that
    // writes the accumulator.
    unsigned From = To;
    for (unsigned D = 1; D <= N && D <= To && From == To; ++D)
      for (const WriteState &WS : Insts[(To - D) % N]->getDefs())
        if (WS.getRegisterID() == RS.getRegisterID())
          From = To - D;
    if (From == To ||
        !AArch64_MC::isA53AccumulatingMAC(Insts[From % N]->getOpcode()))
      return 0;
    for (const InstRef &P : reverse(IssuedInst)) {
      if (P.getSourceIndex() != From)
        continue;
      for (const WriteState &WS : P.getInstruction()->getDefs()) {
        if (WS.getRegisterID() != RS.getRegisterID())
          continue;
        if (forwardsA53Accumulator(From, To) && !Early.contains(From)) {
          Early.insert(To);
          return 0;
        }
        int Elapsed = int(WS.getLatency()) - WS.getCyclesLeft();
        return Elapsed < 3 ? 3 - Elapsed : 0;
      }
    }
    // Not in flight: the producer has completed, or it issues in this cycle
    // and the multiply unit keeps the consumer for the next one.
    return 0;
  }
  return 0;
}

bool AArch64CustomBehaviour::forwardsA53Accumulator(unsigned From,
                                                    unsigned To) const {
  ArrayRef<SourceMgr::UniqueInst> Insts = SrcMgr.getInstructions();
  const unsigned N = Insts.size();
  // A loop of one link: the back edge is always more than one slot.
  if (From % N == To % N)
    return false;
  unsigned Slots = 0;
  for (unsigned I = From + 1; I != To && Slots < 2; ++I) {
    const Instruction &IS = *Insts[I % N];
    Slots += AArch64_MC::getA53MACForwardingSlots(
        MCII.get(IS.getOpcode()), STI,
        *STI.getSchedModel().getSchedClassDesc(IS.getDesc().SchedClassID));
  }
  return Slots < 2;
}

} // namespace mca
} // namespace llvm

using namespace llvm;

static mca::CustomBehaviour *
createAArch64CustomBehaviour(const MCSubtargetInfo &STI,
                             const mca::SourceMgr &SrcMgr,
                             const MCInstrInfo &MCII) {
  return new mca::AArch64CustomBehaviour(STI, SrcMgr, MCII);
}

/// Extern function to initialize the targets for the AArch64 backend
extern "C" LLVM_C_ABI void LLVMInitializeAArch64TargetMCA() {
  for (Target *T : {&getTheAArch64leTarget(), &getTheAArch64beTarget(),
                    &getTheAArch64_32Target(), &getTheARM64Target(),
                    &getTheARM64_32Target()})
    TargetRegistry::RegisterCustomBehaviour(*T, createAArch64CustomBehaviour);
}
