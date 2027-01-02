//===-- AMDGPUCoExecInfo.cpp - Co-execution info ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// WMMA co-execution hazard windows shared by the hazard recognizer and the
/// pre-RA anti-hints.
///
//===----------------------------------------------------------------------===//

#include "AMDGPUCoExecInfo.h"
#include "GCNSubtarget.h"
#include "llvm/ADT/STLExtras.h"

using namespace llvm;
using namespace llvm::AMDGPU;

// Classify an XDL WMMA into the latency-based hazard categories in
// SPG 4.6.12.1. SWMMAC gets its own categories where its window differs
// from dense WMMA at the same latency.
static unsigned getWMMAHazardInstInCategory(const MachineInstr &MI,
                                            const SIInstrInfo *TII,
                                            const TargetSchedModel &SchedModel,
                                            const GCNSubtarget &ST) {
  assert(TII->isXDLWMMA(MI) && "must be xdl wmma");
  bool IsSWMMAC = SIInstrInfo::isSWMMAC(MI);
  bool IsLowestRateWMMA = ST.hasGFX125xLowestRateWMMA();
  unsigned Category = 0;

  unsigned Latency = SchedModel.computeInstrLatency(&MI);
  switch (Latency) {
  case 4:
    assert(!IsSWMMAC && "no 4-cycle SWMMAC expected");
    Category = 6;
    break;
  case 8:
    Category = IsSWMMAC ? 2 : 0;
    break;
  case 16:
    Category = IsLowestRateWMMA ? 4 : (IsSWMMAC ? 3 : 1);
    break;
  case 32:
    assert(IsLowestRateWMMA && "latency 32 is not expected");
    Category = 5;
    break;
  default:
    llvm_unreachable("unexpected xdl wmma latency");
  } // end switch.

  return Category;
}

unsigned llvm::AMDGPU::getWMMAHazardWaitStates(
    const MachineInstr &Producer, const GCNSubtarget &ST,
    const TargetSchedModel &SchedModel, WMMAHazardConsumer Consumer) {
  const SIInstrInfo *TII = ST.getInstrInfo();
  assert(TII->isXDLWMMA(Producer) && "must be xdl wmma");

  // getCoExecInfo() models dense gfx1250, the only target here that's
  // neither strict nor lowest-rate. For those producers, CDNA5 ISA §7.12.1
  // is exactly the window's VALU-slot count, plus one for an XDL consumer;
  // latency alone can't express it, since it lumps the K=128 shapes in with
  // F16/BF16. Everything else keeps the category table: SWMMAC patterns are
  // missing or shared with dense variants, strict and lowest-rate timings
  // differ, and DS/VMEM anti-hints have no ISA row.
  const WMMAInstInfo *Info = getWMMAInstInfoHelper(Producer.getOpcode());
  if (Consumer != WMMAHazardConsumer::Memory && isGFX1250(ST) &&
      !ST.hasGFX125xLowestRateWMMA() && !ST.hasGFX1250_STRICT() &&
      !SIInstrInfo::isSWMMAC(Producer) && Info &&
      Info->CoExecVariant != WMMAVariant::Unknown) {
    CoExecInfo CoExec = getCoExecInfo(Producer, *TII);
    unsigned NumVALUSlots = count_if(ArrayRef(CoExec.Slots, CoExec.TotalWindow),
                                     [](const CoExecSlotInfo &Slot) {
                                       return any(Slot.Mask & CoExecMask::VALU);
                                     });
    return NumVALUSlots + (Consumer == WMMAHazardConsumer::WMMA);
  }

  static constexpr unsigned WMMAWaitStates[] = {5, 9, 3, 5, 9, 17, 2};
  static constexpr unsigned VALUWaitStates[] = {4, 8, 2, 4, 8, 16, 1};
  unsigned Category =
      getWMMAHazardInstInCategory(Producer, TII, SchedModel, ST);
  return Consumer == WMMAHazardConsumer::WMMA ? WMMAWaitStates[Category]
                                              : VALUWaitStates[Category];
}
