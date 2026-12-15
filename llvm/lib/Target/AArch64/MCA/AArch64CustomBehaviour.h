//===-------------------- AArch64CustomBehaviour.h --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
///
/// This file defines the AArch64CustomBehaviour class, used by llvm-mca for the
/// timings of AArch64 cores that the scheduling model cannot express.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AARCH64_MCA_AARCH64CUSTOMBEHAVIOUR_H
#define LLVM_LIB_TARGET_AARCH64_MCA_AARCH64CUSTOMBEHAVIOUR_H

#include "llvm/ADT/DenseSet.h"
#include "llvm/MCA/CustomBehaviour.h"

namespace llvm {
namespace mca {

class AArch64CustomBehaviour : public CustomBehaviour {
  bool IsCortexA53;
  /// The source indices of the multiply-accumulates that issued one cycle
  /// after the producer of their accumulator.
  DenseSet<unsigned> Early;

  /// Whether the Cortex-A53 forwards the accumulator from the instruction at
  /// source index \p From to the one at \p To.
  bool forwardsA53Accumulator(unsigned From, unsigned To) const;

public:
  AArch64CustomBehaviour(const MCSubtargetInfo &STI, const SourceMgr &SrcMgr,
                         const MCInstrInfo &MCII);

  ~AArch64CustomBehaviour() override = default;

  /// Cortex-A53: a multiply-accumulate result reaches the accumulator of the
  /// next multiply-accumulate early only if at most one issue slot is used
  /// between the two; otherwise it is read three cycles after the producer.
  unsigned checkCustomHazard(ArrayRef<InstRef> IssuedInst,
                             const InstRef &IR) override;
};

} // namespace mca
} // namespace llvm

#endif // LLVM_LIB_TARGET_AARCH64_MCA_AARCH64CUSTOMBEHAVIOUR_H
