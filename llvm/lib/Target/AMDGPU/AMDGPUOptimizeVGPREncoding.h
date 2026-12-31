//===- AMDGPUOptimizeVGPREncoding.h -----------------------------*- C++- *-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUOPTIMIZEVGPRENCODING_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUOPTIMIZEVGPRENCODING_H

#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {
class AMDGPUOptimizeVGPREncodingPass
    : public OptionalPassInfoMixin<AMDGPUOptimizeVGPREncodingPass> {
public:
  /// \p PostRASchedEnabled indicates whether the post-RA machine scheduler
  /// is part of the pass pipeline.
  AMDGPUOptimizeVGPREncodingPass(bool PostRASchedEnabled = false)
      : PostRASchedEnabled(PostRASchedEnabled) {}

  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

private:
  bool PostRASchedEnabled;
};
} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUOPTIMIZEVGPRENCODING_H
