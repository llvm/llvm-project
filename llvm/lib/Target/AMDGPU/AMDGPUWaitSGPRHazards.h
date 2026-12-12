//===--- AMDGPUWaitSGPRHazards.h --------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUWAITSGPRHAZARDS_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUWAITSGPRHAZARDS_H

#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

constexpr unsigned getSGPRHazardCullCount(bool IsWave64) {
  return IsWave64 ? 8 : 4;
}

class AMDGPUWaitSGPRHazardsPass
    : public RequiredPassInfoMixin<AMDGPUWaitSGPRHazardsPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUWAITSGPRHAZARDS_H
