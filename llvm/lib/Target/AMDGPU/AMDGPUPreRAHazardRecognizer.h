//===- AMDGPUPreRAHazardRecognizer.h ----------------------------*- C++- *-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUPRERAHAZARDRECOGNIZER_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUPRERAHAZARDRECOGNIZER_H

#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

class AMDGPUPreRAHazardRecognizerPass
    : public RequiredPassInfoMixin<AMDGPUPreRAHazardRecognizerPass> {
public:
  AMDGPUPreRAHazardRecognizerPass() = default;
  PreservedAnalyses run(MachineFunction &, MachineFunctionAnalysisManager &);
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUPRERAHAZARDRECOGNIZER_H
