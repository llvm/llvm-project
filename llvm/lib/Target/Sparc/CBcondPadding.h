//===-- CBcondPadding.h - Pad CBcond branches followed by another branch --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the SPARC pass of CBcondPadding.
//
// From OSA2011, §7.17 Compare and Branch:
// For optimal performance, CBcond should not be the next sequential instruction
// executed after any other control transfer instruction (including another
// CBcond).
//
// Practical testing also shows that there's a small improvement too for padding
// CBcond's that are followed by another CTI.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_SPARC_CBCOND_PADDING_H
#define LLVM_LIB_TARGET_SPARC_CBCOND_PADDING_H

#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/Pass.h"

namespace llvm {

class LLVM_LIBRARY_VISIBILITY SparcCBcondPaddingLegacy
    : public MachineFunctionPass {
public:
  static char ID;

  SparcCBcondPaddingLegacy();
  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override { return "CBcond padding"; };

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_SPARC_CBCOND_PADDING_H
