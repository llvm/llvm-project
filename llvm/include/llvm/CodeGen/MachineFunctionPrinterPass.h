//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_MACHINEFUNCTIONPRINTERPASS_H
#define LLVM_CODEGEN_MACHINEFUNCTIONPRINTERPASS_H

#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

namespace llvm {

class MachineFunctionPrinterPass
    : public RequiredPassInfoMixin<MachineFunctionPrinterPass> {
  raw_ostream &OS;
  const std::string Banner;

public:
  LLVM_ABI MachineFunctionPrinterPass();

  MachineFunctionPrinterPass(raw_ostream &OS, const std::string &Banner)
      : OS(OS), Banner(Banner) {}

  LLVM_ABI PreservedAnalyses
  run(MachineFunction &MachineFunction,
      MachineFunctionAnalysisManager &MachineFunctionAM);
};

} // namespace llvm

#endif // LLVM_CODEGEN_MACHINEFUNCTIONPRINTERPASS_H
