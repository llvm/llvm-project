//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_BBSECTIONS_H
#define LLVM_CODEGEN_BBSECTIONS_H

#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/Support/Compiler.h"

namespace llvm {

class BBSectionsPass : public RequiredPassInfoMixin<BBSectionsPass> {
  bool SplitWithPGO;

public:
  explicit BBSectionsPass(bool SplitWithPGO = false)
      : SplitWithPGO(SplitWithPGO) {}

  LLVM_ABI PreservedAnalyses run(MachineFunction &MF,
                                 MachineFunctionAnalysisManager &MFAM);

  LLVM_ABI void
  printPipeline(raw_ostream &OS,
                function_ref<StringRef(StringRef)> MapClassName2PassName);
};

} // namespace llvm

#endif // LLVM_CODEGEN_BBSECTIONS_H
