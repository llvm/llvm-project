//===---- PPC.cpp - PowerPC-specific CIR CodeGen --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides PowerPC-specific CIR CodeGen logic.
//
//===----------------------------------------------------------------------===//

#include "ABIInfo.h"
#include "TargetInfo.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {

// The classic CodeGen counterparts of these classes only differ from the
// default TargetCodeGenInfo in their ABIInfo (argument/return classification
// and va_arg) and in a few hooks (AIX toc-data and target_clones mangling,
// DWARF EH register sizes). None of these have a TargetCIRGenInfo equivalent
// yet, so the classes below are placeholders that keep the target selection in
// CIRGenModule::getTargetCIRGenInfo() in sync with classic CodeGen.

class AIXTargetCIRGenInfo : public TargetCIRGenInfo {
public:
  AIXTargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<ABIInfo>(cgt)) {}
};

class PPC32TargetCIRGenInfo : public TargetCIRGenInfo {
public:
  PPC32TargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<ABIInfo>(cgt)) {}
};

class PPC64_SVR4_TargetCIRGenInfo : public TargetCIRGenInfo {
public:
  PPC64_SVR4_TargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<ABIInfo>(cgt)) {}
};

class PPC64TargetCIRGenInfo : public TargetCIRGenInfo {
public:
  PPC64TargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<ABIInfo>(cgt)) {}
};

} // namespace

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createAIXTargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<AIXTargetCIRGenInfo>(cgt);
}

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createPPC32TargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<PPC32TargetCIRGenInfo>(cgt);
}

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createPPC64_SVR4_TargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<PPC64_SVR4_TargetCIRGenInfo>(cgt);
}

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createPPC64TargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<PPC64TargetCIRGenInfo>(cgt);
}
