//===- FrontendOptions.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Frontend/FrontendOptions.h"
#include "clang/Basic/LangStandard.h"
#include "clang/Config/config.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"

using namespace clang;

InputKind FrontendOptions::getInputKindForExtension(StringRef Extension) {
  return llvm::StringSwitch<InputKind>(Extension)
      .Cases({"ast", "pcm"},
             InputKind(Language::Unknown, InputKind::Precompiled))
      .Case("c", Language::C)
      .Cases({"S", "s"}, Language::Asm)
      .Case("i", InputKind(Language::C).getPreprocessed())
      .Case("ii", InputKind(Language::CXX).getPreprocessed())
      .Case("cui", InputKind(Language::CUDA).getPreprocessed())
      .Case("m", Language::ObjC)
      .Case("mi", InputKind(Language::ObjC).getPreprocessed())
      .Cases({"mm", "M"}, Language::ObjCXX)
      .Case("mii", InputKind(Language::ObjCXX).getPreprocessed())
      .Cases({"C", "cc", "cp"}, Language::CXX)
      .Cases({"cpp", "CPP", "c++", "cxx", "hpp", "hxx"}, Language::CXX)
      .Case("cppm", Language::CXX)
      .Cases({"iim", "iih"}, InputKind(Language::CXX).getPreprocessed())
      .Case("cl", Language::OpenCL)
      .Case("clcpp", Language::OpenCLCXX)
      .Cases({"cu", "cuh"}, Language::CUDA)
      .Case("hip", Language::HIP)
      .Cases({"ll", "bc"}, Language::LLVM_IR)
      .Case("hlsl", Language::HLSL)
      .Cases({"cir", "cirbc"}, Language::CIR)
      .Default(Language::Unknown);
}

bool FrontendOptions::issuesClangIRAnalysisWarning(
    ClangIRAnalysisWarning W) const {
  if (!CLANG_ENABLE_CIR || !UseClangIRPipeline ||
      llvm::none_of(ClangIRAnalysisWarnings, [&](StringRef Spelling) {
        return parseClangIRAnalysisWarning(Spelling) == W;
      }))
    return false;
  // With -fclangir, these actions run the ClangIR frontend actions (see
  // CreateFrontendBaseAction).
  switch (ProgramAction) {
  case frontend::EmitAssembly:
  case frontend::EmitBC:
  case frontend::EmitCIR:
  case frontend::EmitCIRBC:
  case frontend::EmitLLVM:
  case frontend::EmitObj:
    return true;
  default:
    return false;
  }
}
