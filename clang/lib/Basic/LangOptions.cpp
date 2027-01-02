//===- LangOptions.cpp - C Language Family Language Options ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file defines the LangOptions class.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/LangOptions.h"
#include "clang/Basic/LangStandard.h"
#include "clang/Config/config.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cmath>

using namespace clang;

LangOptions::LangOptions() : LangStd(LangStandard::lang_unspecified) {
#define LANGOPT(Name, Bits, Default, Compatibility, Description) Name = Default;
#define ENUM_LANGOPT(Name, Type, Bits, Default, Compatibility, Description)    \
  set##Name(Default);
#include "clang/Basic/LangOptions.def"
}

void LangOptions::resetNonModularOptions() {
#define LANGOPT(Name, Bits, Default, Compatibility, Description)               \
  if constexpr (CompatibilityKind::Compatibility == CompatibilityKind::Benign) \
    Name = Default;
#define ENUM_LANGOPT(Name, Type, Bits, Default, Compatibility, Description)    \
  if constexpr (CompatibilityKind::Compatibility == CompatibilityKind::Benign) \
    Name = static_cast<unsigned>(Default);
#include "clang/Basic/LangOptions.def"

  // Reset "benign" options with implied values (Options.td ImpliedBy relations)
  // rather than their defaults. This avoids unexpected combinations and
  // invocations that cannot be round-tripped to arguments.
  // FIXME: we should derive this automatically from ImpliedBy in tablegen.
  AllowFPReassoc = UnsafeFPMath;
  NoHonorInfs = FastMath;
  NoHonorNaNs = FastMath;

  // These options do not affect AST generation.
  NoSanitizeFiles.clear();
  XRayAlwaysInstrumentFiles.clear();
  XRayNeverInstrumentFiles.clear();

  CurrentModule.clear();
  IsHeaderFile = false;
}

bool LangOptions::isNoBuiltinFunc(StringRef FuncName) const {
  for (unsigned i = 0, e = NoBuiltinFuncs.size(); i != e; ++i)
    if (FuncName == NoBuiltinFuncs[i])
      return true;
  return false;
}

VersionTuple LangOptions::getOpenCLVersionTuple() const {
  const int Ver = OpenCLCPlusPlus ? OpenCLCPlusPlusVersion : OpenCLVersion;
  if (OpenCLCPlusPlus && Ver != 100)
    return VersionTuple(Ver / 100);
  return VersionTuple(Ver / 100, (Ver % 100) / 10);
}

unsigned LangOptions::getOpenCLCompatibleVersion() const {
  if (!OpenCLCPlusPlus)
    return OpenCLVersion;
  if (OpenCLCPlusPlusVersion == 100)
    return 200;
  if (OpenCLCPlusPlusVersion == 202100)
    return 300;
  llvm_unreachable("Unknown OpenCL version");
}

void LangOptions::remapPathPrefix(SmallVectorImpl<char> &Path) const {
  for (const auto &Entry : MacroPrefixMap)
    if (llvm::sys::path::replace_path_prefix(Path, Entry.first, Entry.second))
      break;
}

std::string LangOptions::getOpenCLVersionString() const {
  std::string Result;
  {
    llvm::raw_string_ostream Out(Result);
    Out << (OpenCLCPlusPlus ? "C++ for OpenCL" : "OpenCL C") << " version "
        << getOpenCLVersionTuple().getAsString();
  }
  return Result;
}

void LangOptions::setLangDefaults(LangOptions &Opts, Language Lang,
                                  const llvm::Triple &T,
                                  std::vector<std::string> &Includes,
                                  LangStandard::Kind LangStd) {
  // Set some properties which depend solely on the input kind; it would be nice
  // to move these to the language standard, and have the driver resolve the
  // input kind + language standard.
  //
  // FIXME: Perhaps a better model would be for a single source file to have
  // multiple language standards (C / C++ std, ObjC std, OpenCL std, OpenMP std)
  // simultaneously active?
  if (Lang == Language::Asm) {
    Opts.AsmPreprocessor = 1;
  } else if (Lang == Language::ObjC || Lang == Language::ObjCXX) {
    Opts.ObjC = 1;
  }

  if (LangStd == LangStandard::lang_unspecified)
    LangStd = getDefaultLanguageStandard(Lang, T);
  const LangStandard &Std = LangStandard::getLangStandardForKind(LangStd);
  Opts.LangStd = LangStd;
  Opts.LineComment = Std.hasLineComments();
  Opts.C99 = Std.isC99();
  Opts.C11 = Std.isC11();
  Opts.C17 = Std.isC17();
  Opts.C23 = Std.isC23();
  Opts.C2y = Std.isC2y();
  Opts.CPlusPlus = Std.isCPlusPlus();
  Opts.CPlusPlus11 = Std.isCPlusPlus11();
  Opts.CPlusPlus14 = Std.isCPlusPlus14();
  Opts.CPlusPlus17 = Std.isCPlusPlus17();
  Opts.CPlusPlus20 = Std.isCPlusPlus20();
  Opts.CPlusPlus23 = Std.isCPlusPlus23();
  Opts.CPlusPlus26 = Std.isCPlusPlus26();
  Opts.CPlusPlus29 = Std.isCPlusPlus29();
  Opts.GNUMode = Std.isGNUMode();
  Opts.GNUCVersion = 0;
  Opts.HexFloats = Std.hasHexFloats();
  Opts.WChar = Std.isCPlusPlus();
  Opts.Digraphs = Std.hasDigraphs();
  Opts.RawStringLiterals = Std.hasRawStringLiterals();
  Opts.AllowLiteralDigitSeparator = Std.allowLiteralDigitSeparator();
  Opts.HLSL = Lang == Language::HLSL;
  if (Opts.HLSL) {
    if (Opts.IncludeDefaultHeader)
      Includes.push_back("hlsl.h");
    // Set maximum matrix dimension to 4 for HLSL
    Opts.MaxMatrixDimension = 4;
    // Set default fp contract mode to fast
    Opts.setDefaultFPContractMode(LangOptions::FPM_Fast);
  }

  // Set OpenCL Version.
  Opts.OpenCL = Std.isOpenCL();
  switch (LangStd) {
  case LangStandard::lang_opencl10:
    Opts.OpenCLVersion = 100;
    break;
  case LangStandard::lang_opencl11:
    Opts.OpenCLVersion = 110;
    break;
  case LangStandard::lang_opencl12:
    Opts.OpenCLVersion = 120;
    break;
  case LangStandard::lang_opencl20:
    Opts.OpenCLVersion = 200;
    break;
  case LangStandard::lang_opencl30:
    Opts.OpenCLVersion = 300;
    break;
  case LangStandard::lang_opencl31:
    Opts.OpenCLVersion = 310;
    break;
  case LangStandard::lang_openclcpp10:
    Opts.OpenCLCPlusPlusVersion = 100;
    break;
  case LangStandard::lang_openclcpp2021:
    Opts.OpenCLCPlusPlusVersion = 202100;
    break;
  case LangStandard::lang_hlsl2015:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_2015;
    break;
  case LangStandard::lang_hlsl2016:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_2016;
    break;
  case LangStandard::lang_hlsl2017:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_2017;
    break;
  case LangStandard::lang_hlsl2018:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_2018;
    break;
  case LangStandard::lang_hlsl2021:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_2021;
    break;
  case LangStandard::lang_hlsl202x:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_202x;
    break;
  case LangStandard::lang_hlsl202y:
    Opts.HLSLVersion = (unsigned)LangOptions::HLSL_202y;
    break;
  default:
    break;
  }

  // OpenCL has some additional defaults.
  if (Opts.OpenCL) {
    Opts.AltiVec = 0;
    Opts.ZVector = 0;
    Opts.setDefaultFPContractMode(LangOptions::FPM_On);
    Opts.OpenCLCPlusPlus = Opts.CPlusPlus;
    Opts.OpenCLPipes = Opts.getOpenCLCompatibleVersion() == 200;
    Opts.OpenCLGenericAddressSpace = Opts.getOpenCLCompatibleVersion() == 200;

    // Include default header file for OpenCL.
    if (Opts.IncludeDefaultHeader) {
      if (Opts.DeclareOpenCLBuiltins) {
        // Only include base header file for builtin types and constants.
        Includes.push_back("opencl-c-base.h");
      } else {
        Includes.push_back("opencl-c.h");
      }
    }
  }

  Opts.HIP = Lang == Language::HIP;
  Opts.CUDA = Lang == Language::CUDA || Opts.HIP;
  if (Opts.HIP) {
    Opts.setDefaultFPContractMode(LangOptions::FPM_FastHonorPragmas);
  } else if (Opts.CUDA) {
    if (T.isSPIRV()) {
      // Emit OpenCL version metadata in LLVM IR when targeting SPIR-V.
      Opts.OpenCLVersion = 200;
    }
    // Allow fuse across statements disregarding pragmas.
    Opts.setDefaultFPContractMode(LangOptions::FPM_Fast);
  }

  // OpenCL, C++ and C23 have bool, true, false keywords.
  Opts.Bool = Opts.OpenCL || Opts.CPlusPlus || Opts.C23;

  // OpenCL and HLSL have half keyword
  Opts.Half = Opts.OpenCL || Opts.HLSL;

  Opts.PreserveVec3Type = Opts.HLSL;
}

unsigned FPOptions::encodeFPAccuracy(float ULPs) {
  assert(ULPs >= 0.0f && std::isfinite(ULPs) && "invalid accuracy");
  if (ULPs < 0.5f)
    return FPAccuracyZeroULP;

  // With ULPs = F * 2^Exp and F in [0.5, 1), the significand 4 + (K & 3) is
  // F * 8 rounded down, and the exponent K >> 2 is Exp.
  int Exp;
  float F = std::frexp(ULPs, &Exp);
  unsigned Code = 2 + 4 * Exp + (static_cast<unsigned>(F * 8) - 4);
  return std::min(Code, FPAccuracyMaxCode);
}

std::optional<float> FPOptions::decodeFPAccuracy(unsigned Code) {
  assert(Code <= FPAccuracyMaxCode && "invalid accuracy code");
  if (Code == FPAccuracyUnspecified)
    return std::nullopt;
  if (Code == FPAccuracyZeroULP)
    return 0.0f;
  unsigned K = Code - 2;
  return std::ldexp(static_cast<float>(4 + (K & 3)),
                    static_cast<int>(K >> 2) - 3);
}

void FPOptions::printFPAccuracy(raw_ostream &OS, unsigned Code) {
  std::optional<float> ULPs = decodeFPAccuracy(Code);
  if (!ULPs) {
    OS << "default";
    return;
  }

  SmallString<16> Str;
  llvm::APFloat(*ULPs).toString(Str);
  OS << Str;
}

FPOptions FPOptions::defaultWithoutTrailingStorage(const LangOptions &LO) {
  FPOptions result(LO);
  return result;
}

FPOptionsOverride FPOptions::getChangesSlow(const FPOptions &Base) const {
  FPOptions::storage_type OverrideMask = 0;
#define FP_OPTION(NAME, TYPE, WIDTH, PREVIOUS)                                 \
  if (get##NAME() != Base.get##NAME())                                         \
    OverrideMask |= NAME##Mask;
#include "clang/Basic/FPOptions.def"
  return FPOptionsOverride(*this, OverrideMask);
}

LLVM_DUMP_METHOD void FPOptions::dump() {
#define FP_OPTION(NAME, TYPE, WIDTH, PREVIOUS)                                 \
  if (NAME##Mask != FPAccuracyMask)                                            \
    llvm::errs() << "\n " #NAME " " << get##NAME();
#include "clang/Basic/FPOptions.def"
  llvm::errs() << "\n FPAccuracy ";
  printFPAccuracy(llvm::errs(), getFPAccuracy());
  llvm::errs() << "\n";
}

LLVM_DUMP_METHOD void FPOptionsOverride::dump() {
#define FP_OPTION(NAME, TYPE, WIDTH, PREVIOUS)                                 \
  if (has##NAME##Override() &&                                                 \
      FPOptions::NAME##Mask != FPOptions::FPAccuracyMask)                      \
    llvm::errs() << "\n " #NAME " Override is " << get##NAME##Override();
#include "clang/Basic/FPOptions.def"
  if (hasFPAccuracyOverride()) {
    llvm::errs() << "\n FPAccuracy Override is ";
    FPOptions::printFPAccuracy(llvm::errs(), getFPAccuracyOverride());
  }

  llvm::errs() << "\n";
}

std::optional<uint32_t> LangOptions::getCPlusPlusLangStd() const {
  if (!CPlusPlus)
    return std::nullopt;

  LangStandard::Kind Std;
  if (CPlusPlus29)
    Std = LangStandard::lang_cxx29;
  else if (CPlusPlus26)
    Std = LangStandard::lang_cxx26;
  else if (CPlusPlus23)
    Std = LangStandard::lang_cxx23;
  else if (CPlusPlus20)
    Std = LangStandard::lang_cxx20;
  else if (CPlusPlus17)
    Std = LangStandard::lang_cxx17;
  else if (CPlusPlus14)
    Std = LangStandard::lang_cxx14;
  else if (CPlusPlus11)
    Std = LangStandard::lang_cxx11;
  else
    Std = LangStandard::lang_cxx98;

  return LangStandard::getLangStandardForKind(Std).getVersion();
}

std::optional<uint32_t> LangOptions::getCLangStd() const {
  LangStandard::Kind Std;
  if (C2y)
    Std = LangStandard::lang_c2y;
  else if (C23)
    Std = LangStandard::lang_c23;
  else if (C17)
    Std = LangStandard::lang_c17;
  else if (C11)
    Std = LangStandard::lang_c11;
  else if (C99)
    Std = LangStandard::lang_c99;
  else if (!GNUMode && Digraphs)
    Std = LangStandard::lang_c94;
  else
    return std::nullopt;

  return LangStandard::getLangStandardForKind(Std).getVersion();
}

LLVM_DUMP_METHOD void AtomicOptions::dump() const {
  llvm::errs() << "\n remote_memory: " << remote_memory
               << "\n fine_grained_memory: " << fine_grained_memory
               << "\n ignore_denormal_mode: " << ignore_denormal_mode << "\n";
}
