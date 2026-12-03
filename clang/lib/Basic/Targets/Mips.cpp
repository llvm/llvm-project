//===--- Mips.cpp - Implement Mips target feature support -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements Mips TargetInfo objects.
//
//===----------------------------------------------------------------------===//

#include "Mips.h"
#include "clang/Basic/CharInfo.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/MacroBuilder.h"
#include "clang/Basic/TargetBuiltins.h"
#include "llvm/ADT/StringSwitch.h"

using namespace clang;
using namespace clang::targets;

static constexpr int NumBuiltins =
    clang::Mips::LastTSBuiltin - Builtin::FirstTSBuiltin;

static constexpr llvm::StringTable BuiltinStrings =
    CLANG_BUILTIN_STR_TABLE_START
#define BUILTIN CLANG_BUILTIN_STR_TABLE
#include "clang/Basic/BuiltinsMips.def"
    ;

static constexpr auto BuiltinInfos = Builtin::MakeInfos<NumBuiltins>({
#define BUILTIN CLANG_BUILTIN_ENTRY
#define LIBBUILTIN CLANG_LIBBUILTIN_ENTRY
#include "clang/Basic/BuiltinsMips.def"
});

static constexpr llvm::StringLiteral ValidCPUNames[] = {
    {"mips1"},     {"mips2"},      {"mips3"},      {"mips4"},      {"mips5"},
    {"mips32"},    {"mips32r2"},   {"mips32r3"},   {"mips32r5"},   {"mips32r6"},
    {"mips64"},    {"mips64r2"},   {"mips64r3"},   {"mips64r5"},   {"mips64r6"},
    {"octeon"},    {"octeon+"},    {"p5600"},      {"r5900"},      {"i6400"},
    {"i6500"},     {"r2000"},      {"r3000"},      {"lexra"},      {"r6000"},
    {"r4000"},     {"r4400"},      {"r4600"},      {"orion"},      {"r4700"},
    {"vr4300"},    {"loongson2e"}, {"loongson2f"}, {"r8000"},      {"r10000"},
    {"r12000"},    {"r14000"},     {"r16000"},     {"vr5000"},     {"rm7000"},
    {"24kf2_1"},   {"24kf"},       {"24kf1_1"},    {"24kfx"},      {"24kx"},
    {"24kef2_1"},  {"24kef"},      {"24kef1_1"},   {"24kefx"},     {"24kex"},
    {"34kf2_1"},   {"34kf"},       {"34kf1_1"},    {"34kfx"},      {"34kx"},
    {"1004kf2_1"}, {"1004kf"},     {"1004kf1_1"},  {"interaptiv"}, {"74kf2_1"},
    {"74kf"},      {"74kf1_1"},    {"74kfx"},      {"74kx"},       {"74kf3_2"},
    {"5kf"},       {"20kc"},       {"sr71000"},    {"xlp"},        {"p6600"},
    {"4kc"},       {"4km"},        {"4kp"},        {"4ksc"},       {"4kec"},
    {"4kem"},      {"4kep"},       {"4ksd"},       {"m4k"},        {"24kc"},
    {"34kn"},      {"m14k"},       {"m14kc"},      {"24kec"},      {"34kc"},
    {"1004kc"},    {"74kc"},       {"m14ke"},      {"m14kec"},     {"m5100"},
    {"m5101"},     {"5kc"}};

bool MipsTargetInfo::isValidCPUName(StringRef Name) const {
  return llvm::is_contained(ValidCPUNames, Name);
}

void MipsTargetInfo::fillValidCPUList(
    SmallVectorImpl<StringRef> &Values) const {
  Values.append(std::begin(ValidCPUNames), std::end(ValidCPUNames));
}

StringRef MipsTargetInfo::getISAForCPU(StringRef CPU) {
  return llvm::StringSwitch<StringRef>(CPU)
      .Cases({"r2000", "r3000", "lexra"}, "mips1")
      .Case("r6000", "mips2")
      .Cases({"r4000", "r4400", "r4600", "orion", "r4700", "vr4300"}, "mips3")
      .Cases(
          {"r8000", "r10000", "r12000", "r14000", "r16000", "vr5000", "rm7000"},
          "mips4")
      .Cases({"24kf2_1",   "24kf",    "24kf1_1",   "24kfx",      "24kx",
              "24kef2_1",  "24kef",   "24kef1_1",  "24kefx",     "24kex",
              "34kf2_1",   "34kf",    "34kf1_1",   "34kfx",      "34kx",
              "1004kf2_1", "1004kf",  "1004kf1_1", "interaptiv", "74kf2_1",
              "74kf",      "74kf1_1", "74kfx",     "74kx",       "74kf3_2"},
             "mips32r2")
      .Cases({"5kf", "20kc", "sr71000"}, "mips64")
      .Cases({"xlp"}, "mips64r2")
      .Cases({"p6600"}, "mips64r6")
      .Cases({"4kc", "4km", "4kp", "4ksc"}, "mips32")
      .Cases({"4kec", "4kem", "4kep", "4ksd", "m4k", "24kc", "34kn", "m14k",
              "m14kc", "24kec", "34kc", "1004kc", "74kc", "m14ke", "m14kec"},
             "mips32r2")
      .Cases({"m5100", "m5101"}, "mips32r5")
      .Case("5kc", "mips64")
      .Default(CPU);
}

void MipsTargetInfo::setASEsForCPU(StringRef CPU,
                                   llvm::StringMap<bool> &Features) {
  if (llvm::is_contained({"74kf2_1", "74kf", "74kf1_1", "74kfx", "74kx",
                          "74kf3_2", "74kc", "m14ke", "m14kec"},
                         CPU))
    Features["dspr2"] = Features["dsp"] = true;
  else if (llvm::is_contained({"24kef2_1", "24kef", "24kef1_1", "24kefx",
                               "24kex", "34kf2_1", "34kf", "34kf1_1", "34kfx",
                               "34kx", "1004kf2_1", "1004kf", "1004kf1_1",
                               "interaptiv", "24kec", "34kc", "1004kc"},
                              CPU))
    Features["dsp"] = true;
  else if (CPU == "lexra")
    Features["lexra"] = true;
}

// Clang does not expand the features implied by a CPU feature, so p5600,
// i6400, i6500, r5900 and the Loongson 2 CPUs are listed with the ISA they
// imply.
void MipsTargetInfo::setISAFromFeatures(
    const std::vector<std::string> &Features) {
  ISALevel = ISARev = 0;
  for (const auto &Feature : Features) {
    auto [Level, Rev] =
        llvm::StringSwitch<std::pair<unsigned, unsigned>>(Feature)
            .Case("+mips1", {1, 0})
            .Case("+mips2", {2, 0})
            .Cases({"+mips3", "+r5900", "+loongson2e", "+loongson2f"}, {3, 0})
            .Case("+mips4", {4, 0})
            .Case("+mips5", {5, 0})
            .Case("+mips32", {32, 1})
            .Case("+mips32r2", {32, 2})
            .Case("+mips32r3", {32, 3})
            .Cases({"+mips32r5", "+p5600"}, {32, 5})
            .Case("+mips32r6", {32, 6})
            .Case("+mips64", {64, 1})
            .Case("+mips64r2", {64, 2})
            .Case("+mips64r3", {64, 3})
            .Case("+mips64r5", {64, 5})
            .Cases({"+mips64r6", "+i6400", "+i6500"}, {64, 6})
            .Default({0, 0});
    ISALevel = std::max(ISALevel, Level);
    ISARev = std::max(ISARev, Rev);
  }
  if (!ISALevel)
    ISALevel = ABI == "o32" ? 32 : 64;
}

// Like GCC, define Prefix as the quoted CPU name, and Prefix_<CPU> with the
// name in upper case and '+' replaced by 'P'.
static void defineProcessorMacros(MacroBuilder &Builder, StringRef Prefix,
                                  StringRef CPU) {
  Builder.defineMacro(Prefix, "\"" + CPU + "\"");
  std::string Name = (Prefix + "_" + CPU).str();
  for (char &C : Name)
    C = C == '+' ? 'P' : toUppercase(C);
  Builder.defineMacro(Name);
}

void MipsTargetInfo::getTargetDefines(const LangOptions &Opts,
                                      MacroBuilder &Builder) const {
  if (BigEndian) {
    DefineStd(Builder, "MIPSEB", Opts);
    Builder.defineMacro("_MIPSEB");
  } else {
    DefineStd(Builder, "MIPSEL", Opts);
    Builder.defineMacro("_MIPSEL");
  }

  Builder.defineMacro("__mips__");
  Builder.defineMacro("_mips");
  if (Opts.GNUMode)
    Builder.defineMacro("mips");

  // Like GCC, __mips and _MIPS_ISA give the ISA level: 1 to 5 for MIPS I to
  // MIPS V, and 32 or 64 for any revision of MIPS32 or MIPS64.
  Builder.defineMacro("__mips", Twine(ISALevel));
  Builder.defineMacro("_MIPS_ISA", "_MIPS_ISA_MIPS" + Twine(ISALevel));

  if (ABI != "o32") {
    Builder.defineMacro("__mips64");
    Builder.defineMacro("__mips64__");
  }

  // Like GCC, R3000 and R4000 give the register size.
  if (ABI == "o32") {
    DefineStd(Builder, "R3000", Opts);
    Builder.defineMacro("_R3000");
  } else {
    DefineStd(Builder, "R4000", Opts);
    Builder.defineMacro("_R4000");
  }

  // Like GCC, say which language is being compiled.
  if (Opts.AsmPreprocessor) {
    DefineStd(Builder, "LANGUAGE_ASSEMBLY", Opts);
    Builder.defineMacro("_LANGUAGE_ASSEMBLY");
  } else if (Opts.CPlusPlus) {
    Builder.defineMacro("_LANGUAGE_C_PLUS_PLUS");
    Builder.defineMacro("__LANGUAGE_C_PLUS_PLUS");
    Builder.defineMacro("__LANGUAGE_C_PLUS_PLUS__");
  } else {
    DefineStd(Builder, "LANGUAGE_C", Opts);
    Builder.defineMacro("_LANGUAGE_C");
  }
  if (Opts.ObjC && !Opts.AsmPreprocessor) {
    Builder.defineMacro("_LANGUAGE_OBJECTIVE_C");
    Builder.defineMacro("__LANGUAGE_OBJECTIVE_C");
    // GCC defines these for Objective-C++ too.
    DefineStd(Builder, "LANGUAGE_C", Opts);
    Builder.defineMacro("_LANGUAGE_C");
  }

  // __mips_isa_rev is only defined for MIPS32 and MIPS64.
  if (ISARev)
    Builder.defineMacro("__mips_isa_rev", Twine(ISARev));

  if (ABI == "o32") {
    Builder.defineMacro("__mips_o32");
    Builder.defineMacro("_ABIO32", "1");
    Builder.defineMacro("_MIPS_SIM", "_ABIO32");
  } else if (ABI == "n32") {
    Builder.defineMacro("__mips_n32");
    Builder.defineMacro("_ABIN32", "2");
    Builder.defineMacro("_MIPS_SIM", "_ABIN32");
  } else if (ABI == "n64") {
    Builder.defineMacro("__mips_n64");
    Builder.defineMacro("_ABI64", "3");
    Builder.defineMacro("_MIPS_SIM", "_ABI64");
  } else
    llvm_unreachable("Invalid ABI.");

  if (!IsNoABICalls) {
    Builder.defineMacro("__mips_abicalls");
    if (CanUseBSDABICalls)
      Builder.defineMacro("__ABICALLS__");
  }

  Builder.defineMacro("__REGISTER_PREFIX__", "");

  switch (FloatABI) {
  case HardFloat:
    Builder.defineMacro("__mips_hard_float", Twine(1));
    break;
  case SoftFloat:
    Builder.defineMacro("__mips_soft_float", Twine(1));
    break;
  }

  if (IsSingleFloat)
    Builder.defineMacro("__mips_single_float", Twine(1));

  switch (FPMode) {
  case FPXX:
    Builder.defineMacro("__mips_fpr", Twine(0));
    break;
  case FP32:
    Builder.defineMacro("__mips_fpr", Twine(32));
    break;
  case FP64:
    Builder.defineMacro("__mips_fpr", Twine(64));
    break;
}

  if (FPMode == FP64 || IsSingleFloat)
    Builder.defineMacro("_MIPS_FPSET", Twine(32));
  else
    Builder.defineMacro("_MIPS_FPSET", Twine(16));
  if (NoOddSpreg)
    Builder.defineMacro("_MIPS_SPFPSET", Twine(16));
  else
    Builder.defineMacro("_MIPS_SPFPSET", Twine(32));

  if (IsMips16)
    Builder.defineMacro("__mips16", Twine(1));

  if (IsMicromips)
    Builder.defineMacro("__mips_micromips", Twine(1));

  if (IsNan2008)
    Builder.defineMacro("__mips_nan2008", Twine(1));

  if (IsAbs2008)
    Builder.defineMacro("__mips_abs2008", Twine(1));

  switch (DspRev) {
  default:
    break;
  case DSP1:
    Builder.defineMacro("__mips_dsp_rev", Twine(1));
    Builder.defineMacro("__mips_dsp", Twine(1));
    break;
  case DSP2:
    Builder.defineMacro("__mips_dsp_rev", Twine(2));
    Builder.defineMacro("__mips_dspr2", Twine(1));
    Builder.defineMacro("__mips_dsp", Twine(1));
    break;
  }

  if (HasMSA) {
    Builder.defineMacro("__mips_msa", Twine(1));
    Builder.defineMacro("__mips_msa_width", Twine(128));
  }

  // The ISA has the MIPS IV FP instructions: the indexed loads and stores
  // and the four-operand multiply-add.
  bool HasFP4 =
      (ISALevel == 4 || ISALevel == 5 || (ISALevel == 64 && ISARev == 1) ||
       (ISARev >= 2 && ISARev <= 5)) &&
      !IsMips16;
  if (!HasFP4)
    Builder.defineMacro("__mips_no_lxc1_sxc1", Twine(1));
  if (DisableMadd4 || !HasFP4)
    Builder.defineMacro("__mips_no_madd4", Twine(1));

  if (!HasUnalignedAccess)
    Builder.defineMacro("__mips_strict_alignment", Twine(1));

  Builder.defineMacro("_MIPS_SZPTR", Twine(getPointerWidth(LangAS::Default)));
  Builder.defineMacro("_MIPS_SZINT", Twine(getIntWidth()));
  Builder.defineMacro("_MIPS_SZLONG", Twine(getLongWidth()));

  // Clang has no separate -mtune for MIPS, so like GCC without -mtune,
  // _MIPS_TUNE is the same as _MIPS_ARCH.
  defineProcessorMacros(Builder, "_MIPS_ARCH", CPU);
  defineProcessorMacros(Builder, "_MIPS_TUNE", CPU);

  if (StringRef(CPU).starts_with("octeon"))
    Builder.defineMacro("__OCTEON__");

  if (HasLLSC) {
    Builder.defineMacro("__GCC_HAVE_SYNC_COMPARE_AND_SWAP_1");
    Builder.defineMacro("__GCC_HAVE_SYNC_COMPARE_AND_SWAP_2");
    Builder.defineMacro("__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4");

    // 32-bit MIPS processors don't have the necessary lld/scd instructions
    // found in 64-bit processors. In the case of O32 on a 64-bit processor,
    // the instructions exist but using them violates the ABI since they
    // require 64-bit GPRs and O32 only supports 32-bit GPRs.
    if (HasLLDSCD && (ABI == "n32" || ABI == "n64"))
      Builder.defineMacro("__GCC_HAVE_SYNC_COMPARE_AND_SWAP_8");
  }
}

bool MipsTargetInfo::hasFeature(StringRef Feature) const {
  return llvm::StringSwitch<bool>(Feature)
      .Case("mips", true)
      .Case("dsp", DspRev >= DSP1)
      .Case("dspr2", DspRev >= DSP2)
      .Case("fp64", FPMode == FP64)
      .Case("msa", HasMSA)
      .Default(false);
}

llvm::SmallVector<Builtin::InfosShard>
MipsTargetInfo::getTargetBuiltins() const {
  return {{&BuiltinStrings, BuiltinInfos}};
}

unsigned MipsTargetInfo::getUnwindWordWidth() const {
  return llvm::StringSwitch<unsigned>(ABI)
      .Case("o32", 32)
      .Case("n32", 64)
      .Case("n64", 64)
      .Default(getPointerWidth(LangAS::Default));
}

bool MipsTargetInfo::validateTarget(DiagnosticsEngine &Diags) const {
  // microMIPS64R6 backend was removed.
  if (getTriple().isMIPS64() && IsMicromips && (ABI == "n32" || ABI == "n64")) {
    Diags.Report(diag::err_target_unsupported_cpu_for_micromips) << CPU;
    return false;
  }

  // 64-bit ABI's require 64-bit CPU's.
  if (!processorSupportsGPR64() && (ABI == "n32" || ABI == "n64")) {
    Diags.Report(diag::err_target_unsupported_abi) << ABI << CPU;
    return false;
  }

  // -fpxx is valid only for the o32 ABI
  if (FPMode == FPXX && (ABI == "n32" || ABI == "n64")) {
    Diags.Report(diag::err_unsupported_abi_for_opt) << "-mfpxx" << "o32";
    return false;
  }

  // -mfp32 and n32/n64 ABIs are incompatible
  if (FPMode != FP64 && FPMode != FPXX && !IsSingleFloat &&
      (ABI == "n32" || ABI == "n64")) {
    Diags.Report(diag::err_opt_not_valid_with_opt) << "-mfpxx" << CPU;
    return false;
  }
  // Mips revision 6 and -mfp32 are incompatible
  if (FPMode != FP64 && FPMode != FPXX && ISARev == 6) {
    Diags.Report(diag::err_opt_not_valid_with_opt) << "-mfp32" << CPU;
    return false;
  }
  // Option -mfp64 permitted on Mips32 iff revision 2 or higher is present
  if (FPMode == FP64 && ISARev < 2 && ABI == "o32") {
    Diags.Report(diag::err_mips_fp64_req) << "-mfp64";
    return false;
  }
  // FPXX requires mips2+
  if (FPMode == FPXX && ISALevel == 1) {
    Diags.Report(diag::err_opt_not_valid_with_opt) << "-mfpxx" << CPU;
    return false;
  }
  // -mmsa with -msoft-float makes nonsense
  if (FloatABI == SoftFloat && HasMSA) {
    Diags.Report(diag::err_opt_not_valid_with_opt) << "-msoft-float"
                                                   << "-mmsa";
    return false;
  }
  // Option -mmsa permitted on Mips32 iff revision 2 or higher is present
  if (HasMSA && ISARev < 2 && ABI == "o32") {
    Diags.Report(diag::err_mips_fp64_req) << "-mmsa";
    return false;
  }
  // MSA requires FP64
  if (FPMode == FPXX && HasMSA) {
    Diags.Report(diag::err_opt_not_valid_with_opt) << "-mfpxx"
                                                   << "-mmsa";
    return false;
  }
  if (FPMode == FP32 && HasMSA) {
    Diags.Report(diag::err_opt_not_valid_with_opt) << "-mfp32"
                                                   << "-mmsa";
    return false;
  }

  return true;
}

WindowsMipsTargetInfo::WindowsMipsTargetInfo(const llvm::Triple &Triple,
                                             const TargetOptions &Opts)
    : WindowsTargetInfo<MipsTargetInfo>(Triple, Opts), Triple(Triple) {}

void WindowsMipsTargetInfo::getVisualStudioDefines(
    const LangOptions &Opts, MacroBuilder &Builder) const {
  Builder.defineMacro("_M_MRX000", "4000");
}

TargetInfo::BuiltinVaListKind
WindowsMipsTargetInfo::getBuiltinVaListKind() const {
  return TargetInfo::CharPtrBuiltinVaList;
}

TargetInfo::CallingConvCheckResult
WindowsMipsTargetInfo::checkCallingConvention(CallingConv CC) const {
  switch (CC) {
  case CC_X86StdCall:
  case CC_X86ThisCall:
  case CC_X86FastCall:
  case CC_X86VectorCall:
    return CCCR_Ignore;
  case CC_C:
  case CC_DeviceKernel:
  case CC_PreserveMost:
  case CC_PreserveAll:
  case CC_Swift:
  case CC_SwiftAsync:
    return CCCR_OK;
  default:
    return CCCR_Warning;
  }
}

// Windows MIPS, MS (C++) ABI
MicrosoftMipsTargetInfo::MicrosoftMipsTargetInfo(const llvm::Triple &Triple,
                                                 const TargetOptions &Opts)
    : WindowsMipsTargetInfo(Triple, Opts) {
  TheCXXABI.set(TargetCXXABI::Microsoft);
}

void MicrosoftMipsTargetInfo::getTargetDefines(const LangOptions &Opts,
                                               MacroBuilder &Builder) const {
  WindowsMipsTargetInfo::getTargetDefines(Opts, Builder);
  WindowsMipsTargetInfo::getVisualStudioDefines(Opts, Builder);
}

MinGWMipsTargetInfo::MinGWMipsTargetInfo(const llvm::Triple &Triple,
                                         const TargetOptions &Opts)
    : WindowsMipsTargetInfo(Triple, Opts) {
  TheCXXABI.set(TargetCXXABI::GenericMIPS);
}

void MinGWMipsTargetInfo::getTargetDefines(const LangOptions &Opts,
                                           MacroBuilder &Builder) const {
  WindowsMipsTargetInfo::getTargetDefines(Opts, Builder);
  Builder.defineMacro("_MIPS_");
}
