//===--- Sparc.cpp - Tools Implementations ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Sparc.h"
#include "clang/Driver/Driver.h"
#include "clang/Options/Options.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Option/ArgList.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SparcTargetParser.h"

using namespace clang::driver;
using namespace clang::driver::tools;
using namespace clang;
using namespace llvm::opt;

// Add the VIS features from -m[no-]vis* or the OS defaults.
static void getSparcVISFeatures(const llvm::Triple &Triple, const ArgList &Args,
                                std::vector<StringRef> &Features) {
  // Solaris defaults to VIS 2, and 64-bit Linux, FreeBSD and OpenBSD to VIS.
  // These come with the default CPU, so an explicit -mcpu does not get them.
  bool IsDefaultCPU = !Args.hasArg(options::OPT_mcpu_EQ);
  bool IsSparcV9ATarget =
      IsDefaultCPU && (Triple.getArch() == llvm::Triple::sparcv9) &&
      (Triple.isOSLinux() || Triple.isOSFreeBSD() || Triple.isOSOpenBSD());
  bool IsSparcV9BTarget = IsDefaultCPU && Triple.isOSSolaris();
  if (Arg *A = Args.getLastArg(options::OPT_mvis, options::OPT_mno_vis)) {
    if (A->getOption().matches(options::OPT_mvis))
      Features.push_back("+vis");
    else
      Features.push_back("-vis");
  } else if (IsSparcV9ATarget) {
    Features.push_back("+vis");
  }

  if (Arg *A = Args.getLastArg(options::OPT_mvis2, options::OPT_mno_vis2)) {
    if (A->getOption().matches(options::OPT_mvis2))
      Features.push_back("+vis2");
    else
      Features.push_back("-vis2");
  } else if (IsSparcV9BTarget) {
    Features.push_back("+vis2");
  }

  if (Arg *A = Args.getLastArg(options::OPT_mvis3, options::OPT_mno_vis3)) {
    if (A->getOption().matches(options::OPT_mvis3))
      Features.push_back("+vis3");
    else
      Features.push_back("-vis3");
  }
}

// Add +v8plus from -mv8plus or the OS default.
static void getSparcV8PlusFeatures(const llvm::Triple &Triple,
                                   const ArgList &Args,
                                   std::vector<StringRef> &Features) {
  bool IsSparcV8PlusTarget =
      Triple.getArch() == llvm::Triple::sparc && Triple.isOSSolaris();
  if (Arg *A = Args.getLastArg(options::OPT_mv8plus, options::OPT_mno_v8plus)) {
    if (A->getOption().matches(options::OPT_mv8plus))
      Features.push_back("+v8plus");
  } else if (IsSparcV8PlusTarget) {
    Features.push_back("+v8plus");
  }
}

const char *sparc::getSparcAsmModeForCPU(StringRef Name, const ArgList &Args,
                                         const llvm::Triple &Triple) {
  StringRef CPU = llvm::Sparc::getNormalizedSparcTargetCPU(Triple, Name);

  // These have no target features of their own.
  if (!Triple.isSPARC64()) {
    if (const char *Mode =
            llvm::StringSwitch<const char *>(CPU)
                .Cases({"sparclite", "f930", "f934", "sparclite86x"},
                       "-Asparclite")
                .Cases({"sparclet", "tsc701"}, "-Asparclet")
                .Default(nullptr))
      return Mode;
  }

  // Pick the architecture from the CPU's features and the -m flags that
  // change them, so that the assembler accepts everything the compiler
  // can emit.
  // An unknown CPU is diagnosed elsewhere. Use the default CPU for the
  // triple, so that it does not look like V7.
  std::optional<llvm::StringMap<bool>> CPUFeatures =
      llvm::Sparc::getSparcDefaultTargetFeatures(CPU);
  if (!CPUFeatures)
    CPUFeatures = llvm::Sparc::getSparcDefaultTargetFeatures(
        llvm::Sparc::getNormalizedSparcTargetCPU(Triple, ""));
  llvm::StringMap<bool> Features =
      CPUFeatures.value_or(llvm::StringMap<bool>());
  std::vector<StringRef> FlagFeatures;
  getSparcVISFeatures(Triple, Args, FlagFeatures);
  getSparcV8PlusFeatures(Triple, Args, FlagFeatures);
  // As in the backend, a feature also brings in the features it implies.
  for (StringRef F : FlagFeatures)
    llvm::Sparc::updateImpliedFeatures(F.drop_front(), F.front() == '+',
                                       Features);
  auto Has = [&](StringRef F) { return Features.lookup(F); };

  bool Is64Bit = Triple.isSPARC64();
  if (Is64Bit || Has("v9")) {
    if (Has("osa2011") || Has("crypto"))
      return "-Asparc4";
    if (Has("vis3") || Has("ua2007"))
      return Is64Bit ? "-Av9d" : "-Av8plusd";
    if (Has("vis2"))
      return Is64Bit ? "-Av9b" : "-Av8plusb";
    if (Has("vis"))
      return Is64Bit ? "-Av9a" : "-Av8plusa";
    return Is64Bit ? "-Av9" : "-Av8plus";
  }

  if (Has("hasleoncasa"))
    return "-Aleon";
  if (Has("v8plus"))
    return "-Av8plus";
  if (!Has("v8"))
    return "-Av7";
  return "-Av8";
}

sparc::FloatABI sparc::getSparcFloatABI(const Driver &D,
                                        const ArgList &Args) {
  sparc::FloatABI ABI = sparc::FloatABI::Invalid;
  if (Arg *A = Args.getLastArg(options::OPT_msoft_float, options::OPT_mno_fpu,
                               options::OPT_mhard_float, options::OPT_mfpu,
                               options::OPT_mfloat_abi_EQ)) {
    if (A->getOption().matches(options::OPT_msoft_float) ||
        A->getOption().matches(options::OPT_mno_fpu))
      ABI = sparc::FloatABI::Soft;
    else if (A->getOption().matches(options::OPT_mhard_float) ||
             A->getOption().matches(options::OPT_mfpu))
      ABI = sparc::FloatABI::Hard;
    else {
      ABI = llvm::StringSwitch<sparc::FloatABI>(A->getValue())
                .Case("soft", sparc::FloatABI::Soft)
                .Case("hard", sparc::FloatABI::Hard)
                .Default(sparc::FloatABI::Invalid);
      if (ABI == sparc::FloatABI::Invalid &&
          !StringRef(A->getValue()).empty()) {
        D.Diag(clang::diag::err_drv_invalid_mfloat_abi) << A->getAsString(Args);
        ABI = sparc::FloatABI::Hard;
      }
    }
  }

  // If unspecified, choose the default based on the platform.
  // Only the hard-float ABI on Sparc is standardized, and it is the
  // default. GCC also supports a nonstandard soft-float ABI mode, also
  // implemented in LLVM. However as this is not standard we set the default
  // to be hard-float, except for the SPARClite CPUs without an FPU, which
  // default to soft-float.
  if (ABI == sparc::FloatABI::Invalid) {
    ABI = sparc::FloatABI::Hard;
    if (const Arg *A = Args.getLastArg(options::OPT_mcpu_EQ)) {
      StringRef CPU = A->getValue();
      if (CPU == "f930" || CPU == "sparclite86x")
        ABI = sparc::FloatABI::Soft;
    }
  }

  return ABI;
}

std::string sparc::getSparcTargetCPU(const Driver &D, const ArgList &Args,
                                     const llvm::Triple &Triple) {
  if (const Arg *A = Args.getLastArg(options::OPT_mcpu_EQ)) {
    StringRef CPUName = A->getValue();
    if (CPUName == "native") {
      std::string CPU = std::string(llvm::sys::getHostCPUName());
      if (!CPU.empty() && CPU != "generic")
        return CPU;
      return "";
    }
    return std::string(CPUName);
  }

  if (Triple.getArch() == llvm::Triple::sparc &&
      (Triple.isOSSolaris() || Triple.isOSLinux()))
    return "v9";
  return "";
}

void sparc::getSparcTargetFeatures(const Driver &D, const llvm::Triple &Triple,
                                   const ArgList &Args,
                                   std::vector<StringRef> &Features) {
  sparc::FloatABI FloatABI = sparc::getSparcFloatABI(D, Args);
  if (FloatABI == sparc::FloatABI::Soft)
    Features.push_back("+soft-float");

  // The backend feature is the negative no-fsmuld.
  if (Arg *A = Args.getLastArg(options::OPT_mfsmuld, options::OPT_mno_fsmuld)) {
    if (A->getOption().matches(options::OPT_mfsmuld))
      Features.push_back("-no-fsmuld");
    else
      Features.push_back("+no-fsmuld");
  }

  if (Arg *A = Args.getLastArg(options::OPT_mpopc, options::OPT_mno_popc)) {
    if (A->getOption().matches(options::OPT_mpopc))
      Features.push_back("+popc");
    else
      Features.push_back("-popc");
  }

  getSparcVISFeatures(Triple, Args, Features);

  if (Arg *A = Args.getLastArg(options::OPT_mhard_quad_float,
                               options::OPT_msoft_quad_float)) {
    if (A->getOption().matches(options::OPT_mhard_quad_float))
      Features.push_back("+hard-quad-float");
    else
      Features.push_back("-hard-quad-float");
  }

  getSparcV8PlusFeatures(Triple, Args, Features);

  if (Args.hasFlag(options::OPT_mno_app_regs, options::OPT_mapp_regs, false)) {
    Features.push_back("+reserve-g2");
    Features.push_back("+reserve-g3");
    Features.push_back("+reserve-g4");
  }

  if (Args.hasArg(options::OPT_ffixed_g1))
    Features.push_back("+reserve-g1");

  if (Args.hasArg(options::OPT_ffixed_g2))
    Features.push_back("+reserve-g2");

  if (Args.hasArg(options::OPT_ffixed_g3))
    Features.push_back("+reserve-g3");

  if (Args.hasArg(options::OPT_ffixed_g4))
    Features.push_back("+reserve-g4");

  if (Args.hasArg(options::OPT_ffixed_g5))
    Features.push_back("+reserve-g5");

  if (Args.hasArg(options::OPT_ffixed_g6))
    Features.push_back("+reserve-g6");

  if (Args.hasArg(options::OPT_ffixed_g7))
    Features.push_back("+reserve-g7");

  if (Args.hasArg(options::OPT_ffixed_o0))
    Features.push_back("+reserve-o0");

  if (Args.hasArg(options::OPT_ffixed_o1))
    Features.push_back("+reserve-o1");

  if (Args.hasArg(options::OPT_ffixed_o2))
    Features.push_back("+reserve-o2");

  if (Args.hasArg(options::OPT_ffixed_o3))
    Features.push_back("+reserve-o3");

  if (Args.hasArg(options::OPT_ffixed_o4))
    Features.push_back("+reserve-o4");

  if (Args.hasArg(options::OPT_ffixed_o5))
    Features.push_back("+reserve-o5");

  if (Args.hasArg(options::OPT_ffixed_l0))
    Features.push_back("+reserve-l0");

  if (Args.hasArg(options::OPT_ffixed_l1))
    Features.push_back("+reserve-l1");

  if (Args.hasArg(options::OPT_ffixed_l2))
    Features.push_back("+reserve-l2");

  if (Args.hasArg(options::OPT_ffixed_l3))
    Features.push_back("+reserve-l3");

  if (Args.hasArg(options::OPT_ffixed_l4))
    Features.push_back("+reserve-l4");

  if (Args.hasArg(options::OPT_ffixed_l5))
    Features.push_back("+reserve-l5");

  if (Args.hasArg(options::OPT_ffixed_l6))
    Features.push_back("+reserve-l6");

  if (Args.hasArg(options::OPT_ffixed_l7))
    Features.push_back("+reserve-l7");

  if (Args.hasArg(options::OPT_ffixed_i0))
    Features.push_back("+reserve-i0");

  if (Args.hasArg(options::OPT_ffixed_i1))
    Features.push_back("+reserve-i1");

  if (Args.hasArg(options::OPT_ffixed_i2))
    Features.push_back("+reserve-i2");

  if (Args.hasArg(options::OPT_ffixed_i3))
    Features.push_back("+reserve-i3");

  if (Args.hasArg(options::OPT_ffixed_i4))
    Features.push_back("+reserve-i4");

  if (Args.hasArg(options::OPT_ffixed_i5))
    Features.push_back("+reserve-i5");

  if (Args.hasArg(options::OPT_mfix_gr712rc)) {
    Features.push_back("+fix-tn0009");
    Features.push_back("+fix-tn0011");
    Features.push_back("+fix-tn0012");
    Features.push_back("+fix-tn0013");
  }

  if (Args.hasArg(options::OPT_mfix_ut700)) {
    Features.push_back("+fix-tn0009");
    Features.push_back("+fix-tn0010");
    Features.push_back("+fix-tn0013");
  }
}
