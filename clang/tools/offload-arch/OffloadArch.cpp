//===- OffloadArch.cpp - list available GPUs ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/Version.h"
#include "llvm/Option/OptionsStruct.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/WithColor.h"

using namespace llvm;

// Defined in lib/OffloadArchOptions.cpp.
extern bool Verbose;

enum VendorName {
  all,
  amdgpu,
  nvptx,
  intel,
};

#define OPTIONS_STRUCT_DECL
#define OPTIONS_STRUCT_DEFS
#include "Opts.inc"

static void PrintVersion(raw_ostream &OS) {
  OS << clang::getClangToolFullVersion("offload-arch") << '\n';
}

int printGPUsByKFD();
int printGPUsByHIP();
int printGPUsByCUDA();
int printGPUsByLevelZero();
bool setHipApiVersion(StringRef Name);

[[noreturn]] static void error(const Twine &Msg) {
  WithColor::error(errs(), "offload-arch") << Msg << '\n';
  exit(1);
}

static int printAMD() {
#ifndef _WIN32
  if (!printGPUsByKFD())
    return 0;
#endif

  return printGPUsByHIP();
}

static int printNVIDIA() { return printGPUsByCUDA(); }
static int printIntel() { return printGPUsByLevelZero(); }

const std::array<std::pair<VendorName, function_ref<int()>>, 3> VendorTable{
    {{VendorName::amdgpu, printAMD},
     {VendorName::nvptx, printNVIDIA},
     {VendorName::intel, printIntel}}};

static const char Overview[] =
    "A tool to detect the presence of offloading devices on the system. \n\n"
    "The tool will output each detected GPU architecture separated by a\n"
    "newline character. If multiple GPUs of the same architecture are found\n"
    "a string will be printed for each\n";

int main(int argc, char *argv[]) {
  BumpPtrAllocator A;
  OffloadArchOptions Opts;
  // Leave the remaining arguments, such as LLVM library options, to cl::.
  SmallVector<StringRef> Rest;
  if (Error E = opt::parseToolArgs(Opts, argc, argv, A, Rest, &Rest))
    error(toString(std::move(E)));
  if (Opts.help) {
    OffloadArchOptions::optTable().printHelp(outs(), "offload-arch [options]",
                                             Overview);
    return 0;
  }
  if (Opts.version) {
    PrintVersion(outs());
    return 0;
  }

  SmallVector<const char *> LibArgv = {argv[0]};
  for (StringRef Arg : Rest)
    LibArgv.push_back(Arg.data());
  cl::LibraryOptionsContext LibraryOptions;
  cl::parseCommandLineOptions(LibraryOptions, LibArgv);

  Verbose = Opts.verbose;
  if (!setHipApiVersion(Opts.hip_api_version))
    error("invalid argument '" + Opts.hip_api_version +
          "' for --hip-api-version");
  VendorName Only = Opts.only;

  // Support legacy binaries.
  if (sys::path::stem(argv[0]).starts_with("amdgpu-arch"))
    Only = VendorName::amdgpu;
  if (sys::path::stem(argv[0]).starts_with("nvptx-arch"))
    Only = VendorName::nvptx;

  int Result = 1;
  for (auto [Name, Func] : VendorTable) {
    if (Only == VendorName::all || Only == Name)
      Result &= Func();
  }

  return Result;
}
