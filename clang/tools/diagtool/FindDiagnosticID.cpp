//===- FindDiagnosticID.cpp - diagtool tool for finding diagnostic id -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DiagTool.h"
#include "DiagnosticNames.h"
#include "clang/Basic/AllDiagnostics.h"
#include "llvm/Option/OptionsStruct.h"
#include <optional>

DEF_DIAGTOOL("find-diagnostic-id", "Print the id of the given diagnostic",
             FindDiagnosticID)

using namespace clang;
using namespace diagtool;

#define OPTIONS_STRUCT_DECL
#define OPTIONS_STRUCT_DEFS
#include "Opts.inc"

static StringRef getNameFromID(StringRef Name) {
  int DiagID;
  if(!Name.getAsInteger(0, DiagID)) {
    const DiagnosticRecord &Diag = getDiagnosticForID(DiagID);
    return Diag.getName();
  }
  return StringRef();
}

static std::optional<DiagnosticRecord>
findDiagnostic(ArrayRef<DiagnosticRecord> Diagnostics, StringRef Name) {
  for (const auto &Diag : Diagnostics) {
    StringRef DiagName = Diag.getName();
    if (DiagName == Name)
      return Diag;
  }
  return std::nullopt;
}

int FindDiagnosticID::run(unsigned int argc, char **argv,
                          llvm::raw_ostream &OS) {
  std::vector<const char *> Args;
  Args.push_back("diagtool find-diagnostic-id");
  for (const char *A : llvm::ArrayRef(argv, argc))
    Args.push_back(A);

  llvm::BumpPtrAllocator Alloc;
  FindDiagnosticIDOptions Opts;
  SmallVector<StringRef, 1> Inputs;
  if (llvm::Error E = llvm::opt::parseToolArgs(Opts, Args.size(), Args.data(),
                                               Alloc, Inputs)) {
    llvm::errs() << "error: " << toString(std::move(E)) << '\n';
    return 1;
  }
  if (Opts.help) {
    FindDiagnosticIDOptions::optTable().printHelp(
        OS, "diagtool find-diagnostic-id [options] <diagnostic-name>",
        "Diagnostic ID mapping utility");
    return 0;
  }
  if (Inputs.size() != 1) {
    llvm::errs() << "error: expected exactly one <diagnostic-name>\n";
    return 1;
  }
  StringRef DiagnosticName = Inputs[0];

  ArrayRef<DiagnosticRecord> AllDiagnostics = getBuiltinDiagnosticsByName();
  std::optional<DiagnosticRecord> Diag =
      findDiagnostic(AllDiagnostics, DiagnosticName);
  if (!Diag) {
    // Name to id failed, so try id to name.
    auto Name = getNameFromID(DiagnosticName);
    if (!Name.empty()) {
      OS << Name << '\n';
      return 0;
    }

    llvm::errs() << "error: invalid diagnostic '" << DiagnosticName << "'\n";
    return 1;
  }
  OS << Diag->DiagID << "\n";
  return 0;
}
