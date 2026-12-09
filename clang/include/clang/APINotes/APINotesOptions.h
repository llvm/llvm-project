//===--- APINotesOptions.h --------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_APINOTES_APINOTESOPTIONS_H
#define LLVM_CLANG_APINOTES_APINOTESOPTIONS_H

#include "llvm/Support/VersionTuple.h"
#include <string>
#include <vector>

namespace clang {

/// Tracks various options which control how API notes are found and handled.
class APINotesOptions {
public:
  /// The Swift version which should be used for API notes.
  llvm::VersionTuple SwiftVersion;

  /// The set of search paths where we API notes can be found for particular
  /// modules.
  ///
  /// The API notes in this directory are stored as <ModuleName>.apinotes, and
  /// are only applied when building the module <ModuleName>.
  std::vector<std::string> ModuleSearchPaths;

  /// Safe C++: API notes files that apply to declarations in every file
  /// (-fsafecxx-apinotes=).
  std::vector<std::string> SafeCxxFiles;

  /// Safe C++: also load the std.apinotes allowlist installed in the
  /// resource directory (-fsafecxx-std-apinotes).
  bool SafeCxxStd = false;
};

} // namespace clang

#endif // LLVM_CLANG_APINOTES_APINOTESOPTIONS_H
