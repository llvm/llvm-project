//===--- LinkerFlavor.h - Linker argument styles ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The argument styles a host link line can use. The Clang driver passes the
// name to clang-linker-wrapper with '--linker-flavor=', and the wrapper reads
// it back, so both sides share the names defined here.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_BASIC_LINKERFLAVOR_H
#define LLVM_CLANG_BASIC_LINKERFLAVOR_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include <optional>

namespace clang {

/// The argument style a link tool writes.
enum class LinkerFlavor {
  GNU,  // ld, ld.lld, ld64 and others: '-o', '-l', '-L'.
  MSVC, // link.exe, lld-link: '-out:', '-libpath:', no '-l' or '-L'.
};

/// Return the name of \p Flavor, as used by '--linker-flavor='.
inline llvm::StringRef getLinkerFlavorName(LinkerFlavor Flavor) {
  switch (Flavor) {
  case LinkerFlavor::GNU:
    return "gnu";
  case LinkerFlavor::MSVC:
    return "msvc";
  }
  llvm_unreachable("unknown linker flavor");
}

/// Return the flavor named \p Name, or std::nullopt if there is none.
inline std::optional<LinkerFlavor>
getLinkerFlavorFromName(llvm::StringRef Name) {
  for (LinkerFlavor Flavor : {LinkerFlavor::GNU, LinkerFlavor::MSVC})
    if (Name == getLinkerFlavorName(Flavor))
      return Flavor;
  return std::nullopt;
}

} // namespace clang

#endif // LLVM_CLANG_BASIC_LINKERFLAVOR_H
