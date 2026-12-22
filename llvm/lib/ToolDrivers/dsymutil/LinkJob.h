//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TOOLDRIVERS_DSYMUTIL_LINKJOB_H
#define LLVM_LIB_TOOLDRIVERS_DSYMUTIL_LINKJOB_H

#include "LinkUtils.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace llvm::dsymutil {
enum class DWARFVerify : uint8_t {
  None = 0,
  Input = 1 << 0,
  Output = 1 << 1,
  OutputOnValidInput = 1 << 2,
  All = Input | Output,
  Auto = Input | OutputOnValidInput,
#if !defined(NDEBUG) || defined(EXPENSIVE_CHECKS)
  Default = Auto
#else
  Default = None
#endif
};

inline bool flagIsSet(DWARFVerify Flags, DWARFVerify SingleFlag) {
  return static_cast<uint8_t>(Flags) & static_cast<uint8_t>(SingleFlag);
}

struct LinkJob {
  bool DumpDebugMap = false;
  bool DumpStab = false;
  bool Flat = false;
  bool InputIsYAMLDebugMap = false;
  bool ForceKeepFunctionForStatic = false;
  bool NoObjectTimestamp = false;
  std::string OutputFile;
  std::string Toolchain;
  std::string AllowFile;
  std::string DisallowFile;
  std::vector<std::string> Archs;
  DWARFVerify Verify = DWARFVerify::Default;
  dsymutil::LinkOptions LinkOpts;
};

// The CLI supplies its crash reproducer; library callers run directly.
LLVM_ABI Error linkInput(StringRef Input, LinkJob &Options,
                         raw_ostream &Diagnostics,
                         function_ref<bool(function_ref<void()>)> Run,
                         function_ref<Error(StringRef)> AfterLink);
} // namespace llvm::dsymutil
#endif
