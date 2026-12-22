//===-- MachOUtils.h - Mach-o specific helpers for dsymutil  --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_TOOLS_DSYMUTIL_MACHOUTILS_H
#define LLVM_TOOLS_DSYMUTIL_MACHOUTILS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/VirtualFileSystem.h"

#include <string>

namespace llvm {
class MCStreamer;
class raw_fd_ostream;
namespace dsymutil {
class DebugMap;
class LinkDiagnostics;
struct LinkOptions;
namespace MachOUtils {

struct DwarfRelocationApplicationInfo {
  // The position in the stream that should be patched, starting from the
  // Dwarf's segment file address.
  uint64_t AddressFromDwarfStart;
  int32_t Value;
  // If we should subtract the Dwarf segment's VM address from value before
  // writing it.
  bool ShouldSubtractDwarfVM;

  DwarfRelocationApplicationInfo(uint64_t AddressFromDwarfVM, uint32_t Value,
                                 bool ShouldSubtractDwarfVM)
      : AddressFromDwarfStart(AddressFromDwarfVM), Value(Value),
        ShouldSubtractDwarfVM(ShouldSubtractDwarfVM) {}
};

Error generateUniversalBinary(ArrayRef<std::string> Files, StringRef OutputFile,
                              const LinkOptions &Options,
                              LinkDiagnostics &Diagnostics);
bool generateDsymCompanion(
    llvm::IntrusiveRefCntPtr<llvm::vfs::FileSystem> VFS, const DebugMap &DM,
    MCStreamer &MS, raw_fd_ostream &OutFile,
    const std::vector<MachOUtils::DwarfRelocationApplicationInfo>
        &RelocationsToApply,
    bool AllowSectionHeaderOffsetOverflow, LinkDiagnostics &Diagnostics);

std::string getArchName(StringRef Arch);
} // namespace MachOUtils
} // namespace dsymutil
} // namespace llvm
#endif // LLVM_TOOLS_DSYMUTIL_MACHOUTILS_H
