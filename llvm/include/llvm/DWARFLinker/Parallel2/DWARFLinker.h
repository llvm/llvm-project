//===- DWARFLinker.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A DWARF linker optimized for concurrency and runtime, meant to replace the
// parallel linker.
//
// It uses lld's design: A sequence of parallel for loops over the object files.
// It also copies and patches DWARF instead of parsing and regenerating it.
// For that, it reads the debug sections itself: It does not use DWARFContext,
// and DWARFFile::Dwarf and DWARFFile::Addresses can be null in the files it
// gets.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_DWARFLINKER_PARALLEL2_DWARFLINKER_H
#define LLVM_DWARFLINKER_PARALLEL2_DWARFLINKER_H

#include "llvm/DWARFLinker/DWARFLinkerBase.h"
#include "llvm/Support/Compiler.h"
#include <memory>

namespace llvm {
namespace dwarf_linker {
namespace parallel2 {

class DWARFLinker : public DWARFLinkerBase {
public:
  /// Creates dwarf linker instance.
  LLVM_ABI static std::unique_ptr<DWARFLinker>
  createLinker(MessageHandlerTy ErrorHandler, MessageHandlerTy WarningHandler);
};

} // namespace parallel2
} // namespace dwarf_linker
} // namespace llvm

#endif // LLVM_DWARFLINKER_PARALLEL2_DWARFLINKER_H
