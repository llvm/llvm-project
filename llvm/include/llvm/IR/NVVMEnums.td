//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// NVVM enum definitions shared by the LLVM C++ headers, IntrinsicsNVVM.td
/// and the MLIR NVVM dialect. The C++ enums are generated into NVVMEnums.inc.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_IR_NVVMENUMS_TD
#define LLVM_IR_NVVMENUMS_TD

// Base class of the NVVM enum cases. Name is the C++ enumerator, Value its
// encoding and AsmName its PTX/MLIR assembly spelling.
class NVVMEnumCase<string name, int value> {
  string Name = name;
  // Use a full-width key so lookup can reject immediates before narrowing them.
  bits<64> Value = value;
  string AsmName = !tolower(name);
}

// C++ generation declarations. LLVM_ENUMS_GEN is defined only by the
// llvm_enums_gen run that generates NVVMEnums.inc. Backends that run
// -gen-searchable-tables over IntrinsicsNVVM.td must not see them, and MLIR
// only needs the cases.
#ifdef LLVM_ENUMS_GEN

include "llvm/TableGen/SearchableTable.td"

#endif // LLVM_ENUMS_GEN

#endif // LLVM_IR_NVVMENUMS_TD
