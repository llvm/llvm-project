//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MLIR enums defined by the enums in llvm/IR/SharedEnum.td, for the dialects
/// that model LLVM and its targets.
///
//===----------------------------------------------------------------------===//

#ifndef LLVMIR_SHARED_ENUM
#define LLVMIR_SHARED_ENUM

include "llvm/IR/SharedEnum.td"
include "mlir/IR/EnumAttr.td"

// An enum whose cases and documentation come from an enum shared with LLVM.
// Like any I32Enum, it can be used in an EnumAttr or EnumProp.
class LLVM_SharedI32Enum<string name, LLVMEnum enum>
    : I32Enum<name, enum.Summary,
              !foreach(c, enum.Cases,
                       I32EnumCase<c.Name, c.Value, c.AsmName>)> {
  let description = enum.FullDescription;
}

#endif // LLVMIR_SHARED_ENUM
