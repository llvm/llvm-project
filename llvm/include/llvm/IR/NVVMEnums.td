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

include "llvm/IR/SharedEnum.td"

class NVVMTMARedOpCase<string name, int value, string description>
    : LLVMEnumCase<name, value, description = description> {
  // TMAReductionOp.Cases only has the cases defined before it.
  assert !not(!exists<LLVMEnum>("TMAReductionOp")),
         "TMA reduction cases must be defined before TMAReductionOp";
}

def NVVMTMARedOpAdd : NVVMTMARedOpCase<"ADD", 0,
    "Add the source and destination values.">;
def NVVMTMARedOpMin : NVVMTMARedOpCase<"MIN", 1,
    "Select the smaller of the source and destination values.">;
def NVVMTMARedOpMax : NVVMTMARedOpCase<"MAX", 2,
    "Select the larger of the source and destination values.">;
def NVVMTMARedOpInc : NVVMTMARedOpCase<"INC", 3,
    "If the unsigned 32-bit destination is at least the source, set it to "
    "zero. Otherwise increment it.">;
def NVVMTMARedOpDec : NVVMTMARedOpCase<"DEC", 4,
    "If the unsigned 32-bit destination is zero or greater than the source, "
    "set it to the source. Otherwise decrement it.">;
def NVVMTMARedOpAnd : NVVMTMARedOpCase<"AND", 5,
    "Compute the bitwise AND of the source and destination values.">;
def NVVMTMARedOpOr  : NVVMTMARedOpCase<"OR",  6,
    "Compute the bitwise OR of the source and destination values.">;
def NVVMTMARedOpXor : NVVMTMARedOpCase<"XOR", 7,
    "Compute the bitwise XOR of the source and destination values.">;

def TMAReductionOp
    : LLVMEnum<"NVVMTMARedOpCase", !instances<NVVMTMARedOpCase>()> {
  let Scoped = true;
  let UnderlyingType = "uint8_t";
  let Summary = "Element-wise reduction operation";
  let Description =
      "Combines a source element with a destination element.\n"
      "For increment and decrement, the source element supplies the bound.";

  assert !empty(!listremove(!range(!size(Cases)),
                            !foreach(op, Cases, op.Value))),
         "TMA reduction encodings must be unique and contiguous from zero";
}

#ifdef LLVM_ENUMS_GEN
def TMAReductionOpTable : GenericTable {
  let FilterClass = TMAReductionOp.FilterClass;
  let CppTypeName = "TMAReductionOpInfo";
  let Fields = ["Value", "AsmName"];
  let PrimaryKey = ["Value"];
  let PrimaryKeyName = "lookupTMAReductionOp";
}

def lookupTMAReductionOpByAsmName : SearchIndex {
  let Table = TMAReductionOpTable;
  let Key = ["AsmName"];
}
#endif // LLVM_ENUMS_GEN

#endif // LLVM_IR_NVVMENUMS_TD
