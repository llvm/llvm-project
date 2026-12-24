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

class NVVMTMARedOpCase<string name, int value> : LLVMEnumCase<name, value> {
  // TMAReductionOp.Cases only has the cases defined before it.
  assert !not(!exists<LLVMEnum>("TMAReductionOp")),
         "TMA reduction cases must be defined before TMAReductionOp";
}

def NVVMTMARedOpAdd : NVVMTMARedOpCase<"ADD", 0>;
def NVVMTMARedOpMin : NVVMTMARedOpCase<"MIN", 1>;
def NVVMTMARedOpMax : NVVMTMARedOpCase<"MAX", 2>;
def NVVMTMARedOpInc : NVVMTMARedOpCase<"INC", 3>;
def NVVMTMARedOpDec : NVVMTMARedOpCase<"DEC", 4>;
def NVVMTMARedOpAnd : NVVMTMARedOpCase<"AND", 5>;
def NVVMTMARedOpOr  : NVVMTMARedOpCase<"OR",  6>;
def NVVMTMARedOpXor : NVVMTMARedOpCase<"XOR", 7>;

def TMAReductionOp
    : LLVMEnum<"NVVMTMARedOpCase", !instances<NVVMTMARedOpCase>()> {
  let Scoped = true;
  let UnderlyingType = "uint8_t";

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
