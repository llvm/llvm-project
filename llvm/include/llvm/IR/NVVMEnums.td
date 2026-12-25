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

class NVVMTMARedOpCase<string name, int value> : NVVMEnumCase<name, value>;

def NVVMTMARedOpAdd : NVVMTMARedOpCase<"ADD", 0>;
def NVVMTMARedOpMin : NVVMTMARedOpCase<"MIN", 1>;
def NVVMTMARedOpMax : NVVMTMARedOpCase<"MAX", 2>;
def NVVMTMARedOpInc : NVVMTMARedOpCase<"INC", 3>;
def NVVMTMARedOpDec : NVVMTMARedOpCase<"DEC", 4>;
def NVVMTMARedOpAnd : NVVMTMARedOpCase<"AND", 5>;
def NVVMTMARedOpOr  : NVVMTMARedOpCase<"OR",  6>;
def NVVMTMARedOpXor : NVVMTMARedOpCase<"XOR", 7>;

// !instances orders records by name; sort the cases by value instead.
defvar NVVMTMAReductionOps = !sort(op, !instances<NVVMTMARedOpCase>(), op.Value);

assert !empty(!listremove(!range(!size(NVVMTMAReductionOps)),
                          !foreach(op, NVVMTMAReductionOps, op.Value))),
       "TMA reduction encodings must be unique and contiguous from zero";

// C++ generation declarations. LLVM_ENUMS_GEN is defined only by the
// llvm_enums_gen run that generates NVVMEnums.inc. Backends that run
// -gen-searchable-tables over IntrinsicsNVVM.td must not see them, and MLIR
// only needs the cases.
#ifdef LLVM_ENUMS_GEN

include "llvm/TableGen/SearchableTable.td"

def TMAReductionOp : GenericEnum {
  let FilterClass = "NVVMTMARedOpCase";
  let NameField = "Name";
  let ValueField = "Value";
  let UnderlyingType = "uint8_t";
  let Scoped = true;
}

def TMAReductionOpTable : GenericTable {
  let FilterClass = "NVVMTMARedOpCase";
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
