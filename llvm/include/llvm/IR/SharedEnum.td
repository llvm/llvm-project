//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Base classes of the enums that are defined once in TableGen and shared by
/// the LLVM C++ code, the intrinsic definitions and MLIR. The enums are
/// defined in the <Target>Enums.td files next to this one, e.g. NVVMEnums.td,
/// and their C++ declarations are generated into <Target>Enums.inc.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_IR_SHAREDENUM_TD
#define LLVM_IR_SHAREDENUM_TD

// A case of a shared enum. Name is the C++ enumerator, Value its encoding and
// AsmName its assembly spelling, which defaults to Name in lower case. The
// cases of each enum are instances of an LLVMEnumCase subclass of their own,
// which selects the cases of the generated C++ enum.
class LLVMEnumCase<string name, int value, string asmName = !tolower(name),
                   string description = ""> {
  string Name = name;
  // Full width, so that lookup tables can reject immediates before narrowing.
  bits<64> Value = value;
  string AsmName = asmName;
  string Description = description;
}

// Target descriptions include the shared enums through the intrinsics, e.g.
// IntrinsicsNVVM.td, and also run through -gen-searchable-tables. So derive
// from GenericEnum only in the runs that generate the C++ enums.
#ifdef LLVM_ENUMS_GEN
include "llvm/TableGen/SearchableTable.td"
#endif

// A shared enum. Its cases are the instances of caseClass, an LLVMEnumCase
// subclass. Summary, FullDescription and Cases are used by MLIR.
class LLVMEnum<string caseClass, list<LLVMEnumCase> cases>
#ifdef LLVM_ENUMS_GEN
    : GenericEnum
#endif
{
  string Summary = "";
  string Description = "";

  // The cases in encoding order.
  list<LLVMEnumCase> Cases = !sort(c, cases, c.Value);

  // Description followed by a list of the cases, in the format of MLIR's
  // default enum description.
  string FullDescription = Description #
      !if(!empty(Description), "", "\n\n") # "Enum cases:\n" #
      !interleave(
          !foreach(c, Cases,
                   "* " # c.AsmName # " (`" # c.Name # "`)" #
                       !if(!empty(c.Description), "", ": " # c.Description)),
          "\n");

  // The C++ enum, see GenericEnum.
  string FilterClass = caseClass;
  string NameField = "Name";
  string ValueField = "Value";
  string UnderlyingType = ?;
  bit Scoped = false;
}

#endif // LLVM_IR_SHAREDENUM_TD
