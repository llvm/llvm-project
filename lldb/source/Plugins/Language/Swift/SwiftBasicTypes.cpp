//===-- SwiftBasicTypes.cpp -------------------------------------*- C++ -*-===//
//
// This source file is part of the Swift.org open source project
//
// Copyright (c) 2014 - 2016 Apple Inc. and the Swift project authors
// Licensed under Apache License v2.0 with Runtime Library Exception
//
// See https://swift.org/LICENSE.txt for license information
// See https://swift.org/CONTRIBUTORS.txt for the list of Swift project authors
//
//===----------------------------------------------------------------------===//

#include "SwiftBasicTypes.h"

#include "Plugins/TypeSystem/Swift/SwiftDemangle.h"
#include "lldb/ValueObject/ValueObject.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::formatters;
using namespace lldb_private::formatters::swift;

/// Builtin integers are signless, so the sign of a value comes from its
/// standard library type.
static bool IsSignedInteger(CompilerType type) {
  ::swift::Demangle::Demangler dem;
  auto *node = swift_demangle::GetDemangledType(
      dem, type.GetCanonicalType().GetMangledTypeName().GetStringRef());
  return node && swift_demangle::IsScalar(node) &&
         node->getChild(1)->getText().starts_with("Int");
}

lldb::ValueObjectSP
lldb_private::formatters::swift::GetBasicTypeValue(ValueObject &valobj) {
  ValueObjectSP value_sp = valobj.GetChildAtIndex(0, true);
  if (!value_sp || !valobj.IsBitfield())
    return value_sp;

  // The `_value` of a bitfield, such as one imported from C, covers the
  // whole storage unit.
  Scalar scalar;
  if (!value_sp->ResolveValue(scalar))
    return {};
  if (IsSignedInteger(valobj.GetCompilerType()))
    scalar.MakeSigned();
  else
    scalar.MakeUnsigned();
  if (!scalar.ExtractBitfield(valobj.GetBitfieldBitSize(),
                              valobj.GetBitfieldBitOffset()))
    return {};
  ExecutionContext exe_ctx(valobj.GetExecutionContextRef());
  return valobj.CreateChildValueObjectFromScalar(
      exe_ctx, scalar, value_sp->GetCompilerType(),
      value_sp->GetName().GetStringRef());
}

lldb::ValueObjectSP lldb_private::formatters::swift::
    SwiftBasicTypeSyntheticFrontEnd::GetSyntheticValue() {
  return GetBasicTypeValue(m_backend);
}

SyntheticChildrenFrontEnd *
lldb_private::formatters::swift::SwiftBasicTypeSyntheticFrontEndCreator(
    CXXSyntheticChildren *, lldb::ValueObjectSP valobj_sp) {
  if (valobj_sp)
    return new SwiftBasicTypeSyntheticFrontEnd(*valobj_sp);
  return nullptr;
}
