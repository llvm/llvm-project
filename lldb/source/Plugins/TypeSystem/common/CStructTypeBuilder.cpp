//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CStructTypeBuilder.h"

#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "lldb/Symbol/TypeSystem.h"

#include "llvm/ADT/STLForwardCompat.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

using namespace lldb_private;

CStructTypeBuilder::CStructTypeBuilder(lldb::TypeSystemSP type_system,
                                       llvm::StringRef name, bool is_union)
    : m_type_system(std::move(type_system)) {
  if (auto *clang_ts =
          llvm::dyn_cast_or_null<TypeSystemClang>(m_type_system.get())) {
    clang::TagTypeKind kind =
        is_union ? clang::TagTypeKind::Union : clang::TagTypeKind::Struct;
    m_type = clang_ts->CreateRecordType(
        /*decl_ctx=*/nullptr, OptionalClangModuleID(), name,
        llvm::to_underlying(kind), lldb::eLanguageTypeC);
    if (!m_type) {
      AddError("couldn't create the record type");
      return;
    }
    if (!TypeSystemClang::StartTagDeclarationDefinition(m_type)) {
      AddError("couldn't start the record definition");
      m_type = CompilerType();
    }
    return;
  }

  if (!m_type_system) {
    AddError("no TypeSystem");
    return;
  }
  AddError("TypeSystem " + m_type_system->GetPluginName() +
           " doesn't support building C structs");
}

CStructTypeBuilder::~CStructTypeBuilder() = default;

void CStructTypeBuilder::AddField(llvm::StringRef name, CompilerType type) {
  assert(!m_finished && "adding a field to a finished struct");
  // Any failure invalidates the whole struct: a struct with a missing field
  // has the wrong layout.
  if (!type) {
    AddError("field '" + name + "' has an invalid type");
    m_type = CompilerType();
    return;
  }
  if (type.GetTypeSystem().GetSharedPointer() != m_type_system) {
    AddError("the type of field '" + name +
             "' belongs to a different TypeSystem");
    m_type = CompilerType();
    return;
  }
  if (!m_type)
    return;

  if (llvm::isa<TypeSystemClang>(m_type_system.get())) {
    if (!TypeSystemClang::AddFieldToRecordType(m_type, name, type,
                                               /*bitfield_bit_size=*/0)) {
      AddError("couldn't add field '" + name + "'");
      m_type = CompilerType();
    }
    return;
  }
}

llvm::Expected<CompilerType> CStructTypeBuilder::Finish() {
  assert(!m_finished && "struct was already finished");
  m_finished = true;
  if (!m_error.empty())
    return llvm::createStringError(m_error);
  assert(m_type && "invalid record without an error");

  if (llvm::isa<TypeSystemClang>(m_type_system.get())) {
    if (!TypeSystemClang::CompleteTagDeclarationDefinition(m_type))
      return llvm::createStringError("couldn't complete the record definition");
    return m_type;
  }
  llvm_unreachable("unsupported TypeSystems fail in the constructor");
}

void CStructTypeBuilder::AddError(const llvm::Twine &message) {
  if (!m_error.empty())
    m_error += "; ";
  m_error += message.str();
}
