//===-- TypeSystemSwift.cpp ==---------------------------------------------===//
//
// This source file is part of the Swift.org open source project
//
// Copyright (c) 2014 - 2020 Apple Inc. and the Swift project authors
// Licensed under Apache License v2.0 with Runtime Library Exception
//
// See https://swift.org/LICENSE.txt for license information
// See https://swift.org/CONTRIBUTORS.txt for the list of Swift project authors
//
//===----------------------------------------------------------------------===//

#include "Plugins/TypeSystem/Swift/TypeSystemSwift.h"

#include "Plugins/ExpressionParser/Swift/SwiftPersistentExpressionState.h"
#include "Plugins/LanguageRuntime/Swift/SwiftLanguageRuntime.h"
#include "Plugins/SymbolFile/NativePDB/PdbAstBuilderSwift.h"
#include "Plugins/TypeSystem/Swift/DWARFASTParserSwift.h"
#include "Plugins/TypeSystem/Swift/TypeSystemSwiftTypeRef.h"
#include "Plugins/TypeSystem/Swift/TypeSystemSwiftTypeRefForExpressionsProxy.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Expression/ObjectFileJIT.h"
#include "lldb/Symbol/CompileUnit.h"
#include "lldb/Utility/LLDBLog.h"
#include "llvm/Support/Error.h"
#include <lldb/lldb-enumerations.h>
#include <llvm/ADT/StringRef.h>

using namespace lldb;
using namespace lldb_private;
using llvm::StringRef;

LLDB_PLUGIN_DEFINE(TypeSystemSwift)

TypeSystemSwift::TypeSystemSwift() : TypeSystem() {}

/// TypeSystem Plugin functionality.
/// \{

/// Returns a fresh proxy for \p module's Target-scoped Swift expression
/// TypeSystem if \p module is a JIT expression module, or null otherwise.
///
/// Expression lldb_private::Modules all share the same TypeSystem for
/// the lifetime of a Target, so declarations from one expression
/// remain visible to later ones. Handing that shared object out
/// directly would let two expression modules' SymbolFiles compete for
/// its single TypeSystem::SetSymbolFile() binding; the proxy gives
/// each Module its own binding while still deferring everything else
/// to the shared TypeSystem.
///
/// \verbatim
///
///            ┌───────────────┐  ┌─────────┐
/// 1> 2+2   ─→│Module #1 (JIT)│─→│Proxy #1 │──┐
///            └───────────────┘  └─────────┘  │
///                                    ↑       │
///                                    │       │            Target
///                             ┌─────────────┐│               │
///                             │SymbolFile 1 ││               ↓
///                             └─────────────┘│ ┌───────────────────────────┐
///                                            │ │          (real)           │
///            ┌───────────────┐  ┌─────────┐  │ │                           │
/// 2> foo() ─→│Module #2 (JIT)│─→│Proxy #2 │──┼→│      SwiftASTContext      │
///            └───────────────┘  └─────────┘  │ │ PersistentExpressionState │
///                                    ↑       │ └───────────────────────────┘
///                                    │       │
///                             ┌─────────────┐│
///                             │SymbolFile 2 ││
///                             └─────────────┘│
///                                            │
///            ┌───────────────┐  ┌─────────┐  │
/// 3> bar() ─→│Module #3 (JIT)│─→│Proxy #3 │──┘
///            └───────────────┘  └─────────┘
///                                    ↑
///                                    │
///                             ┌─────────────┐
///                             │SymbolFile 3 │
///                             └─────────────┘
static TypeSystemSP CreateExpressionModuleProxyIfApplicable(Module &module) {
  LockedPtr<ObjectFile> objfile = module.GetObjectFileLocked();
  auto *jit_objfile = llvm::dyn_cast_or_null<ObjectFileJIT>(objfile.get());
  if (!jit_objfile)
    return {};
  TargetSP target_sp = jit_objfile->GetTargetSP();
  if (!target_sp)
    return {};
  TypeSystemSwiftTypeRefForExpressionsSP real =
      TypeSystemSwiftTypeRefForExpressions::GetForTarget(*target_sp);
  if (!real)
    return {};
  return std::make_shared<TypeSystemSwiftTypeRefForExpressionsProxy>(real);
}

/// Returns a new native PDB AST builder for \p type_system if it is a
/// TypeSystemSwiftTypeRef. This lives here and not in PdbAstBuilderSwift, so
/// that SymbolFileNativePDB doesn't depend on the Swift type system.
static std::unique_ptr<npdb::PdbAstBuilder>
CreatePdbAstBuilder(TypeSystem &type_system) {
  if (auto *swift_ts = llvm::dyn_cast<TypeSystemSwiftTypeRef>(&type_system))
    return std::make_unique<npdb::PdbAstBuilderSwift>(*swift_ts);
  return nullptr;
}

static lldb::TypeSystemSP CreateTypeSystemInstance(lldb::LanguageType language,
                                                   Module *module,
                                                   Target *target) {
  if (language != eLanguageTypeSwift)
    return {};

  // This should be called with either a target or a module.
  if (module) {
    assert(!target);
    if (TypeSystemSP proxy = CreateExpressionModuleProxyIfApplicable(*module))
      return proxy;
    return std::shared_ptr<TypeSystemSwiftTypeRef>(
        new TypeSystemSwiftTypeRef(*module));
  } else if (target) {
    assert(!module);
    return std::shared_ptr<TypeSystemSwiftTypeRefForExpressions>(
        new TypeSystemSwiftTypeRefForExpressions(language, *target, false,
                                                 false));
  }
  llvm_unreachable("Neither type nor module given to CreateTypeSystemInstance");
}

LanguageSet TypeSystemSwift::GetSupportedLanguagesForTypes() {
  LanguageSet swift;
  swift.Insert(lldb::eLanguageTypeSwift);
  return swift;
}

void TypeSystemSwift::Initialize() {
  SwiftLanguageRuntime::Initialize();
  LanguageSet swift = GetSupportedLanguagesForTypes();
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                "Swift type system and AST context plug-in",
                                CreateTypeSystemInstance, swift, swift);
  plugin::dwarf::DWARFASTParser::RegisterPlugin(
      DWARFASTParserSwift::CreateInstance);
  npdb::PdbAstBuilder::RegisterPlugin(CreatePdbAstBuilder);
}

void TypeSystemSwift::Terminate() {
  npdb::PdbAstBuilder::UnregisterPlugin(CreatePdbAstBuilder);
  plugin::dwarf::DWARFASTParser::UnregisterPlugin(
      DWARFASTParserSwift::CreateInstance);
  PluginManager::UnregisterPlugin(CreateTypeSystemInstance);
  SwiftLanguageRuntime::Terminate();
}

/// \}

bool TypeSystemSwift::CheckFlagInCU(CompileUnit *cu, const char *flag) {
  AutoBool interop_enabled =
      ModuleList::GetGlobalModuleListProperties().GetSwiftEnableCxxInterop();
  switch (interop_enabled) {
  case AutoBool::True:
    return true;
  case AutoBool::False:
    return false;
  case AutoBool::Auto: {
    if (!cu)
      return false;
    lldb::ModuleSP module = cu->CalculateSymbolContextModule();
    if (!module)
      return false;
    auto *sym_file = module->GetSymbolFile();
    if (!sym_file)
      return false;
    std::string value;
    if (sym_file->GetCompileOption(flag, value, cu)) {
      LLDB_LOG_VERBOSE(GetLog(LLDBLog::Types),
                       "[CheckFlagInCU] Found flag {0} in CU: {1}", flag,
                       cu->GetPrimaryFile().GetFilename());
      return true;
    }
  }
  }
  LLDB_LOG_VERBOSE(GetLog(LLDBLog::Types),
                   "[CheckFlagInCU] Did not find flag {0} in CU: {1}", flag,
                   cu->GetPrimaryFile().GetFilename());
  return false;
}

bool TypeSystemSwift::IsForeignReferenceType(CompilerType type) {
  if (auto ts = type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>())
    return ts->IsForeignReferenceType(type.GetOpaqueQualType());
  return false;
}

bool TypeSystemSwift::IsCFType(CompilerType type) {
  if (auto ts = type.GetTypeSystem().dyn_cast_or_null<TypeSystemSwift>())
    return ts->IsCFType(type.GetOpaqueQualType());
  return false;
}

/// Determine whether this CU was compiled with C++ interop enabled.
bool TypeSystemSwift::ShouldEnableCXXInterop(CompileUnit *cu) {
  return CheckFlagInCU(cu, "-enable-experimental-cxx-interop");
}

bool TypeSystemSwift::ShouldEnableEmbeddedSwift(CompileUnit *cu) {
  return CheckFlagInCU(cu, "-enable-embedded-swift");
}

void TypeSystemSwift::Dump(llvm::raw_ostream &output, llvm::StringRef filter,
                           bool show_color) {
  // TODO: What to dump?
}

bool TypeSystemSwift::IsFloatingPointType(opaque_compiler_type_t type) {
  if (GetTypeInfo(type, nullptr) & eTypeIsFloat) {
    return true;
  }
  return false;
}

bool TypeSystemSwift::IsIntegerType(opaque_compiler_type_t type,
                                    bool &is_signed) {
  return (GetTypeInfo(type, nullptr) & eTypeIsInteger);
}

bool TypeSystemSwift::IsScalarType(opaque_compiler_type_t type) {
  if (!type)
    return false;

  return (GetTypeInfo(type, nullptr) & eTypeIsScalar) != 0;
}

CompilerType TypeSystemSwift::GetBuiltinRawPointerType(
    swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("BpD", flavor)));
}

CompilerType TypeSystemSwift::GetBuiltinUnknownObjectType(
    swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("BOD", flavor)));
}

CompilerType
TypeSystemSwift::GetBoolType(swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("SbD", flavor)));
}

CompilerType
TypeSystemSwift::GetUnsafeRawPointerType(swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("SVD", flavor)));
}

CompilerType TypeSystemSwift::GetUnsubstitutedFixedArrayType(
    swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("xq_BVD", flavor)));
}

CompilerType
TypeSystemSwift::GetUInt64Type(swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("s6UInt64VD", flavor)));
}

CompilerType
TypeSystemSwift::GetTaskPriorityType(swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("ScPD", flavor)));
}

CompilerType TypeSystemSwift::GetOptionalUnsafeRawPointerType(
    swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("SVSgD", flavor)));
}

CompilerType TypeSystemSwift::GetUnsafeCurrentTaskType(
    swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("SctD", flavor)));
}

CompilerType
TypeSystemSwift::GetUInt8Type(swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("s5UInt8VD", flavor)));
}

CompilerType TypeSystemSwift::GetAnyType(swift::Mangle::ManglingFlavor flavor) {
  return GetTypeFromMangledTypename(
      ConstString(SwiftLanguageRuntime::MakeMangledName("ypD", flavor)));
}

bool TypeSystemSwift::ShouldTreatScalarValueAsAddress(
    opaque_compiler_type_t type) {
  return Flags(GetTypeInfo(type, nullptr))
      .AnySet(eTypeInstanceIsPointer | eTypeIsReference);
}

llvm::Expected<uint32_t> TypeSystemSwift::GetIndexOfChildWithName(
    opaque_compiler_type_t type, llvm::StringRef name,
    ExecutionContext *exe_ctx, bool omit_empty_base_classes) {
  std::vector<uint32_t> child_indexes;
  size_t num_child_indexes = GetIndexOfChildMemberWithName(
      type, name, exe_ctx, omit_empty_base_classes, child_indexes);

  if (num_child_indexes == 1) {
    return child_indexes.front();
  }

  return llvm::createStringError("Type has no child named '%s'",
                                 name.str().c_str());
}

lldb::Format TypeSystemSwift::GetFormat(opaque_compiler_type_t type) {
  auto swift_flags = GetTypeInfo(type, nullptr);

  if (swift_flags & eTypeIsInteger)
    return eFormatDecimal;

  if (swift_flags & eTypeIsFloat)
    return eFormatFloat;

  if (swift_flags & eTypeIsPointer || swift_flags & eTypeIsClass)
    return eFormatAddressInfo;

  if (swift_flags & eTypeIsClass)
    return eFormatHex;

  if (swift_flags & eTypeIsGenericTypeParam)
    return eFormatUnsigned;

  if (swift_flags & eTypeIsFuncPrototype || swift_flags & eTypeIsBlock)
    return eFormatAddressInfo;

  return eFormatBytes;
}

unsigned TypeSystemSwift::GetPtrAuthKey(lldb::opaque_compiler_type_t type) {
  return 0;
}

unsigned
TypeSystemSwift::GetPtrAuthDiscriminator(lldb::opaque_compiler_type_t type) {
  return 0;
}

bool TypeSystemSwift::GetPtrAuthAddressDiversity(
    lldb::opaque_compiler_type_t type) {
  return false;
}

llvm::Expected<CompilerType> TypeSystemSwift::GetDereferencedType(
    lldb::opaque_compiler_type_t type, ExecutionContext *exe_ctx,
    std::string &deref_name, uint32_t &deref_byte_size,
    int32_t &deref_byte_offset, ValueObject *valobj, uint64_t &language_flags) {
  return llvm::createStringError("Swift types cannot be dereferenced");
}

namespace llvm {
llvm::raw_ostream &
operator<<(llvm::raw_ostream &os,
           TypeSystemSwift::NonTriviallyManagedReferenceKind k) {
  switch (k) {
  case TypeSystemSwift::NonTriviallyManagedReferenceKind::eWeak:
    os << "eWeak";
    break;
  case TypeSystemSwift::NonTriviallyManagedReferenceKind:: eUnowned:
    os << "eUnowned";
    break;
  case TypeSystemSwift::NonTriviallyManagedReferenceKind::eUnmanaged:
    os << "eUnmanaged";
    break;
  }
  return os;
}
} // namespace llvm
