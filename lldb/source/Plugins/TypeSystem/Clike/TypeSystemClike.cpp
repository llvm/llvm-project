//===-- TypeSystemClike.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TypeSystemClike.h"
#include "TypeName.h"

#include "lldb/Core/DumpDataExtractor.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Host/StreamFile.h"
#include "lldb/Symbol/Type.h"
#include "lldb/Target/Language.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Stream.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

using namespace lldb_private;

using clike::Desugar;

LLDB_PLUGIN_DEFINE(TypeSystemClike)

char TypeSystemClike::ID;

TypeSystemClike::TypeSystemClike(clike::LanguageOpts opts)
    : m_context(std::move(opts)) {}

TypeSystemClike::~TypeSystemClike() { ClearSymbolFileParsers(); }

CompilerType TypeSystemClike::GetCompilerType(clike::Type *type) {
  return CompilerType(weak_from_this(), type);
}

llvm::Expected<lldb::TypeSystemSP>
TypeSystemClike::Create(llvm::Triple triple) {
  llvm::Expected<clike::LanguageOpts> opts =
      clike::LanguageOpts::Create(std::move(triple));
  if (!opts)
    return opts.takeError();
  return std::make_shared<TypeSystemClike>(std::move(*opts));
}

lldb::TypeSystemSP TypeSystemClike::CreateInstance(lldb::LanguageType language,
                                                   Module *module,
                                                   Target *target) {
  return lldb::TypeSystemSP();
}

LanguageSet TypeSystemClike::GetSupportedLanguagesForTypes() {
  return LanguageSet();
}

LanguageSet TypeSystemClike::GetSupportedLanguagesForExpressions() {
  return LanguageSet();
}

void TypeSystemClike::Initialize() {
  PluginManager::RegisterPlugin(GetPluginNameStatic(),
                                "C/C++/Objective-C++ TypeSystem plug-in",
                                CreateInstance, GetSupportedLanguagesForTypes(),
                                GetSupportedLanguagesForExpressions());
}

void TypeSystemClike::Terminate() {
  PluginManager::UnregisterPlugin(CreateInstance);
}

std::string TypeSystemClike::DeclGetName(void *opaque_decl) { return {}; }

CompilerType TypeSystemClike::GetTypeForDecl(void *opaque_decl) {
  return CompilerType();
}

std::string TypeSystemClike::DeclContextGetName(void *opaque_decl_ctx) {
  return {};
}

std::string
TypeSystemClike::DeclContextGetScopeQualifiedName(void *opaque_decl_ctx) {
  return {};
}

bool TypeSystemClike::DeclContextIsClassMethod(void *opaque_decl_ctx) {
  return false;
}

bool TypeSystemClike::DeclContextIsContainedInLookup(
    void *opaque_decl_ctx, void *other_opaque_decl_ctx) {
  return false;
}

lldb::LanguageType
TypeSystemClike::DeclContextGetLanguage(void *opaque_decl_ctx) {
  return lldb::eLanguageTypeUnknown;
}

#ifndef NDEBUG
bool TypeSystemClike::Verify(lldb::opaque_compiler_type_t type) { return true; }
#endif

bool TypeSystemClike::IsArrayType(lldb::opaque_compiler_type_t type,
                                  CompilerType *element_type, uint64_t *size,
                                  bool *is_incomplete) {
  return false;
}

bool TypeSystemClike::IsAggregateType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t && t->IsAggregate();
}

bool TypeSystemClike::IsCharType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  if (!t)
    return false;
  return Desugar(t)->IsChar();
}

bool TypeSystemClike::IsCompleteType(lldb::opaque_compiler_type_t type) {
  return GetCompleteType(type);
}

bool TypeSystemClike::IsDefined(lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsFloatingPointType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t && t->GetEncoding() == lldb::eEncodingIEEE754;
}

bool TypeSystemClike::IsFunctionType(lldb::opaque_compiler_type_t type) {
  return false;
}

size_t TypeSystemClike::GetNumberOfFunctionArguments(
    lldb::opaque_compiler_type_t type) {
  return 0;
}

CompilerType
TypeSystemClike::GetFunctionArgumentAtIndex(lldb::opaque_compiler_type_t type,
                                            const size_t index) {
  return CompilerType();
}

bool TypeSystemClike::IsFunctionPointerType(lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsMemberFunctionPointerType(
    lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsMemberDataPointerType(
    lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsBlockPointerType(
    lldb::opaque_compiler_type_t type,
    CompilerType *function_pointer_type_ptr) {
  return false;
}

bool TypeSystemClike::IsIntegerType(lldb::opaque_compiler_type_t type,
                                    bool &is_signed) {
  is_signed = false;
  clike::Type *t = GetClikeType(type);
  return t && IsIntegerTypeImpl(*t, is_signed);
}

bool TypeSystemClike::IsIntegerTypeImpl(const clike::Type &type,
                                        bool &is_signed) {
  const clike::Type &t = *type.Desugar();
  if (!t.IsInteger()) {
    is_signed = false;
    return false;
  }
  is_signed = t.GetEncoding() == lldb::eEncodingSint;
  return true;
}

bool TypeSystemClike::IsScopedEnumerationType(
    lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsPossibleDynamicType(lldb::opaque_compiler_type_t type,
                                            CompilerType *target_type,
                                            bool check_cplusplus,
                                            bool check_objc) {
  return false;
}

bool TypeSystemClike::IsPointerType(lldb::opaque_compiler_type_t type,
                                    CompilerType *pointee_type) {
  return false;
}

bool TypeSystemClike::IsScalarType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t && (t->GetTypeInfo() & lldb::eTypeIsScalar);
}

bool TypeSystemClike::IsVoidType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return clike::IsVoid(t);
}

bool TypeSystemClike::CanPassInRegisters(const CompilerType &type) {
  return false;
}

bool TypeSystemClike::SupportsLanguage(lldb::LanguageType language) {
  return Language::LanguageIsCFamily(language);
}

bool TypeSystemClike::GetCompleteType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t && Desugar(t)->IsComplete();
}

uint32_t TypeSystemClike::GetPointerByteSize() {
  return m_context.GetLanguageOpts().GetBuiltinSizes().pointer_size;
}

CompilerType TypeSystemClike::GetPointerDiffType(bool is_signed) {
  return CompilerType();
}

CompilerType TypeSystemClike::GetSizeType() { return CompilerType(); }

unsigned TypeSystemClike::GetPtrAuthKey(lldb::opaque_compiler_type_t type) {
  return 0;
}

unsigned
TypeSystemClike::GetPtrAuthDiscriminator(lldb::opaque_compiler_type_t type) {
  return 0;
}

bool TypeSystemClike::GetPtrAuthAddressDiversity(
    lldb::opaque_compiler_type_t type) {
  return false;
}

std::string TypeSystemClike::GetTypeName(lldb::opaque_compiler_type_t type,
                                         bool BaseOnly) {
  if (!type)
    return {};
  return GetClikeType(type)->GetName();
}

std::string
TypeSystemClike::GetDisplayTypeName(lldb::opaque_compiler_type_t type) {
  if (!type)
    return {};
  return clike::BuildDisplayName(*GetClikeType(type));
}

uint32_t
TypeSystemClike::GetTypeInfo(lldb::opaque_compiler_type_t type,
                             CompilerType *pointee_or_element_compiler_type) {
  if (pointee_or_element_compiler_type)
    pointee_or_element_compiler_type->Clear();
  clike::Type *tt = GetClikeType(type);
  if (!tt)
    return 0;
  const clike::Type *t = tt;
  return t->GetTypeInfo();
}

lldb::LanguageType
TypeSystemClike::GetMinimumLanguage(lldb::opaque_compiler_type_t type) {
  clike::Type *tt = GetClikeType(type);
  if (tt)
    return Desugar(tt)->GetMinimumLanguage();
  return lldb::eLanguageTypeC_plus_plus;
}

lldb::TypeClass
TypeSystemClike::GetTypeClass(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t ? t->GetTypeClass() : lldb::eTypeClassInvalid;
}

CompilerType
TypeSystemClike::GetArrayElementType(lldb::opaque_compiler_type_t type,
                                     ExecutionContextScope *exe_scope) {
  return CompilerType();
}

CompilerType
TypeSystemClike::GetCanonicalType(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  if (!t)
    return CompilerType();
  // The 'canonical type' in LLDB's TypeSystem semantics is the type with all
  // typedef/cv sugar stripped.
  return GetCompilerType(Desugar(t));
}

CompilerType
TypeSystemClike::GetEnumerationIntegerType(lldb::opaque_compiler_type_t type) {
  return CompilerType();
}

int TypeSystemClike::GetFunctionArgumentCount(
    lldb::opaque_compiler_type_t type) {
  return 0;
}

CompilerType TypeSystemClike::GetFunctionArgumentTypeAtIndex(
    lldb::opaque_compiler_type_t type, size_t idx) {
  return CompilerType();
}

CompilerType
TypeSystemClike::GetFunctionReturnType(lldb::opaque_compiler_type_t type) {
  return CompilerType();
}

size_t
TypeSystemClike::GetNumMemberFunctions(lldb::opaque_compiler_type_t type) {
  return 0;
}

TypeMemberFunctionImpl
TypeSystemClike::GetMemberFunctionAtIndex(lldb::opaque_compiler_type_t type,
                                          size_t idx) {
  return TypeMemberFunctionImpl();
}

CompilerType
TypeSystemClike::GetPointeeType(lldb::opaque_compiler_type_t type) {
  return CompilerType();
}

CompilerType
TypeSystemClike::GetPointerType(lldb::opaque_compiler_type_t type) {
  return CompilerType();
}

const llvm::fltSemantics &
TypeSystemClike::GetFloatTypeSemantics(size_t byte_size, lldb::Format format) {
  return m_context.GetLanguageOpts().GetFloatTypeSemantics(byte_size, format);
}

llvm::Expected<uint64_t>
TypeSystemClike::GetBitSize(lldb::opaque_compiler_type_t type,
                            ExecutionContextScope *exe_scope) {
  clike::Type *tt = GetClikeType(type);
  if (!tt)
    return llvm::createStringError("invalid type");
  const clike::Type *t = Desugar(tt);
  if (std::optional<uint64_t> byte_size = t->GetByteSize())
    return *byte_size * 8;
  return llvm::createStringError("TypeSystemClike::GetBitSize: unknown size");
}

lldb::Encoding TypeSystemClike::GetEncoding(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t ? t->GetEncoding() : lldb::eEncodingInvalid;
}

lldb::Format TypeSystemClike::GetFormat(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  return t ? t->GetFormat() : lldb::eFormatDefault;
}

llvm::Expected<uint32_t>
TypeSystemClike::GetNumChildren(lldb::opaque_compiler_type_t type,
                                bool omit_empty_base_classes,
                                const ExecutionContext *exe_ctx) {
  return 0;
}

lldb::BasicType
TypeSystemClike::GetBasicTypeEnumeration(lldb::opaque_compiler_type_t type) {
  clike::Type *t = GetClikeType(type);
  if (!t)
    return lldb::eBasicTypeInvalid;
  return Desugar(t)->GetBasicTypeEnumeration();
}

uint32_t TypeSystemClike::GetNumFields(lldb::opaque_compiler_type_t type) {
  return 0;
}

CompilerType TypeSystemClike::GetFieldAtIndex(lldb::opaque_compiler_type_t type,
                                              size_t idx, std::string &name,
                                              uint64_t *bit_offset_ptr,
                                              uint32_t *bitfield_bit_size_ptr,
                                              bool *is_bitfield_ptr) {
  return CompilerType();
}

uint32_t
TypeSystemClike::GetNumDirectBaseClasses(lldb::opaque_compiler_type_t type) {
  return 0;
}

uint32_t
TypeSystemClike::GetNumVirtualBaseClasses(lldb::opaque_compiler_type_t type) {
  return 0;
}

CompilerType TypeSystemClike::GetDirectBaseClassAtIndex(
    lldb::opaque_compiler_type_t type, size_t idx, uint32_t *bit_offset_ptr) {
  return CompilerType();
}

CompilerType TypeSystemClike::GetVirtualBaseClassAtIndex(
    lldb::opaque_compiler_type_t type, size_t idx, uint32_t *bit_offset_ptr) {
  return CompilerType();
}

llvm::Expected<CompilerType> TypeSystemClike::GetDereferencedType(
    lldb::opaque_compiler_type_t type, ExecutionContext *exe_ctx,
    std::string &deref_name, uint32_t &deref_byte_size,
    int32_t &deref_byte_offset, ValueObject *valobj, uint64_t &language_flags) {
  return CompilerType();
}

llvm::Expected<ChildTypeInfo> TypeSystemClike::GetChildAtIndex(
    lldb::opaque_compiler_type_t type, ExecutionContext *exe_ctx, size_t idx,
    bool transparent_pointers, bool omit_empty_base_classes,
    bool ignore_array_bounds, ValueObject *valobj) {
  return ChildTypeInfo();
}

llvm::Expected<uint32_t>
TypeSystemClike::GetIndexOfChildWithName(lldb::opaque_compiler_type_t type,
                                         llvm::StringRef name,
                                         bool omit_empty_base_classes) {
  return 0;
}

size_t TypeSystemClike::GetIndexOfChildMemberWithName(
    lldb::opaque_compiler_type_t type, llvm::StringRef name,
    bool omit_empty_base_classes, std::vector<uint32_t> &child_indexes) {
  return 0;
}

#ifndef NDEBUG
LLVM_DUMP_METHOD void
TypeSystemClike::dump(lldb::opaque_compiler_type_t type) const {}
#endif

bool TypeSystemClike::DumpTypeValue(
    lldb::opaque_compiler_type_t type, Stream &s, lldb::Format format,
    const DataExtractor &data, lldb::offset_t data_offset,
    size_t data_byte_size, uint32_t bitfield_bit_size,
    uint32_t bitfield_bit_offset, ExecutionContextScope *exe_scope) {
  clike::Type *tt = GetClikeType(type);
  if (!tt)
    return false;
  const clike::Type *t = Desugar(tt);
  // This API is only meant for non-aggregate types.
  if (t->IsAggregate())
    return false;
  if (format == lldb::eFormatDefault)
    format = t->GetFormat();

  // Support larger data types as series of characters.
  uint32_t item_count = 1;
  switch (format) {
  case lldb::eFormatChar:
  case lldb::eFormatCharPrintable:
  case lldb::eFormatCharArray:
  case lldb::eFormatBytes:
  case lldb::eFormatUnicode8:
  case lldb::eFormatBytesWithASCII:
    item_count = data_byte_size;
    data_byte_size = 1;
    break;
  case lldb::eFormatUnicode16:
    item_count = data_byte_size / 2;
    data_byte_size = 2;
    break;
  case lldb::eFormatUnicode32:
    item_count = data_byte_size / 4;
    data_byte_size = 4;
    break;
  default:
    break;
  }
  return DumpDataExtractor(data, &s, data_offset, format, data_byte_size,
                           item_count, UINT32_MAX, LLDB_INVALID_ADDRESS,
                           bitfield_bit_size, bitfield_bit_offset, exe_scope);
}

void TypeSystemClike::DumpTypeDescription(lldb::opaque_compiler_type_t type,
                                          lldb::DescriptionLevel level) {
  StreamFile s(stdout, false);
  DumpTypeDescription(type, s, level);
}

void TypeSystemClike::DumpTypeDescription(lldb::opaque_compiler_type_t type,
                                          Stream &s,
                                          lldb::DescriptionLevel level) {
  clike::Type *tt = GetClikeType(type);
  if (!tt)
    return;
  clike::Type *t = Desugar(tt);

  // The current type description is just type type name.
  std::string name = GetTypeName(t, /*BaseOnly=*/false);
  if (!name.empty())
    s.PutCString(name);
}

void TypeSystemClike::Dump(llvm::raw_ostream &output, llvm::StringRef filter,
                           bool show_color) {}

bool TypeSystemClike::IsRuntimeGeneratedType(
    lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsPointerOrReferenceType(
    lldb::opaque_compiler_type_t type, CompilerType *pointee_type) {
  return false;
}

unsigned TypeSystemClike::GetTypeQualifiers(lldb::opaque_compiler_type_t type) {
  return 0;
}

std::optional<uint64_t>
TypeSystemClike::GetByteStride(lldb::opaque_compiler_type_t type) {
  // In C/C++/Objective-C, the size already includes any tail padding, so the
  // stride is the same as the size.
  llvm::Expected<uint64_t> bit_size = GetBitSize(type, nullptr);
  if (!bit_size) {
    llvm::consumeError(bit_size.takeError());
    return std::nullopt;
  }
  return llvm::divideCeil(*bit_size, 8);
}

std::optional<size_t>
TypeSystemClike::GetTypeBitAlign(lldb::opaque_compiler_type_t type,
                                 ExecutionContextScope *exe_scope) {
  clike::Type *tt = GetClikeType(type);
  if (!tt)
    return std::nullopt;
  const clike::Type *t = Desugar(tt);
  return t ? t->GetAlignmentInBits() : std::nullopt;
}

CompilerType TypeSystemClike::GetBuiltinTypeByName(llvm::StringRef name) {
  if (std::optional<clike::BuiltinType *> bt =
          m_context.GetBuiltinTypeByName(name))
    return GetCompilerType(*bt);
  return CompilerType();
}

CompilerType TypeSystemClike::GetBasicTypeFromAST(lldb::BasicType basic_type) {
  std::optional<clike::BuiltinKind> kind =
      clike::KnownBuiltinTypes::KindForBasicType(basic_type);
  if (!kind)
    return CompilerType();
  return GetCompilerType(m_context.GetBuiltinType(*kind));
}

CompilerType
TypeSystemClike::GetBuiltinTypeForEncodingAndBitSize(lldb::Encoding encoding,
                                                     size_t bit_size) {
  std::optional<clike::BuiltinKind> kind =
      m_context.GetBuiltinKindForEncodingAndBitSize(encoding, bit_size);
  if (!kind)
    return CompilerType();
  return GetCompilerType(m_context.GetBuiltinType(*kind));
}

bool TypeSystemClike::IsBeingDefined(lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsConst(lldb::opaque_compiler_type_t type) {
  return false;
}

uint32_t
TypeSystemClike::IsHomogeneousAggregate(lldb::opaque_compiler_type_t type,
                                        CompilerType *base_type_ptr) {
  return 0;
}

bool TypeSystemClike::IsPolymorphicClass(lldb::opaque_compiler_type_t type) {
  return false;
}

bool TypeSystemClike::IsTypedefType(lldb::opaque_compiler_type_t type) {
  return false;
}

CompilerType
TypeSystemClike::GetTypedefedType(lldb::opaque_compiler_type_t type) {
  return CompilerType();
}

bool TypeSystemClike::IsVectorType(lldb::opaque_compiler_type_t type,
                                   CompilerType *element_type, uint64_t *size) {
  return false;
}

CompilerType
TypeSystemClike::GetFullyUnqualifiedType(lldb::opaque_compiler_type_t type) {
  return CompilerType();
}

CompilerType
TypeSystemClike::GetNonReferenceType(lldb::opaque_compiler_type_t type) {
  return CompilerType(weak_from_this(), type);
}

bool TypeSystemClike::IsReferenceType(lldb::opaque_compiler_type_t type,
                                      CompilerType *pointee_type,
                                      bool *is_rvalue) {
  return false;
}
