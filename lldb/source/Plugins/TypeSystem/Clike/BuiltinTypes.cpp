//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "BuiltinTypes.h"
#include "Identifier.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/MathExtras.h"

using namespace lldb_private;
using namespace lldb_private::clike;

// LLVM RTTI discriminator; see Type.cpp for details.
char lldb_private::clike::BuiltinType::ID = 0;

uint32_t BuiltinType::GetTypeInfo() const {
  // std::nullptr_t is neither a scalar nor an integer to match Clang's
  // modelling, but it is technically an unsigned integer.
  if (m_kind == BuiltinKind::NullPtr)
    return lldb::eTypeHasValue;
  uint32_t info = lldb::eTypeIsBuiltIn | lldb::eTypeHasValue;
  switch (m_encoding) {
  case lldb::eEncodingSint:
    info |= lldb::eTypeIsScalar | lldb::eTypeIsInteger | lldb::eTypeIsSigned;
    break;
  case lldb::eEncodingUint:
    info |= lldb::eTypeIsScalar | lldb::eTypeIsInteger;
    break;
  case lldb::eEncodingIEEE754:
    info |= lldb::eTypeIsScalar | lldb::eTypeIsFloat | lldb::eTypeIsSigned;
    break;
  default:
    break;
  }
  return info;
}

namespace {
/// Static description of one builtin kind. Byte sizes are target-dependent and
/// therefore not part of this table.
struct BuiltinDesc {
  BuiltinKind kind;
  lldb::Encoding encoding;
  lldb::Format format;
  /// The lldb::BasicType this kind corresponds to.
  lldb::BasicType basic_type;
  /// True if the C++ integral promotions ([conv.prom]) apply to this kind:
  /// bool, the character types, and the integer types ranked below int.
  bool is_promotable;
  /// Known spellings for this type. The first name is the canonical name that
  /// is most commonly used. The rest are alternative spellings different
  /// compilers emit (e.g. GCC writes "long unsigned int" where Clang writes
  /// "unsigned long"). Unused slots are null.
  std::array<const char *, 3> spellings;
};

// clang-format off
constexpr BuiltinDesc kDescs[] = {
    {BuiltinKind::Void,             lldb::eEncodingInvalid, lldb::eFormatDefault,   lldb::eBasicTypeVoid,             false, {"void", nullptr, nullptr}},
    {BuiltinKind::Bool,             lldb::eEncodingUint,    lldb::eFormatBoolean,   lldb::eBasicTypeBool,             true,  {"bool", "_Bool", nullptr}},
    {BuiltinKind::Char,             lldb::eEncodingSint,    lldb::eFormatChar,      lldb::eBasicTypeChar,             true,  {"char", nullptr, nullptr}},
    {BuiltinKind::SignedChar,       lldb::eEncodingSint,    lldb::eFormatChar,      lldb::eBasicTypeSignedChar,       true,  {"signed char", nullptr, nullptr}},
    {BuiltinKind::UnsignedChar,     lldb::eEncodingUint,    lldb::eFormatChar,      lldb::eBasicTypeUnsignedChar,     true,  {"unsigned char", nullptr, nullptr}},
    {BuiltinKind::WCharT,           lldb::eEncodingSint,    lldb::eFormatChar,      lldb::eBasicTypeWChar,            true,  {"wchar_t", nullptr, nullptr}},
    {BuiltinKind::Char8,            lldb::eEncodingUint,    lldb::eFormatUnicode8,  lldb::eBasicTypeChar8,            true,  {"char8_t", nullptr, nullptr}},
    {BuiltinKind::Char16,           lldb::eEncodingUint,    lldb::eFormatUnicode16, lldb::eBasicTypeChar16,           true,  {"char16_t", nullptr, nullptr}},
    {BuiltinKind::Char32,           lldb::eEncodingUint,    lldb::eFormatUnicode32, lldb::eBasicTypeChar32,           true,  {"char32_t", nullptr, nullptr}},
    {BuiltinKind::Short,            lldb::eEncodingSint,    lldb::eFormatDecimal,   lldb::eBasicTypeShort,            true,  {"short", "short int", nullptr}},
    {BuiltinKind::UnsignedShort,    lldb::eEncodingUint,    lldb::eFormatUnsigned,  lldb::eBasicTypeUnsignedShort,    true,  {"unsigned short", "short unsigned int", "unsigned short int"}},
    {BuiltinKind::Int,              lldb::eEncodingSint,    lldb::eFormatDecimal,   lldb::eBasicTypeInt,              false, {"int", nullptr, nullptr}},
    {BuiltinKind::UnsignedInt,      lldb::eEncodingUint,    lldb::eFormatUnsigned,  lldb::eBasicTypeUnsignedInt,      false, {"unsigned int", "unsigned", nullptr}},
    {BuiltinKind::Long,             lldb::eEncodingSint,    lldb::eFormatDecimal,   lldb::eBasicTypeLong,             false, {"long", "long int", nullptr}},
    {BuiltinKind::UnsignedLong,     lldb::eEncodingUint,    lldb::eFormatUnsigned,  lldb::eBasicTypeUnsignedLong,     false, {"unsigned long", "long unsigned int", "unsigned long int"}},
    {BuiltinKind::LongLong,         lldb::eEncodingSint,    lldb::eFormatDecimal,   lldb::eBasicTypeLongLong,         false, {"long long", "long long int", nullptr}},
    {BuiltinKind::UnsignedLongLong, lldb::eEncodingUint,    lldb::eFormatUnsigned,  lldb::eBasicTypeUnsignedLongLong, false, {"unsigned long long", "long long unsigned int", "unsigned long long int"}},
    {BuiltinKind::Int128,           lldb::eEncodingSint,    lldb::eFormatDecimal,   lldb::eBasicTypeInt128,           false, {"__int128", nullptr, nullptr}},
    {BuiltinKind::UnsignedInt128,   lldb::eEncodingUint,    lldb::eFormatUnsigned,  lldb::eBasicTypeUnsignedInt128,   false, {"unsigned __int128", "__int128 unsigned", nullptr}},
    {BuiltinKind::Float,            lldb::eEncodingIEEE754, lldb::eFormatFloat,     lldb::eBasicTypeFloat,            false, {"float", nullptr, nullptr}},
    {BuiltinKind::Double,           lldb::eEncodingIEEE754, lldb::eFormatFloat,     lldb::eBasicTypeDouble,           false, {"double", nullptr, nullptr}},
    {BuiltinKind::LongDouble,       lldb::eEncodingIEEE754, lldb::eFormatFloat,     lldb::eBasicTypeLongDouble,       false, {"long double", nullptr, nullptr}},
    {BuiltinKind::NullPtr,          lldb::eEncodingUint,    lldb::eFormatHex,       lldb::eBasicTypeNullPtr,          false, {"std::nullptr_t", "decltype(nullptr)", "nullptr_t"}},
};
// clang-format on

// Verify table contents
static_assert(std::size(kDescs) == static_cast<size_t>(BuiltinKind::NumKinds),
              "not all types described?");

/// Check that the enum values match the table elements.
constexpr bool DescsAreInKindOrder() {
  for (size_t i = 0; i != std::size(kDescs); ++i)
    if (static_cast<size_t>(kDescs[i].kind) != i)
      return false;
  return true;
}
static_assert(DescsAreInKindOrder(),
              "kDescs must list the kinds in BuiltinKind order");

const BuiltinDesc &DescFor(BuiltinKind kind) {
  return kDescs[static_cast<size_t>(kind)];
}

/// The size in bytes of a builtin type on the target, or nullopt for void. If
/// the symbol reader reports a different size, Match() fails and a bespoke type
/// with the reported size is created instead.
std::optional<uint64_t> ByteSizeFor(BuiltinKind kind,
                                    const LanguageOpts::BuiltinSizes &sizes) {
  switch (kind) {
  case BuiltinKind::Void:
    return std::nullopt;
  case BuiltinKind::Char:
  case BuiltinKind::SignedChar:
  case BuiltinKind::UnsignedChar:
  case BuiltinKind::Char8:
    return 1;
  case BuiltinKind::Bool:
    return sizes.bool_size;
  case BuiltinKind::Char16:
    return sizes.char16_size;
  case BuiltinKind::Char32:
    return sizes.char32_size;
  case BuiltinKind::WCharT:
    return sizes.wchar_size;
  case BuiltinKind::Short:
  case BuiltinKind::UnsignedShort:
    return sizes.short_size;
  case BuiltinKind::Int:
  case BuiltinKind::UnsignedInt:
    return sizes.int_size;
  case BuiltinKind::Long:
  case BuiltinKind::UnsignedLong:
    return sizes.long_size;
  case BuiltinKind::LongLong:
  case BuiltinKind::UnsignedLongLong:
    return sizes.long_long_size;
  case BuiltinKind::Int128:
  case BuiltinKind::UnsignedInt128:
    // `__int128` is 128 bits wide on every target.
    return 16;
  case BuiltinKind::Float:
    return sizes.float_size;
  case BuiltinKind::Double:
    return sizes.double_size;
  case BuiltinKind::LongDouble:
    return sizes.long_double_size;
  case BuiltinKind::NullPtr:
    return sizes.pointer_size;
  case BuiltinKind::NumKinds:
    break;
  }
  return std::nullopt;
}

/// The alignment (in bits) of a builtin type on the given target, or nullopt
/// for types without an alignment (void).
std::optional<uint64_t>
AlignmentFor(BuiltinKind kind, const LanguageOpts::BuiltinAlignments &aligns) {
  switch (kind) {
  case BuiltinKind::Void:
    return std::nullopt;
  case BuiltinKind::Char:
  case BuiltinKind::SignedChar:
  case BuiltinKind::UnsignedChar:
  case BuiltinKind::Char8:
    return 8;
  case BuiltinKind::Bool:
    return aligns.bool_align;
  case BuiltinKind::Char16:
    return aligns.char16_align;
  case BuiltinKind::Char32:
    return aligns.char32_align;
  case BuiltinKind::WCharT:
    return aligns.wchar_align;
  case BuiltinKind::Short:
  case BuiltinKind::UnsignedShort:
    return aligns.short_align;
  case BuiltinKind::Int:
  case BuiltinKind::UnsignedInt:
    return aligns.int_align;
  case BuiltinKind::Long:
  case BuiltinKind::UnsignedLong:
    return aligns.long_align;
  case BuiltinKind::LongLong:
  case BuiltinKind::UnsignedLongLong:
    return aligns.long_long_align;
  case BuiltinKind::Int128:
  case BuiltinKind::UnsignedInt128:
    return aligns.int128_align;
  case BuiltinKind::Float:
    return aligns.float_align;
  case BuiltinKind::Double:
    return aligns.double_align;
  case BuiltinKind::LongDouble:
    return aligns.long_double_align;
  case BuiltinKind::NullPtr:
    return aligns.pointer_align;
  case BuiltinKind::NumKinds:
    break;
  }
  return std::nullopt;
}
} // namespace

lldb::BasicType BuiltinType::GetBasicTypeEnumeration() const {
  // A bespoke builtin created from raw DWARF attributes has no known kind and
  // therefore no basic type.
  if (!m_kind)
    return lldb::eBasicTypeInvalid;
  return DescFor(*m_kind).basic_type;
}

bool BuiltinType::IsPromotableInteger() const {
  return m_kind && DescFor(*m_kind).is_promotable;
}

bool BuiltinType::IsInteger() const {
  if (m_kind == BuiltinKind::NullPtr)
    return false;
  return m_encoding == lldb::eEncodingSint || m_encoding == lldb::eEncodingUint;
}

// Candidate types for KindForEncodingAndBitSize in order of preference.
constexpr BuiltinKind kSintBySize[] = {
    BuiltinKind::SignedChar, BuiltinKind::Short,    BuiltinKind::Int,
    BuiltinKind::Long,       BuiltinKind::LongLong, BuiltinKind::Int128};
constexpr BuiltinKind kUintBySize[] = {
    BuiltinKind::UnsignedChar,     BuiltinKind::UnsignedShort,
    BuiltinKind::UnsignedInt,      BuiltinKind::UnsignedLong,
    BuiltinKind::UnsignedLongLong, BuiltinKind::UnsignedInt128};
constexpr BuiltinKind kFloatBySize[] = {BuiltinKind::Float, BuiltinKind::Double,
                                        BuiltinKind::LongDouble};

std::optional<BuiltinKind>
KnownBuiltinTypes::KindForEncodingAndBitSize(lldb::Encoding encoding,
                                             size_t bit_size) const {
  llvm::ArrayRef<BuiltinKind> candidates;
  switch (encoding) {
  case lldb::eEncodingSint:
    candidates = kSintBySize;
    break;
  case lldb::eEncodingUint:
    candidates = kUintBySize;
    break;
  case lldb::eEncodingIEEE754:
    candidates = kFloatBySize;
    break;
  default:
    return std::nullopt;
  }
  const uint64_t byte_size = llvm::divideCeil(bit_size, 8);
  for (BuiltinKind kind : candidates)
    if (Get(kind)->GetByteSize() == byte_size)
      return kind;
  return std::nullopt;
}

std::optional<BuiltinKind>
KnownBuiltinTypes::KindForBasicType(lldb::BasicType basic_type) {
  for (const BuiltinDesc &desc : kDescs)
    if (desc.basic_type == basic_type)
      return desc.kind;
  return std::nullopt;
}

KnownBuiltinTypes::KnownBuiltinTypes(const LanguageOpts &opts,
                                     IdentifierMap &identifiers)
    : m_opts(opts) {
  const LanguageOpts::BuiltinSizes &sizes = opts.GetBuiltinSizes();
  const LanguageOpts::BuiltinAlignments &aligns = opts.GetBuiltinAlignments();
  m_storage.reserve(std::size(kDescs));
  for (const BuiltinDesc &desc : kDescs) {
    auto type = std::make_unique<BuiltinType>(
        identifiers.getWithStaticStorageStr(desc.spellings[0]),
        ByteSizeFor(desc.kind, sizes), AlignmentFor(desc.kind, aligns),
        desc.encoding, desc.format, desc.kind);
    m_by_kind[static_cast<size_t>(desc.kind)] = type.get();
    m_storage.push_back(std::move(type));
  }
}

std::optional<BuiltinType *>
KnownBuiltinTypes::Match(llvm::StringRef name, lldb::Encoding encoding,
                         std::optional<uint64_t> byte_size) const {
  for (const BuiltinDesc &desc : kDescs) {
    if (desc.encoding != encoding)
      continue;
    BuiltinType *type = Get(desc.kind);
    if (type->GetByteSize() != byte_size)
      continue;
    for (const char *spelling : desc.spellings) {
      if (spelling && name == spelling)
        return type;
    }
  }
  return std::nullopt;
}

std::optional<BuiltinType *>
KnownBuiltinTypes::MatchByName(llvm::StringRef name) const {
  for (const BuiltinDesc &desc : kDescs)
    for (const char *spelling : desc.spellings)
      if (spelling && name == spelling)
        return Get(desc.kind);
  return std::nullopt;
}

std::optional<uint64_t>
KnownBuiltinTypes::GetAlignmentInBits(lldb::Encoding encoding,
                                      std::optional<uint64_t> byte_size) const {
  if (!byte_size || *byte_size == 0)
    return std::nullopt;
  for (const BuiltinDesc &desc : kDescs) {
    BuiltinType *type = Get(desc.kind);
    if (desc.encoding == encoding && type->GetByteSize() == byte_size)
      return type->GetAlignmentInBits();
  }
  switch (encoding) {
  case lldb::eEncodingSint:
  case lldb::eEncodingUint:
    return m_opts.GetBitIntAlignInBits(*byte_size * 8);
  default:
    return std::nullopt;
  }
}
