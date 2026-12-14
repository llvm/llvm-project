//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/TypeSystem/Clike/BuiltinTypes.h"
#include "Plugins/TypeSystem/Clike/Identifier.h"
#include "Plugins/TypeSystem/Clike/LanguageOpts.h"

#include "llvm/Support/Error.h"
#include "llvm/TargetParser/Triple.h"

#include "gtest/gtest.h"

using namespace lldb_private::clike;

namespace {
struct BuiltinTypesTest : public testing::Test {
  LanguageOpts opts =
      llvm::cantFail(LanguageOpts::Create(llvm::Triple("x86_64-pc-linux-gnu")));
  IdentifierMap identifiers;
  KnownBuiltinTypes builtins{opts, identifiers};
};
} // namespace

// Get() returns the same canonical instance for a given kind every time.
TEST_F(BuiltinTypesTest, GetIsStable) {
  BuiltinType *a = builtins.Get(BuiltinKind::Int);
  BuiltinType *b = builtins.Get(BuiltinKind::Int);
  EXPECT_EQ(a, b);
}

TEST_F(BuiltinTypesTest, IntAttributes) {
  BuiltinType *i = builtins.Get(BuiltinKind::Int);
  ASSERT_NE(i, nullptr);
  EXPECT_EQ(i->GetEncoding(), lldb::eEncodingSint);
  EXPECT_EQ(i->GetFormat(), lldb::eFormatDecimal);
  EXPECT_EQ(i->GetByteSize(), 4u);
  EXPECT_EQ(i->GetBuiltinKind(), BuiltinKind::Int);
  EXPECT_EQ(i->GetName().GetName(), "int");
  EXPECT_EQ(i->GetUnqualifiedName().GetName(), "int");
}

TEST_F(BuiltinTypesTest, BoolAttributes) {
  BuiltinType *b = builtins.Get(BuiltinKind::Bool);
  ASSERT_NE(b, nullptr);
  // bool and char share the unsigned/signed integer encodings with other
  // types, so the *format* (not the encoding) is what distinguishes them.
  EXPECT_EQ(b->GetEncoding(), lldb::eEncodingUint);
  EXPECT_EQ(b->GetFormat(), lldb::eFormatBoolean);
}

TEST_F(BuiltinTypesTest, VoidHasNoSize) {
  BuiltinType *v = builtins.Get(BuiltinKind::Void);
  ASSERT_NE(v, nullptr);
  EXPECT_FALSE(v->GetByteSize().has_value());
}

TEST_F(BuiltinTypesTest, Alignments) {
  auto align = [&](BuiltinKind kind) {
    return builtins.Get(kind)->GetAlignmentInBits();
  };
  EXPECT_FALSE(align(BuiltinKind::Void).has_value());
  EXPECT_EQ(align(BuiltinKind::Char), 8u);
  EXPECT_EQ(align(BuiltinKind::Int), 32u);
  EXPECT_EQ(align(BuiltinKind::Long), 64u);
  EXPECT_EQ(align(BuiltinKind::Double), 64u);
  EXPECT_EQ(align(BuiltinKind::LongDouble), 128u);
  EXPECT_EQ(align(BuiltinKind::Int128), 128u);
  EXPECT_EQ(align(BuiltinKind::NullPtr), 64u);

  LanguageOpts i386_opts =
      llvm::cantFail(LanguageOpts::Create(llvm::Triple("i386-pc-linux-gnu")));
  KnownBuiltinTypes i386_builtins{i386_opts, identifiers};
  EXPECT_EQ(i386_builtins.Get(BuiltinKind::Double)->GetAlignmentInBits(), 32u);
  EXPECT_EQ(i386_builtins.Get(BuiltinKind::LongLong)->GetAlignmentInBits(),
            32u);
}

// Builtin types that aren't one of the enumerated ones get the alignment of
// the enumerated type with the same encoding and size, or of the matching
// `_BitInt`.
TEST_F(BuiltinTypesTest, BespokeAlignments) {
  EXPECT_EQ(builtins.GetAlignmentInBits(lldb::eEncodingSint, 4), 32u);
  EXPECT_EQ(builtins.GetAlignmentInBits(lldb::eEncodingIEEE754, 16), 128u);
  // `_BitInt(24)` and `_BitInt(256)`.
  EXPECT_EQ(builtins.GetAlignmentInBits(lldb::eEncodingSint, 3), 32u);
  EXPECT_EQ(builtins.GetAlignmentInBits(lldb::eEncodingUint, 32), 64u);
  EXPECT_FALSE(
      builtins.GetAlignmentInBits(lldb::eEncodingIEEE754, 3).has_value());
  EXPECT_FALSE(builtins.GetAlignmentInBits(lldb::eEncodingSint, std::nullopt)
                   .has_value());
  EXPECT_FALSE(
      builtins.GetAlignmentInBits(lldb::eEncodingVector, 16).has_value());
}

TEST_F(BuiltinTypesTest, MatchCanonicalSpelling) {
  std::optional<BuiltinType *> matched =
      builtins.Match("int", lldb::eEncodingSint, /*byte_size=*/4);
  EXPECT_EQ(matched, builtins.Get(BuiltinKind::Int));
}

TEST_F(BuiltinTypesTest, MatchAlternativeSpelling) {
  std::optional<BuiltinType *> matched =
      builtins.Match("long unsigned int", lldb::eEncodingUint, /*byte_size=*/8);
  EXPECT_EQ(matched, builtins.Get(BuiltinKind::UnsignedLong));
}

TEST_F(BuiltinTypesTest, MatchWrongSizeFails) {
  EXPECT_EQ(builtins.Match("int", lldb::eEncodingSint, /*byte_size=*/8),
            std::nullopt);
}

TEST_F(BuiltinTypesTest, MatchUnknownNameFails) {
  EXPECT_EQ(builtins.Match("MyCustomType", lldb::eEncodingSint,
                           /*byte_size=*/4),
            std::nullopt);
}

TEST_F(BuiltinTypesTest, MatchByNameAlternativeSpelling) {
  EXPECT_EQ(builtins.MatchByName("unsigned"),
            builtins.Get(BuiltinKind::UnsignedInt));
  EXPECT_EQ(builtins.MatchByName("_Bool"), builtins.Get(BuiltinKind::Bool));
  EXPECT_EQ(builtins.MatchByName("nonexistent"), std::nullopt);
}

TEST_F(BuiltinTypesTest, NullPtrTypeInfo) {
  BuiltinType *nullptr_t = builtins.Get(BuiltinKind::NullPtr);
  ASSERT_NE(nullptr_t, nullptr);
  EXPECT_EQ(nullptr_t->GetByteSize(), 8u);
  EXPECT_EQ(nullptr_t->GetTypeInfo(), lldb::eTypeHasValue);
  EXPECT_EQ(builtins.MatchByName("decltype(nullptr)"), nullptr_t);
}

TEST_F(BuiltinTypesTest, KindForEncodingAndBitSize) {
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 32),
            BuiltinKind::Int);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingUint, 32),
            BuiltinKind::UnsignedInt);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingIEEE754, 64),
            BuiltinKind::Double);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 128),
            BuiltinKind::Int128);
  // Bit sizes round up to whole bytes: 7 bits is a 1-byte type.
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 7),
            BuiltinKind::SignedChar);
  // Rounding up only helps when the resulting byte width has a builtin: no
  // C type is 3 bytes wide, so a 17- or 24-bit register has no type here.
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 17),
            std::nullopt);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingUint, 24),
            std::nullopt);
  // Widths and encodings with no builtin.
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 256),
            std::nullopt);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingIEEE754, 8),
            std::nullopt);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingVector, 32),
            std::nullopt);
}

// We pick certaion 'expected' types for some encodings/sizes even though
// multiple possible types would match. Some edge cases rely on this such
// as the use of registers in expressions.
TEST_F(BuiltinTypesTest, KindForEncodingAndBitSizeTieBreaks) {
  // 1-byte signed is `signed char`, not the implementation-defined-signedness
  // `char`.
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 8),
            BuiltinKind::SignedChar);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingUint, 8),
            BuiltinKind::UnsignedChar);
  // 8-byte integers are `long`, not `long long` (both are 8 bytes on LP64).
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingSint, 64),
            BuiltinKind::Long);
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingUint, 64),
            BuiltinKind::UnsignedLong);
  // 16-byte float is `long double`.
  EXPECT_EQ(builtins.KindForEncodingAndBitSize(lldb::eEncodingIEEE754, 128),
            BuiltinKind::LongDouble);
}

// KindForEncodingAndBitSize only returns types that have the requested size on
// the target.
TEST(BuiltinTypesTargetTest, KindForEncodingAndBitSizeUsesTargetSizes) {
  auto kind_for = [](llvm::StringRef triple, lldb::Encoding encoding,
                     size_t bit_size) {
    LanguageOpts opts =
        llvm::cantFail(LanguageOpts::Create(llvm::Triple(triple)));
    IdentifierMap identifiers;
    KnownBuiltinTypes builtins(opts, identifiers);
    return builtins.KindForEncodingAndBitSize(encoding, bit_size);
  };

  // ILP32: `long` is 4 bytes, so 8-byte integers are `long long`. The x87
  // `long double` is 12 bytes.
  EXPECT_EQ(kind_for("i386-pc-linux-gnu", lldb::eEncodingSint, 32),
            BuiltinKind::Int);
  EXPECT_EQ(kind_for("i386-pc-linux-gnu", lldb::eEncodingSint, 64),
            BuiltinKind::LongLong);
  EXPECT_EQ(kind_for("i386-pc-linux-gnu", lldb::eEncodingIEEE754, 96),
            BuiltinKind::LongDouble);
  EXPECT_EQ(kind_for("i386-pc-linux-gnu", lldb::eEncodingIEEE754, 128),
            std::nullopt);

  // LLP64: `long` is 4 bytes and `long double` is the same as `double`.
  EXPECT_EQ(kind_for("x86_64-pc-windows-msvc", lldb::eEncodingUint, 64),
            BuiltinKind::UnsignedLongLong);
  EXPECT_EQ(kind_for("x86_64-pc-windows-msvc", lldb::eEncodingIEEE754, 64),
            BuiltinKind::Double);
  EXPECT_EQ(kind_for("x86_64-pc-windows-msvc", lldb::eEncodingIEEE754, 128),
            std::nullopt);

  // arm64 Darwin: `long double` is 8 bytes, so nothing is a 16-byte float.
  EXPECT_EQ(kind_for("arm64-apple-macosx", lldb::eEncodingSint, 64),
            BuiltinKind::Long);
  EXPECT_EQ(kind_for("arm64-apple-macosx", lldb::eEncodingIEEE754, 128),
            std::nullopt);
}
