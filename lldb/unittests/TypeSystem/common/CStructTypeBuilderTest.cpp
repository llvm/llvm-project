//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/TypeSystem/common/CStructTypeBuilder.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"

#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;

namespace {

/// The CStructTypeBuilder tests, run against every TypeSystem that supports
/// building C structs.
class CStructTypeBuilderTest
    : public testing::TestWithParam<TypeSystemSP (*)()> {
protected:
  SubsystemRAII<FileSystem, HostInfo> subsystems;

  void SetUp() override { m_ts = GetParam()(); }

  CompilerType GetInt(unsigned bits) {
    return m_ts->GetBuiltinTypeForEncodingAndBitSize(eEncodingSint, bits);
  }

  /// The name and byte offset of the field of \p type at \p idx.
  std::pair<std::string, uint64_t> GetField(CompilerType type, size_t idx) {
    std::string name;
    uint64_t bit_offset = 0;
    type.GetFieldAtIndex(idx, name, &bit_offset, nullptr, nullptr);
    return {name, bit_offset / 8};
  }

  uint64_t GetByteSize(CompilerType type) {
    return llvm::cantFail(type.GetByteSize(nullptr));
  }

  TypeSystemSP m_ts;
};

/// Lays out the fields like a C compiler: each at the next multiple of its
/// alignment, and the struct padded to a multiple of its largest alignment.
TEST_P(CStructTypeBuilderTest, Struct) {
  CStructTypeBuilder builder(m_ts, "S");
  builder.AddField("c", GetInt(8));
  builder.AddField("i", GetInt(32));
  builder.AddField("s", GetInt(16));
  llvm::Expected<CompilerType> s_or_err = builder.Finish();
  ASSERT_THAT_EXPECTED(s_or_err, llvm::Succeeded());
  CompilerType s = *s_or_err;

  EXPECT_EQ(s.GetTypeName().GetStringRef(), "S");
  EXPECT_TRUE(s.IsCompleteType());
  ASSERT_EQ(s.GetNumFields(), 3u);
  EXPECT_EQ(GetField(s, 0), std::make_pair(std::string("c"), uint64_t(0)));
  EXPECT_EQ(GetField(s, 1), std::make_pair(std::string("i"), uint64_t(4)));
  EXPECT_EQ(GetField(s, 2), std::make_pair(std::string("s"), uint64_t(8)));
  EXPECT_EQ(GetByteSize(s), 12u);
  EXPECT_EQ(s.GetTypeBitAlign(nullptr), 32u);
}

/// A struct can be used as the type of a field of another struct.
TEST_P(CStructTypeBuilderTest, NestedStruct) {
  CStructTypeBuilder inner_builder(m_ts, "Inner");
  inner_builder.AddField("a", GetInt(64));
  inner_builder.AddField("b", GetInt(8));
  llvm::Expected<CompilerType> inner = inner_builder.Finish();
  ASSERT_THAT_EXPECTED(inner, llvm::Succeeded());

  CStructTypeBuilder outer_builder(m_ts, "Outer");
  outer_builder.AddField("c", GetInt(8));
  outer_builder.AddField("inner", *inner);
  llvm::Expected<CompilerType> outer_or_err = outer_builder.Finish();
  ASSERT_THAT_EXPECTED(outer_or_err, llvm::Succeeded());
  CompilerType outer = *outer_or_err;

  ASSERT_EQ(outer.GetNumFields(), 2u);
  EXPECT_EQ(GetField(outer, 1),
            std::make_pair(std::string("inner"), uint64_t(8)));
  EXPECT_EQ(GetByteSize(outer), 24u);
}

/// All fields of a union are at offset 0.
TEST_P(CStructTypeBuilderTest, Union) {
  CStructTypeBuilder builder(m_ts, "U", /*is_union=*/true);
  builder.AddField("c", GetInt(8));
  builder.AddField("l", GetInt(64));
  builder.AddField("s", GetInt(16));
  llvm::Expected<CompilerType> u_or_err = builder.Finish();
  ASSERT_THAT_EXPECTED(u_or_err, llvm::Succeeded());
  CompilerType u = *u_or_err;

  ASSERT_EQ(u.GetNumFields(), 3u);
  EXPECT_EQ(GetField(u, 0), std::make_pair(std::string("c"), uint64_t(0)));
  EXPECT_EQ(GetField(u, 1), std::make_pair(std::string("l"), uint64_t(0)));
  EXPECT_EQ(GetField(u, 2), std::make_pair(std::string("s"), uint64_t(0)));
  EXPECT_EQ(GetByteSize(u), 8u);
}

/// A struct without fields is complete and empty.
TEST_P(CStructTypeBuilderTest, Empty) {
  CStructTypeBuilder builder(m_ts, "E");
  llvm::Expected<CompilerType> e = builder.Finish();
  ASSERT_THAT_EXPECTED(e, llvm::Succeeded());
  EXPECT_TRUE(e->IsCompleteType());
  EXPECT_EQ(e->GetNumFields(), 0u);
}

/// A field with an invalid type fails the whole struct rather than producing a
/// struct with the wrong layout.
TEST_P(CStructTypeBuilderTest, InvalidFieldType) {
  CStructTypeBuilder builder(m_ts, "S");
  builder.AddField("i", GetInt(32));
  builder.AddField("bad", CompilerType());
  EXPECT_THAT_EXPECTED(
      builder.Finish(),
      llvm::FailedWithMessage("field 'bad' has an invalid type"));
}

/// Same for a field with a type from another TypeSystem.
TEST_P(CStructTypeBuilderTest, FieldTypeFromOtherTypeSystem) {
  TypeSystemSP other_ts = GetParam()();
  CStructTypeBuilder builder(m_ts, "S");
  builder.AddField(
      "i", other_ts->GetBuiltinTypeForEncodingAndBitSize(eEncodingSint, 32));
  EXPECT_THAT_EXPECTED(
      builder.Finish(),
      llvm::FailedWithMessage(
          "the type of field 'i' belongs to a different TypeSystem"));
}

/// All errors are reported, not just the first one.
TEST_P(CStructTypeBuilderTest, MultipleErrors) {
  CStructTypeBuilder builder(m_ts, "S");
  builder.AddField("a", CompilerType());
  builder.AddField("i", GetInt(32));
  builder.AddField("b", CompilerType());
  EXPECT_THAT_EXPECTED(builder.Finish(), llvm::FailedWithMessage(
                                             "field 'a' has an invalid type; "
                                             "field 'b' has an invalid type"));
}

TypeSystemSP CreateTypeSystemClang() {
  return std::make_shared<TypeSystemClang>("test",
                                           llvm::Triple("x86_64-pc-linux-gnu"));
}

INSTANTIATE_TEST_SUITE_P(TypeSystemClang, CStructTypeBuilderTest,
                         testing::Values(CreateTypeSystemClang));

} // namespace
