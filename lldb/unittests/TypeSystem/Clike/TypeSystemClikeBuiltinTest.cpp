//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/TypeSystem/Clike/TypeSystemClike.h"

#include "llvm/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::clike;

namespace {
struct TypeSystemClikeBuiltinTest : public testing::Test {
  std::shared_ptr<TypeSystemClike> ts =
      std::make_shared<TypeSystemClike>(llvm::cantFail(
          clike::LanguageOpts::Create(llvm::Triple("x86_64-pc-linux-gnu"))));

  CompilerType GetInt() { return ts->GetBasicTypeFromAST(lldb::eBasicTypeInt); }
  CompilerType GetChar() {
    return ts->GetBasicTypeFromAST(lldb::eBasicTypeChar);
  }
  CompilerType GetVoid() {
    return ts->GetBasicTypeFromAST(lldb::eBasicTypeVoid);
  }
};
} // namespace

TEST_F(TypeSystemClikeBuiltinTest, VoidAndScalar) {
  EXPECT_TRUE(GetVoid().IsVoidType());
  EXPECT_FALSE(GetInt().IsVoidType());
  EXPECT_TRUE(GetInt().IsScalarType());
  EXPECT_FALSE(GetVoid().IsScalarType());
  EXPECT_FALSE(GetInt().IsAggregateType());
  EXPECT_TRUE(GetInt().IsCompleteType());
}

TEST_F(TypeSystemClikeBuiltinTest, Layout) {
  EXPECT_EQ(llvm::expectedToOptional(GetInt().GetByteSize(nullptr)), 4u);
  EXPECT_EQ(GetInt().GetByteStride(), 4u);
  EXPECT_EQ(GetInt().GetTypeBitAlign(nullptr), 32u);
  EXPECT_FALSE(llvm::expectedToOptional(GetVoid().GetByteSize(nullptr)));
  EXPECT_EQ(ts->GetPointerByteSize(), 8u);
}

TEST_F(TypeSystemClikeBuiltinTest, Classification) {
  CompilerType i = GetInt();
  EXPECT_EQ(i.GetEncoding(), lldb::eEncodingSint);
  EXPECT_EQ(i.GetFormat(), lldb::eFormatDecimal);
  EXPECT_EQ(i.GetTypeClass(), lldb::eTypeClassBuiltin);
  EXPECT_EQ(i.GetCanonicalType(), i);
  EXPECT_TRUE(i.GetTypeInfo() & lldb::eTypeIsBuiltIn);
  EXPECT_TRUE(i.GetTypeInfo() & lldb::eTypeIsInteger);
  EXPECT_TRUE(ts->SupportsLanguage(lldb::eLanguageTypeC99));
  EXPECT_FALSE(ts->SupportsLanguage(lldb::eLanguageTypeSwift));
}
