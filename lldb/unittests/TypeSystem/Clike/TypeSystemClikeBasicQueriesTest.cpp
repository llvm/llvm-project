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
struct TypeSystemClikeBasicQueriesTest : public testing::Test {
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
  CompilerType GetFloat() {
    return ts->GetBasicTypeFromAST(lldb::eBasicTypeFloat);
  }
};
} // namespace

// IsCharType recognizes the narrow char builtins by format+size, but not int
// (which shares the signed-integer encoding).
TEST_F(TypeSystemClikeBasicQueriesTest, IsCharType) {
  EXPECT_TRUE(GetChar().IsCharType());
  EXPECT_FALSE(GetInt().IsCharType());
}

// A floating point builtin reports IsFloatingPointType; an integer builtin
// does not.
TEST_F(TypeSystemClikeBasicQueriesTest, IsFloatingPointType) {
  EXPECT_TRUE(GetFloat().IsFloatingPointType());
  EXPECT_FALSE(GetInt().IsFloatingPointType());
}

// Signed and unsigned integer builtins report IsIntegerType with the correct
// signedness; nullptr_t (despite an unsigned encoding) does not.
TEST_F(TypeSystemClikeBasicQueriesTest, IsIntegerType) {
  bool is_signed = false;
  EXPECT_TRUE(ts->IsIntegerType(GetInt().GetOpaqueQualType(), is_signed));
  EXPECT_TRUE(is_signed);

  CompilerType unsigned_int =
      ts->GetBasicTypeFromAST(lldb::eBasicTypeUnsignedInt);
  EXPECT_TRUE(ts->IsIntegerType(unsigned_int.GetOpaqueQualType(), is_signed));
  EXPECT_FALSE(is_signed);

  CompilerType nullptr_t = ts->GetBasicTypeFromAST(lldb::eBasicTypeNullPtr);
  EXPECT_FALSE(ts->IsIntegerType(nullptr_t.GetOpaqueQualType(), is_signed));
}
