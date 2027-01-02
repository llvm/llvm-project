//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/TypeSystem/Clike/TypeSystemClike.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"

#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::clike;

namespace {
struct TypeSystemClikeNameTest : public testing::Test {
  std::shared_ptr<TypeSystemClike> ts =
      std::make_shared<TypeSystemClike>(llvm::cantFail(
          clike::LanguageOpts::Create(llvm::Triple("x86_64-pc-linux-gnu"))));

  CompilerType GetInt() { return ts->GetBasicTypeFromAST(lldb::eBasicTypeInt); }
};
} // namespace

// A plain builtin's type name is just its spelling.
TEST_F(TypeSystemClikeNameTest, BuiltinName) {
  EXPECT_EQ(GetInt().GetTypeName(), "int");
  EXPECT_EQ(GetInt().GetDisplayTypeName(), "int");
  EXPECT_EQ(ts->GetBasicTypeFromAST(lldb::eBasicTypeUnsignedLong).GetTypeName(),
            "unsigned long");
}

TEST_F(TypeSystemClikeNameTest, InvalidBasicType) {
  EXPECT_FALSE(ts->GetBasicTypeFromAST(lldb::eBasicTypeInvalid));
}
