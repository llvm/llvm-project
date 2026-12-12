//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/SymbolFile/NativePDB/PdbAstBuilder.h"
#include "Plugins/SymbolFile/NativePDB/PdbAstBuilderClang.h"
#include "Plugins/SymbolFile/NativePDB/SymbolFileNativePDB.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/Symbol/ClangTestUtils.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::npdb;

TEST(PdbAstBuilderTest, GetBuilder) {
  SubsystemRAII<FileSystem, HostInfo, SymbolFileNativePDB> subsystems;

  // SymbolFileNativePDB provides the builder for TypeSystemClang, and each
  // type system has one builder.
  clang_utils::TypeSystemClangHolder holder("ast");
  PdbAstBuilder *builder = PdbAstBuilder::GetBuilder(*holder.GetAST());
  EXPECT_TRUE(llvm::isa_and_nonnull<PdbAstBuilderClang>(builder));
  EXPECT_EQ(PdbAstBuilder::GetBuilder(*holder.GetAST()), builder);

  // Without a plugin for it, a type system has no builder, but the type
  // systems that already have one keep it.
  PdbAstBuilder::UnregisterPlugin(PdbAstBuilderClang::CreateInstance);
  clang_utils::TypeSystemClangHolder other("other");
  EXPECT_EQ(PdbAstBuilder::GetBuilder(*other.GetAST()), nullptr);
  EXPECT_EQ(PdbAstBuilder::GetBuilder(*holder.GetAST()), builder);
}
