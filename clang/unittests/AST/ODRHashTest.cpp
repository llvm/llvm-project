//===- ODRHashTest.cpp - ODR fingerprint policies --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ODRHash.h"
#include "clang/Frontend/ASTUnit.h"
#include "clang/Tooling/Tooling.h"
#include "gtest/gtest.h"

using namespace clang;

namespace {
unsigned hash(llvm::StringRef Code, ODRHash::HashMode Mode) {
  auto AST = tooling::buildASTFromCodeWithArgs(Code, {"-std=c++17"}, "test.cpp");
  EXPECT_TRUE(AST);
  if (!AST)
    return 0;
  auto &Context = AST->getASTContext();
  auto Decls = Context.getTranslationUnitDecl()->lookup(&Context.Idents.get("S"));
  EXPECT_FALSE(Decls.empty());
  if (Decls.empty())
    return 0;
  ODRHash Hasher;
  if (const auto *Record = dyn_cast<CXXRecordDecl>(Decls.front()))
    Hasher.AddCXXRecordDecl(Record, Mode);
  else
    Hasher.AddEnumDecl(cast<EnumDecl>(Decls.front()), Mode);
  return Hasher.CalculateHash();
}

constexpr auto TypeLayout = ODRHash::HashMode::TypeLayout;
constexpr auto FullDefinition = ODRHash::HashMode::FullDefinition;

TEST(ODRHash, RecordPolicies) {
  const char *Base = "struct S { int field; };";
  for (const char *Equivalent : {
           "struct S { int field; static double value; void method() {} };",
           "using I = int; struct S { I field; };"}) {
    EXPECT_EQ(hash(Base, TypeLayout), hash(Equivalent, TypeLayout));
    EXPECT_NE(hash(Base, FullDefinition), hash(Equivalent, FullDefinition));
  }
  for (auto Mode : {TypeLayout, FullDefinition})
    EXPECT_NE(hash(Base, Mode), hash("struct S { double field; };", Mode));
}

TEST(ODRHash, FieldNormalization) {
  const char *Base = "struct S { int field = 1; unsigned bits : 8; };";
  for (const char *Equivalent : {
           "struct S { int field; unsigned bits : 8; };",
           "struct S { int field = 2; unsigned bits : 8; };",
           "struct S { int field = 1; unsigned bits : 4 + 4; };"}) {
    EXPECT_EQ(hash(Base, TypeLayout), hash(Equivalent, TypeLayout));
    EXPECT_NE(hash(Base, FullDefinition), hash(Equivalent, FullDefinition));
  }
  for (auto Mode : {TypeLayout, FullDefinition})
    EXPECT_NE(hash(Base, Mode),
              hash("struct S { int field = 1; unsigned bits : 16; };", Mode));
}

TEST(ODRHash, EnumPolicies) {
  const char *Base = "enum S : int { Value = 1 };";
  const char *ChangedValue = "enum S : int { Value = 2 };";
  EXPECT_EQ(hash(Base, TypeLayout), hash(ChangedValue, TypeLayout));
  EXPECT_NE(hash(Base, FullDefinition), hash(ChangedValue, FullDefinition));
  for (auto Mode : {TypeLayout, FullDefinition})
    EXPECT_NE(hash(Base, Mode), hash("enum S : long { Value = 1 };", Mode));
}
} // namespace
