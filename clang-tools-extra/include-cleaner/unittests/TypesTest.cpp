//===-- TypesTest.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang-include-cleaner/Types.h"
#include "TypesInternal.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclObjC.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/FileSystemOptions.h"
#include "clang/Testing/TestAST.h"
#include "clang/Tooling/Inclusions/StandardLibrary.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace clang::include_cleaner {
namespace {
using testing::ElementsAre;
using testing::IsEmpty;
using testing::UnorderedElementsAre;

// Matches an Include* on the specified line;
MATCHER_P(line, N, "") { return arg->Line == (unsigned)N; }

TEST(RecordedIncludesTest, Match) {
  // We're using synthetic data, but need a FileManager to obtain FileEntry*s.
  // Ensure it doesn't do any actual IO.
  FileManager FM(FileSystemOptions{});
  FileEntryRef A = FM.getVirtualFileRef("/path/a", /*Size=*/0, time_t{});
  FileEntryRef B = FM.getVirtualFileRef("/path/b", /*Size=*/0, time_t{});

  Includes Inc;
  Inc.add(Include{"a", A, SourceLocation(), 1});
  Inc.add(Include{"a2", A, SourceLocation(), 2});
  Inc.add(Include{"b", B, SourceLocation(), 3});
  Inc.add(Include{"vector", B, SourceLocation(), 4});
  Inc.add(Include{"vector", B, SourceLocation(), 5});
  Inc.add(Include{"missing", std::nullopt, SourceLocation(), 6});

  EXPECT_THAT(Inc.match(A), ElementsAre(line(1), line(2)));
  EXPECT_THAT(Inc.match(B), ElementsAre(line(3), line(4), line(5)));
  EXPECT_THAT(Inc.match(*tooling::stdlib::Header::named("<vector>")),
              ElementsAre(line(4), line(5)));
}

TEST(RecordedIncludesTest, MatchVerbatim) {
  FileManager FM(FileSystemOptions{});
  Includes Inc;

  // By default, a verbatim header only matches includes with the same spelling.
  auto Foo =
      FM.getVirtualFileRef("repo/lib/include/rel/foo.h", /*Size=*/0, time_t{});
  Inc.add(Include{"lib/include/rel/foo.h", Foo, SourceLocation(), 1});
  Inc.add(Include{"rel/foo.h", Foo, SourceLocation(), 2});
  EXPECT_THAT(Inc.match(Header("<rel/foo.h>")), ElementsAre(line(2)));

  // A verbatim header can match another spelling if the search path
  // suggests it's equivalent.
  auto Bar =
      FM.getVirtualFileRef("repo/lib/include/rel/bar.h", /*Size=*/0, time_t{});
  Inc.addSearchDirectory("repo/");
  Inc.addSearchDirectory("repo/lib/include");
  Inc.add(Include{"lib/include/rel/bar.h", Bar, SourceLocation(), 3});
  Inc.add(Include{"rel/bar.h", Bar, SourceLocation(), 4});
  EXPECT_THAT(Inc.match(Header("<rel/bar.h>")),
              UnorderedElementsAre(line(3), line(4)));

  // We don't apply this logic to system headers, though.
  auto Vector =
      FM.getVirtualFileRef("repo/lib/include/vector", /*Size=*/0, time_t{});
  Inc.add(Include{"lib/include/vector", Vector, SourceLocation(), 5});
  EXPECT_THAT(Inc.match(Header(*tooling::stdlib::Header::named("<vector>"))),
              IsEmpty());
}

TEST(RecordedIncludesTest, MatchVerbatimMixedAbsoluteRelative) {
  FileManager FM(FileSystemOptions{});
  Includes Inc;

  auto Foo =
      FM.getVirtualFileRef("/working/rel1/rel2/foo.h", /*Size=*/0, time_t{});
  Inc.addSearchDirectory("rel1");
  Inc.addSearchDirectory("rel1/rel2");
  Inc.add(Include{"rel2/foo.h", Foo, SourceLocation(), 1});
  EXPECT_THAT(Inc.match(Header("<foo.h>")), IsEmpty());

  Inc = Includes{};
  auto Bar = FM.getVirtualFileRef("rel1/rel2/bar.h", /*Size=*/0, time_t{});
  Inc.addSearchDirectory("/working/rel1");
  Inc.addSearchDirectory("/working/rel1/rel2");
  Inc.add(Include{"rel2/bar.h", Bar, SourceLocation(), 1});
  EXPECT_THAT(Inc.match(Header("<bar.h>")), IsEmpty());
}

TEST(NormalizePathTest, RemovesDotSegments) {
  EXPECT_EQ(normalizePath("foo/./bar/../baz").str(), "foo/baz");
  EXPECT_EQ(normalizePath("/foo/./bar").str(), "/foo/bar");
  EXPECT_EQ(normalizePath("/foo/../bar").str(), "/bar");
  EXPECT_EQ(normalizePath("foo/bar/").str(), "foo/bar");
}

TEST(NormalizePathTest, CanonicalizesSeparators) {
  EXPECT_EQ(normalizePath("foo\\bar").str(), "foo/bar");
}

TEST(NormalizePathTest, PreservesRootPath) {
  EXPECT_EQ(normalizePath("/").str(), "/");
}

TEST(TypesTest, SymbolPrintingObjC) {
  TestInputs Inputs("@interface MyClass\n"
                    "- (void)myMethod:(int)x;\n"
                    "+ (void)myClassMethod;\n"
                    "@property int myProp;\n"
                    "@end\n");
  Inputs.ExtraArgs.push_back("-x");
  Inputs.ExtraArgs.push_back("objective-c");
  TestAST AST(Inputs);

  ObjCMethodDecl *InstanceMethod = nullptr;
  ObjCMethodDecl *ClassMethod = nullptr;
  ObjCPropertyDecl *Property = nullptr;
  for (Decl *D : AST.context().getTranslationUnitDecl()->decls()) {
    if (auto *ID = dyn_cast<ObjCInterfaceDecl>(D)) {
      for (ObjCMethodDecl *M : ID->methods()) {
        if (M->getSelector().getAsString() == "myMethod:")
          InstanceMethod = M;
        else if (M->getSelector().getAsString() == "myClassMethod")
          ClassMethod = M;
      }
      for (ObjCPropertyDecl *P : ID->properties()) {
        Property = P;
      }
    }
  }

  auto SymbolToString = [](const Symbol &S) {
    std::string Str;
    llvm::raw_string_ostream OS(Str);
    OS << S;
    return OS.str();
  };

  ASSERT_NE(InstanceMethod, nullptr);
  ASSERT_NE(ClassMethod, nullptr);
  ASSERT_NE(Property, nullptr);
  EXPECT_EQ(SymbolToString(Symbol(*InstanceMethod)), "-[MyClass myMethod:]");
  EXPECT_EQ(SymbolToString(Symbol(*ClassMethod)), "+[MyClass myClassMethod]");
  EXPECT_EQ(SymbolToString(Symbol(*Property)), "-[MyClass myProp]");
  EXPECT_EQ(Symbol(*InstanceMethod).name(), "-[MyClass myMethod:]");
  EXPECT_EQ(Symbol(*ClassMethod).name(), "+[MyClass myClassMethod]");
  EXPECT_EQ(Symbol(*Property).name(), "-[MyClass myProp]");
}

} // namespace
} // namespace clang::include_cleaner
