//===- unittests/Lex/LiteralSupportTest.cpp - LiteralSupport tests --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Lex/LiteralSupport.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/FileSystemOptions.h"
#include "clang/Basic/LangOptions.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/Basic/TargetOptions.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBuffer.h"
#include "gtest/gtest.h"
#include <memory>
#include <utility>

namespace {
using namespace clang;

TEST(ExpandUCNsTest, AppendsUTF8) {
  llvm::SmallString<32> Buf("prefix:");
  EXPECT_TRUE(expandUCNs(Buf, ""));
  EXPECT_TRUE(expandUCNs(
      Buf, R"(a\u03B1\U0001F642\u{00003B2}\N{GREEK SMALL LETTER GAMMA}z)"));
  EXPECT_EQ(Buf.str(), reinterpret_cast<const char *>(
                           u8"prefix:a\u03B1\U0001F642\u03B2\u03B3z"));
}

TEST(ExpandUCNsTest, RejectsMalformedSpelling) {
  for (StringRef Spelling :
       {R"(\)", R"(\q)", " \\\n ", R"(\u12)", R"(\U0001)", R"(\u12xz)",
        R"(\u+123)", R"(\u-123)", R"(\u0x12)", R"(\u{123)", R"(\u{})",
        R"(\u{100000000})", R"(\uD800)", R"(\U00110000)", R"(\N)", R"(\N{})",
        R"(\N{SPACE)", R"(\N{INVALID NAME})"}) {
    SCOPED_TRACE(Spelling.str());
    llvm::SmallString<64> Buf("prefix:");
    EXPECT_FALSE(expandUCNs(Buf, Spelling));
    EXPECT_EQ(Buf.str().drop_front(7), Spelling);
    EXPECT_TRUE(Buf.str().starts_with("prefix:"));
  }
}

TEST(ExpandUCNsTest, PreservesSuffixAfterMalformedUCN) {
  llvm::SmallString<64> Buf("prefix:");
  EXPECT_FALSE(expandUCNs(Buf, R"(a\u03B1\q\u03B2)"));
  EXPECT_EQ(Buf.str(),
            reinterpret_cast<const char *>(u8"prefix:a\u03B1\\q\\u03B2"));
}

class NumericLiteralParserTest : public ::testing::Test {
protected:
  NumericLiteralParserTest()
      : FileMgr(FileMgrOpts),
        Diags(DiagnosticIDs::create(), DiagOpts, new IgnoringDiagConsumer()),
        SourceMgr(Diags, FileMgr), TargetOpts([] {
          TargetOptions Opts;
          Opts.Triple = "x86_64-unknown-linux-gnu";
          return Opts;
        }()),
        Target(TargetInfo::CreateTargetInfo(Diags, TargetOpts)) {}

  FileSystemOptions FileMgrOpts;
  FileManager FileMgr;
  DiagnosticOptions DiagOpts;
  DiagnosticsEngine Diags;
  SourceManager SourceMgr;
  LangOptions LangOpts;
  TargetOptions TargetOpts;
  IntrusiveRefCntPtr<TargetInfo> Target;
};

TEST_F(NumericLiteralParserTest, RejectsMalformedUCN) {
  // Simulates a stale-preamble numeric_constant whose byte range now lands on
  // a line-continuation backslash followed by whitespace.
  std::unique_ptr<llvm::MemoryBuffer> Buf =
      llvm::MemoryBuffer::getMemBuffer(" \\\n  ");
  FileID FID = SourceMgr.createFileID(std::move(Buf));
  SourceMgr.setMainFileID(FID);
  SourceLocation Loc = SourceMgr.getLocForStartOfFile(FID);

  StringRef Buffer = SourceMgr.getBufferData(FID);
  NumericLiteralParser Parser(Buffer.take_front(4), Loc, SourceMgr, LangOpts,
                              *Target, Diags);
  EXPECT_TRUE(Parser.hadError);
  EXPECT_TRUE(Diags.hasErrorOccurred());
}

} // namespace
