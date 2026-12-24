//===- unittests/Serialization/SerializedKindErrorTest.cpp ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Regression tests for how the AST record readers handle an invalid serialized
// "kind". Each test hands a reader a record whose kind is out of range (or, for
// nested name specifiers, null where a kind is required) and checks that the
// reader stops with an error instead of decoding the rest of the record.
//
// The record is built from the reader's own input format (for a nested name
// specifier: a depth, then one kind per level), so the tests do not depend on
// how the writer lays out the statement or type records that embed these
// values.
//
// The cases cover the readers that diagnose an invalid kind:
//   * DeclarationName, TemplateName, TemplateArgument and APValue - the
//     TableGen-generated readers.
//   * NestedNameSpecifier    - the shared readNestedNameSpecifier().
//   * NestedNameSpecifierLoc - readNestedNameSpecifierLoc().
//
// They also cover a reader built directly on DataStreamBasicReader that does
// not provide its own reportFatalError, as readers outside clang are, which
// relies on the default one.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/AbstractBasicReader.h"
#include "clang/AST/NestedNameSpecifier.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Driver/CreateInvocationFromArgs.h"
#include "clang/Frontend/ASTUnit.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Serialization/ASTReader.h"
#include "clang/Serialization/ASTRecordReader.h"
#include "clang/Serialization/ModuleManager.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitstream/BitstreamReader.h"
#include "llvm/Bitstream/BitstreamWriter.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace clang;

namespace {

// A value that is not a member of any of the kind enumerations tested here.
constexpr uint64_t OutOfRangeKind = 31;

// A nested name specifier record starts with its number of levels.
constexpr uint64_t SingleLevelDepth = 1;

constexpr uint64_t NullNestedNameSpecifierKind =
    static_cast<uint64_t>(NestedNameSpecifier::Kind::Null);

// The readers do not look at the code of the record they read.
constexpr unsigned SyntheticRecordCode = 1;

class SerializedKindErrorTest : public ::testing::Test {
protected:
  // Hands Read a reader positioned at the start of a record holding Operands,
  // and requires it to stop with ExpectedMessage.
  template <typename ReadFn>
  void expectRejected(ArrayRef<uint64_t> Operands, ReadFn Read,
                      StringRef ExpectedMessage) {
    // A record reader is constructed from an ASTReader. Load a trivial PCH to
    // get one; the contents of the PCH are never read.
    std::string SeedPath(TestDir.path("seed.h"));
    std::string PCHPath(TestDir.path("seed.pch"));
    std::string ConsumerPath(TestDir.path("consumer.cpp"));
    addFile("seed.h", "int seed;\n");
    addFile("consumer.cpp", "");

    CreateInvocationOptions CIOpts;
    CIOpts.VFS = vfs::createPhysicalFileSystem();
    DiagnosticOptions DiagOpts;
    IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
        CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
    CIOpts.Diags = Diags;
    {
      const char *Args[] = {"clang++",      "-std=c++20",     "-x",
                            "c++-header",   SeedPath.c_str(), "-o",
                            PCHPath.c_str()};
      std::shared_ptr<CompilerInvocation> Invocation =
          createInvocation(Args, CIOpts);
      ASSERT_TRUE(Invocation);
      Invocation->getFrontendOpts().DisableFree = false;
      CompilerInstance Instance(std::move(Invocation));
      Instance.setDiagnostics(Diags);
      Instance.getFrontendOpts().OutputFile = PCHPath;
      GeneratePCHAction Action;
      ASSERT_TRUE(Instance.ExecuteAction(Action));
      ASSERT_FALSE(Diags->hasErrorOccurred());
    }

    const char *Args[] = {"clang++",       "-std=c++20",
                          "-fsyntax-only", "-include-pch",
                          PCHPath.c_str(), ConsumerPath.c_str()};
    std::shared_ptr<CompilerInvocation> Invocation =
        createInvocation(Args, CIOpts);
    ASSERT_TRUE(Invocation);
    Invocation->getFrontendOpts().DisableFree = false;
    CompilerInstance Instance(std::move(Invocation));
    Instance.setDiagnostics(Diags);
    SyntaxOnlyAction Action;
    ASSERT_TRUE(Instance.createTarget());
    ASSERT_TRUE(
        Action.BeginSourceFile(Instance, Instance.getFrontendOpts().Inputs[0]));
    llvm::scope_exit EndSource([&] { Action.EndSourceFile(); });
    ASTReader *Reader = Instance.getASTReader().get();
    ASSERT_TRUE(Reader);

    // Encode the record as an unabbreviated bitstream record and load it
    // through the same entry point ASTReader uses for its records.
    SmallVector<char, 64> Buffer;
    {
      BitstreamWriter Writer(Buffer);
      Writer.EmitRecord(SyntheticRecordCode, Operands);
      Writer.FlushToWord();
    }
    BitstreamCursor Cursor(ArrayRef<uint8_t>(
        reinterpret_cast<const uint8_t *>(Buffer.data()), Buffer.size()));
    Expected<BitstreamEntry> Entry = Cursor.advance();
    ASSERT_TRUE(bool(Entry));
    ASSERT_EQ(Entry->Kind, BitstreamEntry::Record);
    ASTRecordReader Record(*Reader,
                           Reader->getModuleManager().getPrimaryModule());
    Expected<unsigned> Code = Record.readRecord(Cursor, Entry->ID);
    ASSERT_TRUE(bool(Code));

    // Reading the invalid kind must stop with a fatal error. That terminates
    // the process, so run it in a child process.
#if GTEST_HAS_DEATH_TEST
    EXPECT_EXIT(Read(Record), ::testing::ExitedWithCode(1),
                ::testing::HasSubstr(ExpectedMessage.str()));
#else
    GTEST_SKIP() << "death tests are not supported on this platform";
#endif
  }

private:
  // Creates a unique temporary directory and removes it when the test ends.
  unittest::TempDir TestDir{"serialized-kind-test", /*Unique=*/true};

  void addFile(StringRef Name, StringRef Contents) {
    std::error_code EC;
    raw_fd_ostream OS(TestDir.path(Name), EC);
    EXPECT_FALSE(EC);
    OS << Contents;
  }
};

TEST_F(SerializedKindErrorTest, OutOfRangeDeclarationNameKindIsRejected) {
  expectRejected(
      {OutOfRangeKind},
      [](ASTRecordReader &R) { (void)R.readDeclarationName(); },
      "invalid serialized DeclarationName::NameKind");
}

TEST_F(SerializedKindErrorTest, OutOfRangeTemplateNameKindIsRejected) {
  expectRejected(
      {OutOfRangeKind}, [](ASTRecordReader &R) { (void)R.readTemplateName(); },
      "invalid serialized TemplateName::NameKind");
}

TEST_F(SerializedKindErrorTest, OutOfRangeTemplateArgumentKindIsRejected) {
  expectRejected(
      {OutOfRangeKind},
      [](ASTRecordReader &R) { (void)R.readTemplateArgument(); },
      "invalid serialized TemplateArgument::ArgKind");
}

TEST_F(SerializedKindErrorTest, OutOfRangeAPValueKindIsRejected) {
  expectRejected(
      {OutOfRangeKind}, [](ASTRecordReader &R) { (void)R.readAPValue(); },
      "invalid serialized APValue::ValueKind");
}

TEST_F(SerializedKindErrorTest, OutOfRangeNestedNameSpecifierKindIsRejected) {
  expectRejected(
      {SingleLevelDepth, OutOfRangeKind},
      [](ASTRecordReader &R) { (void)R.readNestedNameSpecifier(); },
      "invalid serialized NestedNameSpecifier::Kind");
}

TEST_F(SerializedKindErrorTest, NullNestedNameSpecifierKindIsRejected) {
  expectRejected(
      {SingleLevelDepth, NullNestedNameSpecifierKind},
      [](ASTRecordReader &R) { (void)R.readNestedNameSpecifier(); },
      "unexpected null NestedNameSpecifier::Kind");
}

TEST_F(SerializedKindErrorTest,
       OutOfRangeNestedNameSpecifierLocKindIsRejected) {
  expectRejected(
      {SingleLevelDepth, OutOfRangeKind},
      [](ASTRecordReader &R) { (void)R.readNestedNameSpecifierLoc(); },
      "invalid serialized NestedNameSpecifier::Kind");
}

TEST_F(SerializedKindErrorTest, NullNestedNameSpecifierLocKindIsRejected) {
  expectRejected(
      {SingleLevelDepth, NullNestedNameSpecifierKind},
      [](ASTRecordReader &R) { (void)R.readNestedNameSpecifierLoc(); },
      "invalid serialized NestedNameSpecifier::Kind");
}

// A reader built directly on DataStreamBasicReader that, unlike
// ASTRecordReader, does not provide its own reportFatalError, so an invalid
// kind reaches the default one. It reads its values from a list of integers.
class MinimalStreamReader
    : public serialization::DataStreamBasicReader<MinimalStreamReader> {
public:
  MinimalStreamReader(ASTContext &Ctx, ArrayRef<uint64_t> Values)
      : DataStreamBasicReader(Ctx), Values(Values) {}

  uint64_t readUInt64() {
    uint64_t Value = Values.front();
    Values = Values.drop_front();
    return Value;
  }
  uint32_t readUInt32() { return uint32_t(readUInt64()); }
  bool readBool() { return readUInt64() != 0; }

  // The tests stop at the invalid kind, before any of these are read.
  IdentifierInfo *readIdentifier() { return nullptr; }
  Selector readSelector() { return Selector(); }
  SourceLocation readSourceLocation() { return SourceLocation(); }
  QualType readQualType() { return QualType(); }
  Stmt *readStmtRef() { return nullptr; }
  Decl *readDeclRef() { return nullptr; }

private:
  ArrayRef<uint64_t> Values;
};

// Hands Read a MinimalStreamReader that reads Values, and requires it to stop
// with ExpectedMessage.
template <typename ReadFn>
void expectRejectedByDefault(ArrayRef<uint64_t> Values, ReadFn Read,
                             StringRef ExpectedMessage) {
  // The reader needs an ASTContext; an empty translation unit provides one.
  std::unique_ptr<ASTUnit> AST = tooling::buildASTFromCode("");
  ASSERT_TRUE(AST);
  MinimalStreamReader Reader(AST->getASTContext(), Values);

#if GTEST_HAS_DEATH_TEST
  EXPECT_EXIT(Read(Reader), ::testing::ExitedWithCode(1),
              ::testing::HasSubstr(ExpectedMessage.str()));
#else
  GTEST_SKIP() << "death tests are not supported on this platform";
#endif
}

// The kind is read by a TableGen-generated reader.
TEST(DefaultReportFatalErrorTest, OutOfRangeDeclarationNameKindIsRejected) {
  expectRejectedByDefault(
      {OutOfRangeKind},
      [](MinimalStreamReader &R) { (void)R.readDeclarationName(); },
      "malformed or corrupted serialized AST data: invalid serialized "
      "DeclarationName::NameKind");
}

// The kind is read by the shared readNestedNameSpecifier().
TEST(DefaultReportFatalErrorTest, OutOfRangeNestedNameSpecifierKindIsRejected) {
  expectRejectedByDefault(
      {SingleLevelDepth, OutOfRangeKind},
      [](MinimalStreamReader &R) { (void)R.readNestedNameSpecifier(); },
      "malformed or corrupted serialized AST data: invalid serialized "
      "NestedNameSpecifier::Kind");
}

} // namespace
