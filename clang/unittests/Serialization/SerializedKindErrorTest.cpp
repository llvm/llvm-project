//===- unittests/Serialization/SerializedKindErrorTest.cpp ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Regression tests for how the AST readers handle a serialized "kind" that is
// out of range. Each test builds a PCH, rewrites a value's serialized kind to
// an invalid value in the bitstream, then loads the PCH and checks that the
// reader stops with a malformed-file error instead of decoding the rest of the
// corrupted input.
//
// The cases cover the readers that decode a serialized kind:
//   * DeclarationName        - the TableGen-generated reader.
//   * NestedNameSpecifier    - the hand-written readNestedNameSpecifier().
//   * NestedNameSpecifierLoc - the hand-written readNestedNameSpecifierLoc().
//
//===----------------------------------------------------------------------===//

#include "clang/AST/DeclarationName.h"
#include "clang/AST/NestedNameSpecifier.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Driver/CreateInvocationFromArgs.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Serialization/ASTBitCodes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Bitstream/BitstreamReader.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gtest/gtest.h"

#include <climits>
#include <optional>
#include <string>
#include <vector>

using namespace llvm;
using namespace clang;

namespace {

// ---------------------------------------------------------------------------
// Rewrites one serialized "kind" operand in a PCH to an out-of-range value,
// leaving the rest of the file byte-identical. Navigation reuses
// llvm::BitstreamCursor (the same reader llvm-bcanalyzer uses); the only thing
// added on top is capturing a target operand's bit offset and overwriting it in
// place. The old and new kind values both fit in a single VBR6 chunk, so the
// rewrite is length-preserving and does not reflow the rest of the stream.
// ---------------------------------------------------------------------------
class BitstreamKindFlipper {
public:
  enum class Target {
    // DeclarationName kind in EXPR_CXX_DEPENDENT_SCOPE_DECL_REF.
    DeclarationName,
    // NestedNameSpecifier kind in TYPE_DEPENDENT_NAME's qualifier.
    NestedNameSpecifier,
    // NestedNameSpecifier kind in EXPR_CXX_DEPENDENT_SCOPE_DECL_REF's
    // qualifier, which is serialized as a NestedNameSpecifierLoc.
    NestedNameSpecifierLoc,
  };

  explicit BitstreamKindFlipper(ArrayRef<uint8_t> Bytes)
      : Data(Bytes.begin(), Bytes.end()) {}

  // Returns the number of kinds rewritten (0 on a parse error or no match).
  unsigned flip(Target What, unsigned NewKind) {
    BitstreamCursor Stream(Data);
    // Consume the 'CPCH' AST-file magic.
    for (unsigned Want : {'C', 'P', 'C', 'H'}) {
      Expected<SimpleBitstreamCursor::word_t> MaybeByte = Stream.Read(8);
      if (!MaybeByte) {
        consumeError(MaybeByte.takeError());
        return 0;
      }
      if (*MaybeByte != Want)
        return 0;
    }
    unsigned Flipped = 0;
    // The top level is a sequence of blocks terminated by the end of the
    // stream; walk each one.
    while (!Stream.AtEndOfStream()) {
      Expected<BitstreamEntry> MaybeEntry = Stream.advance();
      if (!MaybeEntry) {
        consumeError(MaybeEntry.takeError());
        break;
      }
      if (MaybeEntry->Kind != BitstreamEntry::SubBlock)
        break;
      if (Error E =
              enterAndWalk(Stream, MaybeEntry->ID, What, NewKind, Flipped)) {
        consumeError(std::move(E));
        break;
      }
    }
    return Flipped;
  }

  ArrayRef<uint8_t> bytes() const { return Data; }

private:
  std::vector<uint8_t> Data;
  BitstreamBlockInfo BlockInfo;

  // Returns the operand index holding the serialized kind to corrupt for the
  // targeted record, or -1 if this record is not a target.
  static int matchKind(Target What, uint64_t Code, ArrayRef<uint64_t> V) {
    switch (What) {
    case Target::DeclarationName:
      // DependentScopeDeclRefExpr serializes a DeclarationNameInfo; for an
      // operator name the DeclarationName kind is operand 7.
      if (static_cast<serialization::StmtCode>(Code) ==
              serialization::EXPR_CXX_DEPENDENT_SCOPE_DECL_REF &&
          V.size() > 7 &&
          static_cast<DeclarationName::NameKind>(V[7]) ==
              DeclarationName::CXXOperatorName)
        return 7;
      return -1;
    case Target::NestedNameSpecifier:
      // DependentNameType serializes a single-level NestedNameSpecifier
      // qualifier; operand 1 is the depth and operand 2 is the kind.
      if (static_cast<serialization::TypeCode>(Code) ==
              serialization::TYPE_DEPENDENT_NAME &&
          V.size() > 2 && V[1] == 1 &&
          static_cast<NestedNameSpecifier::Kind>(V[2]) ==
              NestedNameSpecifier::Kind::Type)
        return 2;
      return -1;
    case Target::NestedNameSpecifierLoc:
      // DependentScopeDeclRefExpr serializes its qualifier as a
      // NestedNameSpecifierLoc; operand 2 is the depth and operand 3 is the
      // kind.
      if (static_cast<serialization::StmtCode>(Code) ==
              serialization::EXPR_CXX_DEPENDENT_SCOPE_DECL_REF &&
          V.size() > 3 && V[2] == 1 &&
          static_cast<NestedNameSpecifier::Kind>(V[3]) ==
              NestedNameSpecifier::Kind::Type)
        return 3;
      return -1;
    }
    return -1;
  }

  // Overwrite NBits of Value into the byte buffer starting at absolute bit
  // position BitOffset, least-significant bit first.
  void setValue(uint64_t BitOffset, unsigned NBits, uint64_t Value) {
    for (unsigned I = 0; I < NBits; ++I) {
      uint64_t Bit = BitOffset + I;
      uint8_t &Byte = Data[Bit / CHAR_BIT];
      unsigned Mask = 1u << (Bit % CHAR_BIT);
      if ((Value >> I) & 1)
        Byte |= Mask;
      else
        Byte &= ~Mask;
    }
  }

  // Enter the sub-block identified by BlockID (or absorb a BLOCKINFO block) and
  // walk its contents.
  Error enterAndWalk(BitstreamCursor &Stream, unsigned BlockID, Target What,
                     unsigned NewKind, unsigned &Flipped) {
    if (BlockID == bitc::BLOCKINFO_BLOCK_ID) {
      // ReadBlockInfoBlock() enters and consumes the whole block itself.
      Expected<std::optional<BitstreamBlockInfo>> MaybeInfo =
          Stream.ReadBlockInfoBlock();
      if (!MaybeInfo)
        return MaybeInfo.takeError();
      if (*MaybeInfo) {
        BlockInfo = std::move(**MaybeInfo);
        Stream.setBlockInfo(&BlockInfo);
      }
      return Error::success();
    }
    if (Error E = Stream.EnterSubBlock(BlockID))
      return E;
    while (true) {
      Expected<BitstreamEntry> MaybeEntry = Stream.advance();
      if (!MaybeEntry)
        return MaybeEntry.takeError();
      BitstreamEntry Entry = *MaybeEntry;
      switch (Entry.Kind) {
      case BitstreamEntry::Error:
        return createStringError(inconvertibleErrorCode(), "bitstream error");
      case BitstreamEntry::EndBlock:
        return Error::success();
      case BitstreamEntry::SubBlock:
        if (Error E = enterAndWalk(Stream, Entry.ID, What, NewKind, Flipped))
          return E;
        break;
      case BitstreamEntry::Record:
        if (Error E = handleRecord(Stream, Entry.ID, What, NewKind, Flipped))
          return E;
        break;
      }
    }
  }

  Error handleRecord(BitstreamCursor &Stream, unsigned AbbrevID, Target What,
                     unsigned NewKind, unsigned &Flipped) {
    // We can only capture per-operand bit offsets from unabbreviated records,
    // so decode those by hand below and skip everything else. Our target
    // records are written unabbreviated (their writers don't opt into an
    // abbreviation); if that ever changed they'd be skipped here, nothing would
    // be flipped, and the test's ASSERT_GT(Flipped, 0) would catch it.
    if (AbbrevID != bitc::UNABBREV_RECORD) {
      return Stream.skipRecord(AbbrevID).takeError();
    }
    // Read the record by hand (rather than readRecord()) so we can capture the
    // bit offset of each operand. The layout is: code, numops, then numops
    // VBR6 operands.
    Expected<uint64_t> Code = Stream.ReadVBR64(6);
    if (!Code)
      return Code.takeError();
    Expected<uint64_t> NumOps = Stream.ReadVBR64(6);
    if (!NumOps)
      return NumOps.takeError();
    SmallVector<uint64_t, 16> Vals;
    SmallVector<uint64_t, 16> Offsets;
    SmallVector<unsigned, 16> Widths;
    for (uint64_t I = 0; I < *NumOps; ++I) {
      uint64_t Off = Stream.GetCurrentBitNo();
      Expected<uint64_t> V = Stream.ReadVBR64(6);
      if (!V)
        return V.takeError();
      Vals.push_back(*V);
      Offsets.push_back(Off);
      Widths.push_back((unsigned)(Stream.GetCurrentBitNo() - Off));
    }
    int KindIdx = matchKind(What, *Code, Vals);
    // Rewrite only if the original kind occupies exactly one VBR6 chunk
    // (Widths[KindIdx] == 6) and the replacement also fits in one chunk
    // (NewKind < 32, since a VBR6 chunk holds 5 data bits plus a "continue"
    // flag). That keeps the field 6 bits wide, so nothing downstream shifts.
    if (KindIdx >= 0 && Widths[KindIdx] == 6 && NewKind < 32) {
      setValue(Offsets[KindIdx], /*NBits=*/6, NewKind);
      ++Flipped;
    }
    return Error::success();
  }
};

// The value written over a serialized kind to make it invalid. Any value that
// is not a member of the reader's kind enum works; it must stay below 32 so it
// still fits in a single VBR6 chunk, keeping the rewrite length-preserving (see
// BitstreamKindFlipper). 31 is the largest such value and is far beyond every
// serialized kind enum; if one ever grew to include it the reader would accept
// the value and the test would no longer see the error, flagging the staleness.
constexpr unsigned OutOfRangeKind = 31;

class SerializedKindErrorTest : public ::testing::Test {
protected:
  // Build a PCH from SeedSrc, rewrite the targeted serialized kind to an
  // out-of-range value, then compile ConsumerSrc against the corrupted PCH and
  // require the reader to exit with ExpectedMessage.
  void expectRejectedKind(StringRef SeedSrc, StringRef ConsumerSrc,
                          BitstreamKindFlipper::Target Target,
                          StringRef ExpectedMessage) {
    addFile("seed.h", SeedSrc);
    std::string SeedPath(TestDir.path("seed.h"));
    std::string PCHPath(TestDir.path("seed.pch"));

    // 1. Generate a PCH from the seed header.
    {
      CreateInvocationOptions CIOpts;
      CIOpts.VFS = vfs::createPhysicalFileSystem();
      DiagnosticOptions DiagOpts;
      IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
          CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
      CIOpts.Diags = Diags;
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
      ASSERT_TRUE(sys::fs::exists(PCHPath));
    }

    // 2. Rewrite the serialized kind to an out-of-range value.
    {
      auto Buf = MemoryBuffer::getFile(PCHPath, /*IsText=*/false);
      ASSERT_TRUE(Buf);
      BitstreamKindFlipper Flipper(ArrayRef<uint8_t>(
          (const uint8_t *)(*Buf)->getBufferStart(), (*Buf)->getBufferSize()));
      // The flipper keeps its own copy. Unmap the file before rewriting it;
      // Windows cannot truncate a file that still has a mapping open.
      (*Buf).reset();
      unsigned Flipped = Flipper.flip(Target, OutOfRangeKind);
      ASSERT_GT(Flipped, 0u)
          << "did not find a serialized kind to corrupt; the serialization "
             "layout may have changed";
      std::error_code EC;
      raw_fd_ostream OS(PCHPath, EC);
      ASSERT_FALSE(EC);
      OS.write((const char *)Flipper.bytes().data(), Flipper.bytes().size());
    }

    // 3. Load the corrupted PCH. The consumer forces the corrupted node to be
    //    deserialized, which must stop with a fatal error. That terminates the
    //    process, so run it in a child process.
    addFile("consumer.cpp", ConsumerSrc);
    std::string ConsumerPath(TestDir.path("consumer.cpp"));
#if GTEST_HAS_DEATH_TEST
    EXPECT_EXIT(compileWithPCH(PCHPath, ConsumerPath),
                ::testing::ExitedWithCode(1),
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

  // Compile ConsumerPath with the PCH included.
  void compileWithPCH(const std::string &PCHPath,
                      const std::string &ConsumerPath) {
    CreateInvocationOptions CIOpts;
    CIOpts.VFS = vfs::createPhysicalFileSystem();
    DiagnosticOptions DiagOpts;
    IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
        CompilerInstance::createDiagnostics(*CIOpts.VFS, DiagOpts);
    CIOpts.Diags = Diags;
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
    Instance.ExecuteAction(Action);
  }
};

// A dependent, base-qualified operator name serializes a DeclarationName with
// kind CXXOperatorName (6) inside the function-template body.
TEST_F(SerializedKindErrorTest, OutOfRangeDeclarationNameKindIsRejected) {
  expectRejectedKind(
      R"cpp(
        template <class Base> struct Derived : Base {
          auto exercise_base_qualified_operator(int x)
              -> decltype(Base::operator%(x)) {
            return Base::operator%(x);
          }
        };
        struct ConcreteBase { int operator%(int y) const { return y; } };
      )cpp",
      "template struct Derived<ConcreteBase>;\n",
      BitstreamKindFlipper::Target::DeclarationName,
      "invalid serialized DeclarationName::NameKind");
}

// A dependent qualified type (`typename T::type`) serializes a bare
// NestedNameSpecifier qualifier (kind Type), read by readNestedNameSpecifier().
TEST_F(SerializedKindErrorTest, OutOfRangeNestedNameSpecifierKindIsRejected) {
  expectRejectedKind(
      R"cpp(
        template <class T> struct X {
          typename T::nested_type value_from_dependent_qualifier();
        };
        struct Concrete { using nested_type = int; };
      )cpp",
      "template struct X<Concrete>;\n",
      BitstreamKindFlipper::Target::NestedNameSpecifier,
      "invalid serialized NestedNameSpecifier::Kind");
}

// A dependent name qualified by a template parameter (`T::value`) serializes
// its qualifier as a NestedNameSpecifierLoc (kind Type), read by
// readNestedNameSpecifierLoc().
TEST_F(SerializedKindErrorTest,
       OutOfRangeNestedNameSpecifierLocKindIsRejected) {
  expectRejectedKind(
      R"cpp(
        template <class T> struct Y {
          static int get() { return T::value; }
        };
        struct ConcreteY { static constexpr int value = 1; };
      )cpp",
      "template struct Y<ConcreteY>;\n",
      BitstreamKindFlipper::Target::NestedNameSpecifierLoc,
      "invalid serialized NestedNameSpecifier::Kind");
}

} // anonymous namespace
