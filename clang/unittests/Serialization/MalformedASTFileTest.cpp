//===- unittests/Serialization/MalformedASTFileTest.cpp -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks that the AST reader rejects precompiled headers whose records are
// inconsistent with their own contents. Each test builds a precompiled header,
// changes one field of one record in place (keeping its encoded width, so every
// offset in the file stays valid) and loads the result.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Lex/PreprocessingRecord.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Serialization/ASTBitCodes.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Bitstream/BitstreamReader.h"
#include "llvm/Bitstream/BitstreamWriter.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace clang;
using namespace clang::serialization;

namespace {

/// Where one operand of a record is stored in a bitstream.
struct Operand {
  uint64_t BitNo = 0;
  unsigned Width = 0;  // Bits of a fixed field, or bits per VBR chunk.
  unsigned Chunks = 0; // Number of VBR chunks; 0 for a fixed field.
  uint64_t Value = 0;
};

/// The operands of a record (Ops[0] is the record code) and its blob.
struct RecordLayout {
  SmallVector<Operand, 8> Ops;
  uint64_t BlobOffset = 0; // Byte offset of the blob in the file.
  uint64_t BlobSize = 0;
};

class BitReader {
public:
  BitReader(StringRef Bytes, uint64_t BitNo) : Bytes(Bytes), BitNo(BitNo) {}

  Operand fixed(unsigned Width) {
    Operand Op{BitNo, Width, 0, read(Width)};
    return Op;
  }

  Operand vbr(unsigned Width) {
    Operand Op{BitNo, Width, 0, 0};
    uint64_t Hi = uint64_t(1) << (Width - 1);
    for (unsigned Shift = 0;; Shift += Width - 1) {
      uint64_t Chunk = read(Width);
      ++Op.Chunks;
      Op.Value |= (Chunk & (Hi - 1)) << Shift;
      if (!(Chunk & Hi))
        return Op;
    }
  }

  void align32() { BitNo = alignTo(BitNo, 32); }
  void skipBytes(uint64_t N) { BitNo += N * 8; }
  uint64_t bitNo() const { return BitNo; }

private:
  uint64_t read(unsigned Width) {
    uint64_t V = 0;
    for (unsigned I = 0; I != Width; ++I, ++BitNo)
      if (Bytes[BitNo / 8] & (1 << (BitNo % 8)))
        V |= uint64_t(1) << I;
    return V;
  }

  StringRef Bytes;
  uint64_t BitNo;
};

Operand readOperand(BitReader &R, const BitCodeAbbrevOp &Op) {
  switch (Op.getEncoding()) {
  case BitCodeAbbrevOp::Fixed:
    return R.fixed(Op.getEncodingData());
  case BitCodeAbbrevOp::VBR:
    return R.vbr(Op.getEncodingData());
  case BitCodeAbbrevOp::Char6:
    return R.fixed(6);
  default:
    llvm_unreachable("not a scalar operand");
  }
}

/// Decodes the record that starts at \p BitNo (just after its abbreviation
/// ID) and records where each operand is stored.
RecordLayout decodeRecord(StringRef Bytes, uint64_t BitNo,
                          const BitCodeAbbrev *Abbrev) {
  RecordLayout L;
  BitReader R(Bytes, BitNo);
  if (!Abbrev) {
    L.Ops.push_back(R.vbr(6));
    uint64_t NumOps = R.vbr(6).Value;
    for (uint64_t I = 0; I != NumOps; ++I)
      L.Ops.push_back(R.vbr(6));
    return L;
  }
  for (unsigned I = 0, E = Abbrev->getNumOperandInfos(); I != E; ++I) {
    const BitCodeAbbrevOp &Op = Abbrev->getOperandInfo(I);
    if (Op.isLiteral()) {
      L.Ops.push_back(Operand{0, 0, 0, Op.getLiteralValue()});
      continue;
    }
    if (Op.getEncoding() == BitCodeAbbrevOp::Array) {
      uint64_t N = R.vbr(6).Value;
      const BitCodeAbbrevOp &Elt = Abbrev->getOperandInfo(++I);
      for (uint64_t J = 0; J != N; ++J)
        L.Ops.push_back(readOperand(R, Elt));
      continue;
    }
    if (Op.getEncoding() == BitCodeAbbrevOp::Blob) {
      L.BlobSize = R.vbr(6).Value;
      R.align32();
      L.BlobOffset = R.bitNo() / 8;
      R.skipBytes(L.BlobSize);
      R.align32();
      continue;
    }
    L.Ops.push_back(readOperand(R, Op));
  }
  return L;
}

/// Finds the first record with code \p Code directly inside a block with ID
/// \p BlockID of the AST file \p Bytes.
std::optional<RecordLayout> findRecord(StringRef Bytes, unsigned BlockID,
                                       unsigned Code) {
  BitstreamCursor Cursor(Bytes);
  if (Error Err = Cursor.JumpToBit(32)) { // Skip the "CPCH" magic.
    consumeError(std::move(Err));
    return std::nullopt;
  }
  BitstreamBlockInfo BlockInfo;
  Cursor.setBlockInfo(&BlockInfo);
  SmallVector<unsigned, 8> Blocks;
  while (!Cursor.AtEndOfStream()) {
    Expected<BitstreamEntry> Entry = Cursor.advance();
    if (!Entry) {
      consumeError(Entry.takeError());
      return std::nullopt;
    }
    switch (Entry->Kind) {
    case BitstreamEntry::Error:
      return std::nullopt;
    case BitstreamEntry::EndBlock:
      Blocks.pop_back();
      continue;
    case BitstreamEntry::SubBlock:
      if (Entry->ID == bitc::BLOCKINFO_BLOCK_ID) {
        Expected<std::optional<BitstreamBlockInfo>> NewInfo =
            Cursor.ReadBlockInfoBlock();
        if (!NewInfo || !*NewInfo) {
          consumeError(NewInfo.takeError());
          return std::nullopt;
        }
        BlockInfo = std::move(**NewInfo);
        continue;
      }
      if (Error Err = Cursor.EnterSubBlock(Entry->ID)) {
        consumeError(std::move(Err));
        return std::nullopt;
      }
      Blocks.push_back(Entry->ID);
      continue;
    case BitstreamEntry::Record:
      break;
    }
    if (!Blocks.empty() && Blocks.back() == BlockID) {
      const BitCodeAbbrev *Abbrev = nullptr;
      if (Entry->ID != bitc::UNABBREV_RECORD) {
        Expected<const BitCodeAbbrev *> MaybeAbbrev =
            Cursor.getAbbrev(Entry->ID);
        if (!MaybeAbbrev) {
          consumeError(MaybeAbbrev.takeError());
          return std::nullopt;
        }
        Abbrev = *MaybeAbbrev;
      }
      RecordLayout L = decodeRecord(Bytes, Cursor.GetCurrentBitNo(), Abbrev);
      if (L.Ops[0].Value == Code)
        return L;
    }
    if (Expected<unsigned> Skipped = Cursor.skipRecord(Entry->ID); !Skipped) {
      consumeError(Skipped.takeError());
      return std::nullopt;
    }
  }
  return std::nullopt;
}

/// Overwrites \p Op with \p Value, keeping the width of its encoding. Returns
/// false if the value does not fit.
bool setOperand(std::string &Bytes, const Operand &Op, uint64_t Value) {
  auto WriteBits = [&](uint64_t BitNo, unsigned Width, uint64_t V) {
    for (unsigned I = 0; I != Width; ++I, ++BitNo) {
      char Mask = char(1 << (BitNo % 8));
      if (V & (uint64_t(1) << I))
        Bytes[BitNo / 8] |= Mask;
      else
        Bytes[BitNo / 8] &= ~Mask;
    }
  };
  if (Op.Width == 0)
    return false; // A literal.
  if (!Op.Chunks) {
    if (Op.Width < 64 && Value >> Op.Width)
      return false;
    WriteBits(Op.BitNo, Op.Width, Value);
    return true;
  }
  unsigned DataBits = Op.Width - 1;
  if (DataBits * Op.Chunks < 64 && Value >> (DataBits * Op.Chunks))
    return false;
  for (unsigned I = 0; I != Op.Chunks; ++I) {
    uint64_t Chunk =
        (Value >> (I * DataBits)) & ((uint64_t(1) << DataBits) - 1);
    if (I + 1 != Op.Chunks)
      Chunk |= uint64_t(1) << DataBits; // Continuation bit.
    WriteBits(Op.BitNo + I * Op.Width, Op.Width, Chunk);
  }
  return true;
}

/// The largest value that fits in the encoding of \p Op.
uint64_t maxValue(const Operand &Op) {
  unsigned Bits = Op.Chunks ? (Op.Width - 1) * Op.Chunks : Op.Width;
  return Bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << Bits) - 1;
}

/// Loads every preprocessed entity of the precompiled header.
class LoadPreprocessedEntitiesAction : public SyntaxOnlyAction {
  void EndSourceFileAction() override {
    if (PreprocessingRecord *PPRec =
            getCompilerInstance().getPreprocessor().getPreprocessingRecord())
      for (PreprocessedEntity *Entity : *PPRec)
        (void)Entity;
    SyntaxOnlyAction::EndSourceFileAction();
  }
};

constexpr const char *CHeader = R"c(
#include "included.h"
#pragma comment(lib, "pragma-comment-argument")
#pragma detect_mismatch("pragma-detect-mismatch-name", "pragma-value")
#define HEADER_MACRO 1
struct S { int X; };
static inline int headerFunction(struct S *P) { return P->X + HEADER_MACRO; }
)c";

constexpr const char *ObjCHeader = R"objc(
#include "included.h"
@interface Root
- (int)method;
@end
@interface Root (Category)
- (int)categoryMethod;
@end
)objc";

class MalformedASTFileTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_FALSE(sys::fs::createUniqueDirectory("malformed-ast-file", Dir));
  }
  void TearDown() override { sys::fs::remove_directories(Dir); }

  std::string path(StringRef Name) {
    SmallString<256> P(Dir);
    sys::path::append(P, Name);
    return std::string(P);
  }

  void writeFile(StringRef Name, StringRef Contents) {
    std::error_code EC;
    raw_fd_ostream OS(path(Name), EC);
    ASSERT_FALSE(EC);
    OS << Contents;
  }

  /// Runs a -cc1 invocation with \p Args and \p Action on \p FS, for a header
  /// or a source file in the language of the test. Returns
  /// true if it ran without errors; diagnostics are kept in DiagText.
  bool run(std::vector<const char *> Args, bool Header, FrontendAction &Action,
           IntrusiveRefCntPtr<vfs::FileSystem> FS) {
    DiagText.clear();
    Args.insert(Args.begin(), {"-triple", "x86_64-unknown-linux-gnu",
                               "-fms-extensions", "-x"});
    Args.insert(Args.begin() + 4,
                ObjC ? (Header ? "objective-c-header" : "objective-c")
                     : (Header ? "c-header" : "c"));
    if (DetailedRecord)
      Args.push_back("-detailed-preprocessing-record");

    auto Invocation = std::make_shared<CompilerInvocation>();
    DiagnosticOptions DiagOpts;
    raw_string_ostream DiagOS(DiagText);
    IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
        CompilerInstance::createDiagnostics(
            *FS, DiagOpts, new TextDiagnosticPrinter(DiagOS, DiagOpts));
    if (!CompilerInvocation::CreateFromArgs(*Invocation, Args, *Diags))
      return false;
    CompilerInstance Clang(std::move(Invocation));
    Clang.setVirtualFileSystem(FS);
    Clang.createDiagnostics(
        new TextDiagnosticPrinter(DiagOS, Clang.getDiagnosticOpts()));
    bool Success = Clang.ExecuteAction(Action);
    return Success && !Clang.getDiagnostics().hasErrorOccurred();
  }

  /// Builds the precompiled header (or module M) and returns its contents.
  std::string build() {
    writeFile("included.h", "int includedVar;\n");
    writeFile("header.h", ObjC ? ObjCHeader : CHeader);
    writeFile("module.modulemap", "module M { header \"included.h\" }\n");
    std::string Output = path("output.ast");
    bool Built;
    if (IsModule) {
      GenerateModuleFromModuleMapAction Action;
      Built = run({"-fmodules", "-fno-implicit-modules", "-fmodule-name=M",
                   "-emit-module", "-o", Output.c_str(),
                   path("module.modulemap").c_str()},
                  /*Header=*/false, Action, vfs::getRealFileSystem());
    } else {
      GeneratePCHAction Action;
      Built = run({"-emit-pch", "-o", Output.c_str(), path("header.h").c_str()},
                  /*Header=*/true, Action, vfs::getRealFileSystem());
    }
    EXPECT_TRUE(Built) << DiagText;
    auto Buffer = MemoryBuffer::getFile(Output);
    EXPECT_TRUE(bool(Buffer));
    return Buffer ? (*Buffer)->getBuffer().str() : std::string();
  }

  /// Compiles a file that includes the precompiled header (or imports module
  /// M from the module file) \p Contents. The file is served from memory, in a
  /// buffer of exactly its size.
  bool load(StringRef Contents, FrontendAction &Action) {
    writeFile("main.c", IsModule ? "#pragma clang module import M\n"
                                   "int *mainVar = &includedVar;\n"
                                 : "int mainVar;\n");
    std::string Main = path("main.c"), AST = path("malformed.ast");
    auto MemFS = makeIntrusiveRefCnt<vfs::InMemoryFileSystem>();
    MemFS->addFile(AST, 0, MemoryBuffer::getMemBufferCopy(Contents, AST));
    auto FS =
        makeIntrusiveRefCnt<vfs::OverlayFileSystem>(vfs::getRealFileSystem());
    FS->pushOverlay(MemFS);
    std::string ModuleFile = "-fmodule-file=" + AST;
    if (IsModule)
      return run({"-fmodules", "-fno-implicit-modules", ModuleFile.c_str(),
                  Main.c_str()},
                 /*Header=*/false, Action, FS);
    return run({"-include-pch", AST.c_str(), Main.c_str()}, /*Header=*/false,
               Action, FS);
  }

  bool load(StringRef Contents) {
    SyntaxOnlyAction Action;
    return load(Contents, Action);
  }

  /// Returns the record \p Code in block \p BlockID of \p Bytes.
  RecordLayout record(StringRef Bytes, unsigned BlockID, unsigned Code) {
    std::optional<RecordLayout> L = findRecord(Bytes, BlockID, Code);
    EXPECT_TRUE(L.has_value()) << "record " << Code << " not found";
    return L.value_or(RecordLayout());
  }

  /// Sets operand \p Index of the record (0 is the first value after the
  /// code) to \p Value.
  void set(std::string &Bytes, const RecordLayout &L, unsigned Index,
           uint64_t Value) {
    ASSERT_LT(Index + 1, L.Ops.size());
    ASSERT_TRUE(setOperand(Bytes, L.Ops[Index + 1], Value))
        << "value " << Value << " does not fit operand " << Index;
  }

  /// Points the on-disk hash table of a record (operand 0, relative to the
  /// start of its blob) past the end of the file (and past the alignment slack
  /// and null terminator of its MemoryBuffer).
  void pointPastEnd(std::string &Bytes, const RecordLayout &L) {
    uint64_t PastEnd = alignTo(Bytes.size() + 32, 8);
    set(Bytes, L, 0, PastEnd - L.BlobOffset);
  }

  /// Makes element count \p Index of the record larger than its blob.
  void setCountPastBlob(std::string &Bytes, const RecordLayout &L,
                        unsigned Index) {
    ASSERT_LT(Index + 1, L.Ops.size());
    uint64_t Count =
        std::min<uint64_t>(L.BlobSize + 1, maxValue(L.Ops[Index + 1]));
    ASSERT_GT(Count, L.Ops[Index + 1].Value);
    set(Bytes, L, Index, Count);
  }

  bool expectRejected(StringRef Bytes) {
    bool Loaded = load(Bytes);
    EXPECT_FALSE(Loaded) << "malformed AST file was accepted";
    EXPECT_NE(DiagText.find("malformed or corrupted precompiled file"),
              std::string::npos)
        << DiagText;
    return !Loaded;
  }

  SmallString<256> Dir;
  std::string DiagText;
  bool ObjC = false;
  bool DetailedRecord = false;
  bool IsModule = false;
};

TEST_F(MalformedASTFileTest, WellFormed) {
  std::string Bytes = build();
  EXPECT_TRUE(load(Bytes)) << DiagText;
}

TEST_F(MalformedASTFileTest, WellFormedObjC) {
  ObjC = true;
  std::string Bytes = build();
  EXPECT_TRUE(load(Bytes)) << DiagText;
}

TEST_F(MalformedASTFileTest, WellFormedPreprocessingRecord) {
  DetailedRecord = true;
  std::string Bytes = build();
  LoadPreprocessedEntitiesAction Action;
  EXPECT_TRUE(load(Bytes, Action)) << DiagText;
}

TEST_F(MalformedASTFileTest, WellFormedModule) {
  IsModule = true;
  std::string Bytes = build();
  EXPECT_TRUE(load(Bytes)) << DiagText;
}

TEST_F(MalformedASTFileTest, PragmaCommentLongerThanStorage) {
  std::string Bytes = build();
  RecordLayout L = record(Bytes, DECLTYPES_BLOCK_ID, DECL_PRAGMA_COMMENT);
  set(Bytes, L, 0, 0); // Size of the argument.
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, PragmaDetectMismatchLongerThanStorage) {
  std::string Bytes = build();
  RecordLayout L =
      record(Bytes, DECLTYPES_BLOCK_ID, DECL_PRAGMA_DETECT_MISMATCH);
  set(Bytes, L, 0, 0); // Size of the name and value.
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, PragmaDetectMismatchSizeExceedsRecord) {
  std::string Bytes = build();
  RecordLayout L =
      record(Bytes, DECLTYPES_BLOCK_ID, DECL_PRAGMA_DETECT_MISMATCH);
  set(Bytes, L, 0, L.Ops.size()); // Larger than the record itself.
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, ExtensionMetadataLengthsWrapAround) {
  std::string Bytes = build();
  ASSERT_EQ(Bytes.size() % 4, 0u);
  // Append a module file extension block whose name and user info lengths
  // add up to less than the blob size only in 32-bit arithmetic.
  SmallVector<char, 0> Extension;
  {
    BitstreamWriter Stream(Extension);
    Stream.EnterSubblock(EXTENSION_BLOCK_ID, 5);
    auto Abbrev = std::make_shared<BitCodeAbbrev>();
    Abbrev->Add(BitCodeAbbrevOp(EXTENSION_METADATA));
    for (int I = 0; I != 4; ++I)
      Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::VBR, 6));
    Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Blob));
    unsigned AbbrevID = Stream.EmitAbbrev(std::move(Abbrev));
    uint64_t Record[] = {EXTENSION_METADATA, 1, 0, /*BlockNameLen=*/64,
                         /*UserInfoLen=*/0xFFFFFFD0};
    Stream.EmitRecordWithBlob(AbbrevID, Record, StringRef("0123456789abcdef"));
    Stream.ExitBlock();
  }
  Bytes.append(Extension.begin(), Extension.end());
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, SignatureLongerThanSignature) {
  std::string Bytes = build();
  // Insert an unhashed control block, which the reader looks for first, with
  // a signature longer than ASTFileSignature::size.
  SmallVector<char, 0> Block;
  {
    BitstreamWriter Stream(Block);
    Stream.EnterSubblock(UNHASHED_CONTROL_BLOCK_ID, 5);
    auto Abbrev = std::make_shared<BitCodeAbbrev>();
    Abbrev->Add(BitCodeAbbrevOp(SIGNATURE));
    Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Blob));
    unsigned AbbrevID = Stream.EmitAbbrev(std::move(Abbrev));
    uint64_t Record[] = {SIGNATURE};
    Stream.EmitRecordWithBlob(AbbrevID, Record, std::string(64, '\x5a'));
    Stream.ExitBlock();
  }
  Bytes.insert(4, Block.data(), Block.size()); // After the "CPCH" magic.
  EXPECT_FALSE(load(Bytes)) << "malformed AST file was accepted";
}

TEST_F(MalformedASTFileTest, IdentifierTablePastEnd) {
  std::string Bytes = build();
  pointPastEnd(Bytes, record(Bytes, AST_BLOCK_ID, IDENTIFIER_TABLE));
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, HeaderSearchTablePastEnd) {
  std::string Bytes = build();
  pointPastEnd(Bytes, record(Bytes, AST_BLOCK_ID, HEADER_SEARCH_TABLE));
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, MethodPoolPastEnd) {
  ObjC = true;
  std::string Bytes = build();
  pointPastEnd(Bytes, record(Bytes, AST_BLOCK_ID, METHOD_POOL));
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, InclusionDirectiveNamePastBlob) {
  DetailedRecord = true;
  std::string Bytes = build();
  RecordLayout L =
      record(Bytes, PREPROCESSOR_DETAIL_BLOCK_ID, PPD_INCLUSION_DIRECTIVE);
  set(Bytes, L, 0, L.BlobSize + 1); // Length of the spelled file name.
  LoadPreprocessedEntitiesAction Action;
  EXPECT_FALSE(load(Bytes, Action)) << "malformed AST file was accepted";
  EXPECT_NE(DiagText.find("malformed or corrupted precompiled file"),
            std::string::npos)
      << DiagText;
}

TEST_F(MalformedASTFileTest, TypeOffsetCountPastBlob) {
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, TYPE_OFFSET), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, DeclOffsetCountPastBlob) {
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, DECL_OFFSET), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, IdentifierOffsetCountPastBlob) {
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, IDENTIFIER_OFFSET), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, MacroOffsetCountPastBlob) {
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, MACRO_OFFSET), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, FileSortedDeclsCountPastBlob) {
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, FILE_SORTED_DECLS), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, SourceLocationOffsetsCountPastBlob) {
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, SOURCE_LOCATION_OFFSETS),
                   0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, SelectorOffsetsCountPastBlob) {
  ObjC = true;
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, SELECTOR_OFFSETS), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, ObjCCategoriesMapCountPastBlob) {
  ObjC = true;
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, OBJC_CATEGORIES_MAP), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, SubmoduleMetadataCountPastBlob) {
  IsModule = true;
  std::string Bytes = build();
  setCountPastBlob(Bytes, record(Bytes, AST_BLOCK_ID, SUBMODULE_METADATA), 0);
  expectRejected(Bytes);
}

TEST_F(MalformedASTFileTest, InputFileOffsetsCountPastBlob) {
  std::string Bytes = build();
  RecordLayout L = record(Bytes, CONTROL_BLOCK_ID, INPUT_FILE_OFFSETS);
  // Both the number of input files and the number of user input files, which
  // are validated when the file is loaded.
  setCountPastBlob(Bytes, L, 0);
  setCountPastBlob(Bytes, L, 1);
  expectRejected(Bytes);
}

} // namespace
