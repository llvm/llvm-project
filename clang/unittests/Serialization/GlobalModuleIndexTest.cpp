//===- unittests/Serialization/GlobalModuleIndexTest.cpp ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Serialization/GlobalModuleIndex.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/FileSystemOptions.h"
#include "clang/Serialization/ASTBitCodes.h"
#include "clang/Serialization/ModuleFile.h"
#include "clang/Serialization/PCHContainerOperations.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Bitstream/BitstreamWriter.h"
#include "llvm/Support/DJB.h"
#include "llvm/Support/EndianStream.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace llvm;
using namespace clang;

namespace {

// Block and record IDs of the global module index (see GlobalModuleIndex.cpp).
constexpr unsigned GlobalIndexBlockID = bitc::FIRST_APPLICATION_BLOCKID;
constexpr unsigned IndexMetadata = 0;
constexpr unsigned ModuleRecord = 1;
constexpr unsigned IdentifierIndex = 2;

/// Writes the bitstream of a global module index.
class IndexWriter {
public:
  IndexWriter() : Stream(Buffer) {
    for (char C : StringRef("BCGI"))
      Stream.Emit((unsigned)C, 8);
    Stream.EnterSubblock(GlobalIndexBlockID, 3);
    uint64_t Version[] = {1};
    Stream.EmitRecord(IndexMetadata, Version);
  }

  void addRecord(unsigned Code, ArrayRef<uint64_t> Ops) {
    Stream.EmitRecord(Code, Ops);
  }

  /// Adds a MODULE record for a module file \p Name with dependencies \p Deps.
  void addModule(uint64_t ID, StringRef Name, ArrayRef<uint64_t> Deps = {}) {
    SmallVector<uint64_t, 16> Ops = {ID, /*Size=*/0, /*ModTime=*/0,
                                     Name.size()};
    Ops.append(Name.begin(), Name.end());
    Ops.push_back(Deps.size());
    Ops.append(Deps.begin(), Deps.end());
    addRecord(ModuleRecord, Ops);
  }

  /// Adds an IDENTIFIER_INDEX record whose hash table starts at \p Offset.
  void addIdentifierIndex(uint64_t Offset, StringRef Blob) {
    auto Abbrev = std::make_shared<BitCodeAbbrev>();
    Abbrev->Add(BitCodeAbbrevOp(IdentifierIndex));
    Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Fixed, 32));
    Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Blob));
    unsigned AbbrevID = Stream.EmitAbbrev(std::move(Abbrev));
    uint64_t Record[] = {IdentifierIndex, Offset};
    Stream.EmitRecordWithBlob(AbbrevID, Record, Blob);
  }

  void write(StringRef Path) {
    Stream.ExitBlock();
    std::error_code EC;
    raw_fd_ostream OS(Path, EC);
    ASSERT_FALSE(EC);
    OS << StringRef(Buffer.data(), Buffer.size());
  }

private:
  SmallVector<char, 0> Buffer;
  BitstreamWriter Stream;
};

/// Builds an identifier index hash table with a single bucket that holds one
/// identifier \p Name whose data is \p Data. Returns the blob and sets
/// \p BucketOffset to the offset of the bucket array.
std::string identifierTable(StringRef Name, StringRef Data,
                            uint32_t &BucketOffset) {
  using namespace llvm::support;
  std::string Blob;
  raw_string_ostream OS(Blob);
  endian::Writer W(OS, llvm::endianness::little);
  W.write<uint32_t>(0); // No bucket at offset 0.
  uint32_t ItemOffset = Blob.size();
  W.write<uint16_t>(1); // One item in the bucket.
  W.write<uint32_t>(llvm::djbHash(Name));
  W.write<uint16_t>(Name.size());
  W.write<uint16_t>(Data.size());
  OS << Name << Data;
  while (Blob.size() % 4)
    OS << '\0';
  BucketOffset = Blob.size();
  W.write<uint32_t>(1); // Number of buckets.
  W.write<uint32_t>(1); // Number of entries.
  W.write<uint32_t>(ItemOffset);
  return Blob;
}

std::string moduleIDs(ArrayRef<uint32_t> IDs) {
  std::string Data;
  raw_string_ostream OS(Data);
  for (uint32_t ID : IDs)
    support::endian::write<uint32_t>(OS, ID, llvm::endianness::little);
  return Data;
}

class GlobalModuleIndexTest : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_FALSE(sys::fs::createUniqueDirectory("global-index-test", Dir));
  }
  void TearDown() override { sys::fs::remove_directories(Dir); }

  std::string path(StringRef Name) {
    SmallString<256> P(Dir);
    sys::path::append(P, Name);
    return std::string(P);
  }

  /// Reads the index written by \p W; the reader either rejects it or
  /// returns an index.
  std::unique_ptr<GlobalModuleIndex> read(IndexWriter &W) {
    W.write(path("modules.idx"));
    auto [Index, Err] = GlobalModuleIndex::readIndex(Dir);
    if (Err) {
      consumeError(std::move(Err));
      return nullptr;
    }
    return std::unique_ptr<GlobalModuleIndex>(Index);
  }

  /// A module file named \p Name as the index sees it after loading.
  std::unique_ptr<serialization::ModuleFile> moduleFile(StringRef Name) {
    auto MF = std::make_unique<serialization::ModuleFile>(
        serialization::MK_ImplicitModule, ModuleFileKey(this), 1);
    MF->ModuleName = Name.str();
    return MF;
  }

  SmallString<256> Dir;
};

TEST_F(GlobalModuleIndexTest, WellFormedIndex) {
  IndexWriter W;
  W.addModule(1, "a.pcm");
  W.addModule(2, "b.pcm", {1});
  uint32_t Offset;
  std::string Blob = identifierTable("foo", moduleIDs({2}), Offset);
  W.addIdentifierIndex(Offset, Blob);
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  ASSERT_TRUE(Index);

  auto A = moduleFile("a"), B = moduleFile("b");
  EXPECT_FALSE(Index->loadedModuleFile(A.get()));
  EXPECT_FALSE(Index->loadedModuleFile(B.get()));
  GlobalModuleIndex::HitSet Hits;
  EXPECT_TRUE(Index->lookupIdentifier("foo", Hits));
  EXPECT_EQ(Hits.size(), 1u);
  EXPECT_TRUE(Hits.count(B.get()));
}

TEST_F(GlobalModuleIndexTest, ModuleRecordTooShort) {
  IndexWriter W;
  W.addRecord(ModuleRecord, {1});
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    auto A = moduleFile("a");
    EXPECT_TRUE(Index->loadedModuleFile(A.get()));
  }
}

TEST_F(GlobalModuleIndexTest, ModuleNameLengthPastRecord) {
  IndexWriter W;
  W.addRecord(ModuleRecord, {1, 0, 0, /*NameLen=*/1000, 'a', 0});
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    auto A = moduleFile("a");
    EXPECT_TRUE(Index->loadedModuleFile(A.get()));
  }
}

TEST_F(GlobalModuleIndexTest, ModuleDependencyCountPastRecord) {
  IndexWriter W;
  W.addRecord(ModuleRecord, {1, 0, 0, 5, 'a', '.', 'p', 'c', 'm',
                             /*NumDeps=*/1000, 1});
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    auto A = moduleFile("a");
    EXPECT_TRUE(Index->loadedModuleFile(A.get()));
  }
}

TEST_F(GlobalModuleIndexTest, ModuleIDOutOfRange) {
  IndexWriter W;
  W.addModule(0xFFFFFFFF, "a.pcm");
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    auto A = moduleFile("a");
    EXPECT_TRUE(Index->loadedModuleFile(A.get()));
  }
}

TEST_F(GlobalModuleIndexTest, ModuleIDsOutOfOrder) {
  IndexWriter W;
  W.addModule(3, "a.pcm");
  W.addModule(1, "b.pcm");
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    auto A = moduleFile("a");
    EXPECT_TRUE(Index->loadedModuleFile(A.get()));
  }
}

TEST_F(GlobalModuleIndexTest, IdentifierIndexWithoutOffset) {
  IndexWriter W;
  W.addModule(1, "a.pcm");
  W.addRecord(IdentifierIndex, {});
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    GlobalModuleIndex::HitSet Hits;
    EXPECT_FALSE(Index->lookupIdentifier("foo", Hits));
  }
}

TEST_F(GlobalModuleIndexTest, IdentifierIndexOffsetPastBlob) {
  IndexWriter W;
  W.addModule(1, "a.pcm");
  uint32_t Offset;
  std::string Blob = identifierTable("foo", moduleIDs({1}), Offset);
  W.addIdentifierIndex(Blob.size() + 32, Blob);
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  if (Index) {
    GlobalModuleIndex::HitSet Hits;
    EXPECT_FALSE(Index->lookupIdentifier("foo", Hits));
  }
}

TEST_F(GlobalModuleIndexTest, IdentifierDataLengthNotMultipleOfFour) {
  IndexWriter W;
  W.addModule(1, "a.pcm");
  uint32_t Offset;
  std::string Blob = identifierTable("foo", "\x01", Offset);
  W.addIdentifierIndex(Offset, Blob);
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  ASSERT_TRUE(Index);
  GlobalModuleIndex::HitSet Hits;
  Index->lookupIdentifier("foo", Hits);
  EXPECT_TRUE(Hits.empty());
}

TEST_F(GlobalModuleIndexTest, IdentifierModuleIDOutOfRange) {
  IndexWriter W;
  W.addModule(1, "a.pcm");
  uint32_t Offset;
  std::string Blob = identifierTable("foo", moduleIDs({1, 1000}), Offset);
  W.addIdentifierIndex(Offset, Blob);
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  ASSERT_TRUE(Index);
  auto A = moduleFile("a");
  EXPECT_FALSE(Index->loadedModuleFile(A.get()));
  GlobalModuleIndex::HitSet Hits;
  EXPECT_TRUE(Index->lookupIdentifier("foo", Hits));
  EXPECT_EQ(Hits.size(), 1u);
  EXPECT_TRUE(Hits.count(A.get()));
}

TEST_F(GlobalModuleIndexTest, ModuleDependenciesUseStoredIDs) {
  IndexWriter W;
  W.addModule(1, "a.pcm", {3, 3, 3, 3, 3});
  W.addModule(2, "b.pcm");
  W.addModule(3, "c.pcm");
  std::unique_ptr<GlobalModuleIndex> Index = read(W);
  ASSERT_TRUE(Index);
  auto A = moduleFile("a"), B = moduleFile("b"), C = moduleFile("c");
  EXPECT_FALSE(Index->loadedModuleFile(A.get()));
  EXPECT_FALSE(Index->loadedModuleFile(B.get()));
  EXPECT_FALSE(Index->loadedModuleFile(C.get()));
  SmallVector<serialization::ModuleFile *, 4> Deps;
  Index->getModuleDependencies(A.get(), Deps);
  EXPECT_EQ(Deps.size(), 5u);
  for (serialization::ModuleFile *MF : Deps)
    EXPECT_EQ(MF, C.get());
}

/// Writes a module file that holds a single record in block \p BlockID.
void writeModuleFile(StringRef Path, unsigned BlockID, unsigned Code,
                     ArrayRef<uint64_t> Ops, std::optional<StringRef> Blob) {
  SmallVector<char, 0> Buffer;
  {
    BitstreamWriter Stream(Buffer);
    for (char C : StringRef("CPCH"))
      Stream.Emit((unsigned)C, 8);
    Stream.EnterSubblock(BlockID, 5);
    if (Blob) {
      auto Abbrev = std::make_shared<BitCodeAbbrev>();
      Abbrev->Add(BitCodeAbbrevOp(Code));
      for (size_t I = 0; I != Ops.size(); ++I)
        Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Fixed, 32));
      Abbrev->Add(BitCodeAbbrevOp(BitCodeAbbrevOp::Blob));
      unsigned AbbrevID = Stream.EmitAbbrev(std::move(Abbrev));
      SmallVector<uint64_t, 8> Record = {Code};
      Record.append(Ops.begin(), Ops.end());
      Stream.EmitRecordWithBlob(AbbrevID, Record, *Blob);
    } else {
      Stream.EmitRecord(Code, Ops);
    }
    Stream.ExitBlock();
  }
  std::error_code EC;
  raw_fd_ostream OS(Path, EC);
  ASSERT_FALSE(EC);
  OS << StringRef(Buffer.data(), Buffer.size());
}

class GlobalModuleIndexBuilderTest : public GlobalModuleIndexTest {
protected:
  /// Builds the index of the module cache directory.
  bool build() {
    FileManager FileMgr{FileSystemOptions()};
    RawPCHContainerReader Reader;
    Error Err = GlobalModuleIndex::writeIndex(FileMgr, Reader, Dir);
    bool Failed = bool(Err);
    consumeError(std::move(Err));
    return !Failed;
  }
};

TEST_F(GlobalModuleIndexBuilderTest, ImportRecordTooShort) {
  writeModuleFile(path("a.pcm"), serialization::CONTROL_BLOCK_ID,
                  serialization::IMPORT, {}, std::nullopt);
  EXPECT_FALSE(build());
}

TEST_F(GlobalModuleIndexBuilderTest, IdentifierTableOffsetPastBlob) {
  std::string Blob(16, '\0');
  writeModuleFile(path("a.pcm"), serialization::AST_BLOCK_ID,
                  serialization::IDENTIFIER_TABLE, {Blob.size() + 32}, Blob);
  EXPECT_FALSE(build());
}

TEST_F(GlobalModuleIndexBuilderTest, SignatureLongerThanSignature) {
  writeModuleFile(path("a.pcm"), serialization::UNHASHED_CONTROL_BLOCK_ID,
                  serialization::SIGNATURE, {}, std::string(64, '\x5a'));
  EXPECT_FALSE(build());
}

} // namespace
