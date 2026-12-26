//===- MachOObjectFileTest.cpp - Tests for MachOObjectFile ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/MachO.h"
#include "llvm/Object/MachO.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <memory>
#include <string>
#include <system_error>
#include <vector>

using namespace llvm;
using namespace llvm::object;

namespace {

// Helpers to build small 64-bit little-endian Mach-O files. Each file is
// returned in a std::vector whose allocation ends at the last byte of the
// file, so that any read past the end of the file is visible to sanitizers.
// The tests below put the data under test at the very end of the file.

constexpr uint32_t HeaderSize = sizeof(MachO::mach_header_64);

void append16(std::vector<uint8_t> &Buf, uint16_t Value) {
  uint8_t Bytes[2];
  support::endian::write16le(Bytes, Value);
  Buf.insert(Buf.end(), Bytes, Bytes + sizeof(Bytes));
}

void append32(std::vector<uint8_t> &Buf, uint32_t Value) {
  uint8_t Bytes[4];
  support::endian::write32le(Bytes, Value);
  Buf.insert(Buf.end(), Bytes, Bytes + sizeof(Bytes));
}

void append64(std::vector<uint8_t> &Buf, uint64_t Value) {
  uint8_t Bytes[8];
  support::endian::write64le(Bytes, Value);
  Buf.insert(Buf.end(), Bytes, Bytes + sizeof(Bytes));
}

void appendBytes(std::vector<uint8_t> &Buf, StringRef Bytes) {
  Buf.insert(Buf.end(), Bytes.begin(), Bytes.end());
}

// Returns a file made of a mach_header_64, the NumCommands load commands in
// Commands, and then Data.
std::vector<uint8_t> makeMachO(ArrayRef<uint8_t> Commands, uint32_t NumCommands,
                               ArrayRef<uint8_t> Data) {
  std::vector<uint8_t> Buf;
  append32(Buf, MachO::MH_MAGIC_64);
  append32(Buf, MachO::CPU_TYPE_X86_64);
  append32(Buf, MachO::CPU_SUBTYPE_X86_64_ALL);
  append32(Buf, MachO::MH_EXECUTE);
  append32(Buf, NumCommands);
  append32(Buf, Commands.size());
  append32(Buf, 0); // flags
  append32(Buf, 0); // reserved
  Buf.insert(Buf.end(), Commands.begin(), Commands.end());
  Buf.insert(Buf.end(), Data.begin(), Data.end());
  // Copy to drop any spare capacity.
  return std::vector<uint8_t>(Buf.begin(), Buf.end());
}

// Returns a file with one linkedit_data_command of type Cmd whose data, Data,
// is at the end of the file.
std::vector<uint8_t> makeLinkeditDataFile(uint32_t Cmd,
                                          ArrayRef<uint8_t> Data) {
  std::vector<uint8_t> Commands;
  append32(Commands, Cmd);
  append32(Commands, sizeof(MachO::linkedit_data_command));
  append32(Commands, HeaderSize + sizeof(MachO::linkedit_data_command));
  append32(Commands, Data.size());
  return makeMachO(Commands, 1, Data);
}

// Returns a file with an LC_SYMTAB command, the symbols in Symbols and then
// the string table StrTab at the end of the file.
std::vector<uint8_t> makeSymtabFile(ArrayRef<MachO::nlist_64> Symbols,
                                    StringRef StrTab) {
  uint32_t SymOff = HeaderSize + sizeof(MachO::symtab_command);
  uint32_t StrOff = SymOff + Symbols.size() * sizeof(MachO::nlist_64);
  std::vector<uint8_t> Commands;
  append32(Commands, MachO::LC_SYMTAB);
  append32(Commands, sizeof(MachO::symtab_command));
  append32(Commands, SymOff);
  append32(Commands, Symbols.size());
  append32(Commands, StrOff);
  append32(Commands, StrTab.size());
  std::vector<uint8_t> Data;
  for (const MachO::nlist_64 &Sym : Symbols) {
    append32(Data, Sym.n_strx);
    Data.push_back(Sym.n_type);
    Data.push_back(Sym.n_sect);
    append16(Data, Sym.n_desc);
    append64(Data, Sym.n_value);
  }
  appendBytes(Data, StrTab);
  return makeMachO(Commands, 1, Data);
}

// Returns a file with an LC_DYLD_INFO_ONLY command whose only content is the
// bind opcodes Opcodes, at the end of the file.
std::vector<uint8_t> makeBindOpcodesFile(StringRef Opcodes) {
  std::vector<uint8_t> Commands;
  append32(Commands, MachO::LC_DYLD_INFO_ONLY);
  append32(Commands, sizeof(MachO::dyld_info_command));
  append32(Commands, 0); // rebase_off
  append32(Commands, 0); // rebase_size
  append32(Commands, HeaderSize + sizeof(MachO::dyld_info_command));
  append32(Commands, Opcodes.size());
  for (int I = 0; I < 6; ++I)
    append32(Commands, 0); // weak bind, lazy bind and export info
  std::vector<uint8_t> Data;
  appendBytes(Data, Opcodes);
  return makeMachO(Commands, 1, Data);
}

// Returns the start of the payload of an LC_DYLD_CHAINED_FIXUPS command: a
// dyld_chained_fixups_header followed by a dyld_chained_starts_in_image with
// SegInfoOffsets.
std::vector<uint8_t>
makeChainedFixupsHeader(uint32_t ImportsOffset, uint32_t SymbolsOffset,
                        uint32_t ImportsCount,
                        ArrayRef<uint32_t> SegInfoOffsets) {
  std::vector<uint8_t> Data;
  append32(Data, 0);                                         // fixups_version
  append32(Data, sizeof(MachO::dyld_chained_fixups_header)); // starts_offset
  append32(Data, ImportsOffset);
  append32(Data, SymbolsOffset);
  append32(Data, ImportsCount);
  append32(Data, MachO::DYLD_CHAINED_IMPORT);
  append32(Data, 0); // symbols_format
  append32(Data, SegInfoOffsets.size());
  if (SegInfoOffsets.empty())
    append32(Data, 0);
  for (uint32_t Offset : SegInfoOffsets)
    append32(Data, Offset);
  return Data;
}

// The size of the header built by makeChainedFixupsHeader() with no segments.
constexpr uint32_t ChainedFixupsHeaderSize =
    sizeof(MachO::dyld_chained_fixups_header) +
    sizeof(MachO::dyld_chained_starts_in_image);

Expected<std::unique_ptr<MachOObjectFile>>
parseMachO(const std::vector<uint8_t> &File) {
  return MachOObjectFile::create(MemoryBufferRef(toStringRef(File), "test.o"),
                                 /*IsLittleEndian=*/true, /*Is64Bits=*/true);
}

Expected<std::vector<std::string>> getExportNames(const MachOObjectFile &Obj) {
  std::vector<std::string> Names;
  Error Err = Error::success();
  for (const ExportEntry &Entry : Obj.exports(Err))
    Names.push_back(Entry.name().str());
  if (Err)
    return std::move(Err);
  return Names;
}

Expected<std::vector<std::string>>
getExportNamesFromTrie(ArrayRef<uint8_t> Trie) {
  std::vector<uint8_t> File =
      makeLinkeditDataFile(MachO::LC_DYLD_EXPORTS_TRIE, Trie);
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  if (!ObjOrErr)
    return ObjOrErr.takeError();
  return getExportNames(**ObjOrErr);
}

const char Malformed[] = "truncated or malformed object (";

std::string malformed(StringRef Message) {
  return (Twine(Malformed) + Message + ")").str();
}

TEST(MachOObjectFileTest, ExportTrie) {
  // The root node has no export info and one child, "_foo", at offset 8.
  const uint8_t Trie[] = {0x00, 0x01, '_',  'f',  'o',  'o',
                          0x00, 0x08, 0x02, 0x00, 0x10, 0x00};
  EXPECT_THAT_EXPECTED(getExportNamesFromTrie(Trie),
                       HasValue(std::vector<std::string>{"_foo"}));
}

TEST(MachOObjectFileTest, ExportTrieChildNodeOffsetPastEnd) {
  // The only child of the root node is at offset 6, past the end of the trie.
  const uint8_t Trie[] = {0x00, 0x01, 'a', 0x00, 0x06};
  EXPECT_THAT_EXPECTED(
      getExportNamesFromTrie(Trie),
      FailedWithMessage(malformed(
          "child node offset: 0x6 in export trie data at node: 0x0 extends "
          "past end of trie data")));
}

TEST(MachOObjectFileTest, ExportTrieNoChildCount) {
  // The export info of the root node ends at the end of the trie, so there is
  // no byte for the count of children.
  const uint8_t Trie[] = {0x02, 0x00, 0x00};
  EXPECT_THAT_EXPECTED(
      getExportNamesFromTrie(Trie),
      FailedWithMessage(malformed("byte for count of children in export trie "
                                  "data at node: 0x0 extends past end of trie "
                                  "data")));
}

TEST(MachOObjectFileTest, ExportTrieReexportNameAtEnd) {
  // A re-export whose import name would start at the end of the trie.
  const uint8_t Trie[] = {0x02, MachO::EXPORT_SYMBOL_FLAGS_REEXPORT, 0x00};
  EXPECT_THAT_EXPECTED(
      getExportNamesFromTrie(Trie),
      FailedWithMessage(malformed("import name of re-export in export trie "
                                  "data at node: 0x0 starts past end of trie "
                                  "data")));
}

TEST(MachOObjectFileTest, ExportTrieReexportNameNotTerminated) {
  // A re-export whose import name has no null terminator.
  const uint8_t Trie[] = {0x04, MachO::EXPORT_SYMBOL_FLAGS_REEXPORT, 0x00, 'x',
                          'y'};
  EXPECT_THAT_EXPECTED(
      getExportNamesFromTrie(Trie),
      FailedWithMessage(malformed("import name of re-export in export trie "
                                  "data at node: 0x0 extends past end of trie "
                                  "data")));
}

TEST(MachOObjectFileTest, ExportTrieEdgeStringNotTerminated) {
  // The edge string of the only child of the root node has no null
  // terminator.
  const uint8_t Trie[] = {0x00, 0x01, 'a', 'b'};
  EXPECT_THAT_EXPECTED(
      getExportNamesFromTrie(Trie),
      FailedWithMessage(malformed("edge sub-string in export trie data at "
                                  "node: 0x0 for child #0 extends past end of "
                                  "trie data")));
}

TEST(MachOObjectFileTest, ChainedFixups) {
  std::vector<uint8_t> Data = makeChainedFixupsHeader(
      ChainedFixupsHeaderSize, ChainedFixupsHeaderSize + 4, 1, {});
  append32(Data, 1); // lib_ordinal 1, name_offset 0
  appendBytes(Data, StringRef("_foo", 5));
  std::vector<uint8_t> File =
      makeLinkeditDataFile(MachO::LC_DYLD_CHAINED_FIXUPS, Data);
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  Expected<std::vector<ChainedFixupTarget>> TargetsOrErr =
      (*ObjOrErr)->getDyldChainedFixupTargets();
  ASSERT_THAT_EXPECTED(TargetsOrErr, Succeeded());
  ASSERT_EQ(TargetsOrErr->size(), 1u);
  EXPECT_EQ((*TargetsOrErr)[0].symbolName(), "_foo");
  EXPECT_EQ((*TargetsOrErr)[0].libOrdinal(), 1);
}

TEST(MachOObjectFileTest, ChainedFixupsPageStartsPastEnd) {
  // A dyld_chained_starts_in_segment at the end of the chained fixups data
  // with a size and page_count larger than the data it has.
  std::vector<uint8_t> Data = makeChainedFixupsHeader(
      /*ImportsOffset=*/0, /*SymbolsOffset=*/0, /*ImportsCount=*/0,
      /*SegInfoOffsets=*/{sizeof(MachO::dyld_chained_starts_in_image)});
  append32(Data, 0x100);  // size
  append16(Data, 0x4000); // page_size
  append16(Data, MachO::DYLD_CHAINED_PTR_64_OFFSET);
  append64(Data, 0); // segment_offset
  append32(Data, 0); // max_valid_pointer
  append16(Data, 2); // page_count
  append16(Data, MachO::DYLD_CHAINED_PTR_START_NONE);
  std::vector<uint8_t> File =
      makeLinkeditDataFile(MachO::LC_DYLD_CHAINED_FIXUPS, Data);
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  EXPECT_THAT_EXPECTED(
      (*ObjOrErr)->getChainedFixupsSegments(),
      FailedWithMessage(malformed("bad chained fixups: segment info0 at "
                                  "offset 8 : page_starts extend past end of "
                                  "chained fixups data")));
}

TEST(MachOObjectFileTest, ChainedFixupsImportsPastEnd) {
  // The imports table starts at the end of the chained fixups data.
  std::vector<uint8_t> Data = makeChainedFixupsHeader(
      ChainedFixupsHeaderSize, ChainedFixupsHeaderSize + 4, 1, {});
  std::vector<uint8_t> File =
      makeLinkeditDataFile(MachO::LC_DYLD_CHAINED_FIXUPS, Data);
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  EXPECT_THAT_EXPECTED(
      (*ObjOrErr)->getDyldChainedFixupTargets(),
      FailedWithMessage(
          malformed("bad chained fixups: imports end 40 extends past end 36")));
}

TEST(MachOObjectFileTest, ChainedFixupsSymbolNameNotTerminated) {
  // The name of the only import has no null terminator.
  std::vector<uint8_t> Data = makeChainedFixupsHeader(
      ChainedFixupsHeaderSize, ChainedFixupsHeaderSize + 4, 1, {});
  append32(Data, 1); // lib_ordinal 1, name_offset 0
  appendBytes(Data, "_foo");
  std::vector<uint8_t> File =
      makeLinkeditDataFile(MachO::LC_DYLD_CHAINED_FIXUPS, Data);
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  EXPECT_THAT_EXPECTED(
      (*ObjOrErr)->getDyldChainedFixupTargets(),
      FailedWithMessage(malformed("bad chained fixups: symbol name at offset 0 "
                                  "extends past end 44")));
}

TEST(MachOObjectFileTest, SymbolNames) {
  MachO::nlist_64 Sym = {};
  Sym.n_strx = 1;
  Sym.n_type = MachO::N_EXT;
  std::vector<uint8_t> File = makeSymtabFile(Sym, StringRef("\0_foo", 6));
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  SymbolRef Symbol = *(*ObjOrErr)->symbols().begin();
  EXPECT_THAT_EXPECTED(Symbol.getName(), HasValue("_foo"));
}

TEST(MachOObjectFileTest, SymbolNameNotTerminated) {
  // The name of the only symbol is at the end of the file and has no null
  // terminator. It ends at the end of the file.
  MachO::nlist_64 Sym = {};
  Sym.n_strx = 1;
  Sym.n_type = MachO::N_EXT;
  std::vector<uint8_t> File = makeSymtabFile(Sym, StringRef("\0_foo", 5));
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  SymbolRef Symbol = *(*ObjOrErr)->symbols().begin();
  EXPECT_THAT_EXPECTED(Symbol.getName(), HasValue("_foo"));
}

TEST(MachOObjectFileTest, IndirectNameNotTerminated) {
  // The name of the symbol aliased by an N_INDR symbol is at the end of the
  // file and has no null terminator. It ends at the end of the file.
  MachO::nlist_64 Sym = {};
  Sym.n_strx = 1;
  Sym.n_type = MachO::N_INDR | MachO::N_EXT;
  Sym.n_value = 6;
  std::vector<uint8_t> File =
      makeSymtabFile(Sym, StringRef("\0_foo\0_bar", 10));
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  SymbolRef Symbol = *(*ObjOrErr)->symbols().begin();
  EXPECT_THAT_EXPECTED(Symbol.getName(), HasValue("_foo"));
  StringRef IndirectName;
  EXPECT_EQ(
      (*ObjOrErr)->getIndirectName(Symbol.getRawDataRefImpl(), IndirectName),
      std::error_code());
  EXPECT_EQ(IndirectName, "_bar");
}

TEST(MachOObjectFileTest, BindSymbolNameAtEnd) {
  // BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM is the last byte of the bind
  // opcodes, so its symbol name would start at their end.
  std::vector<uint8_t> File = makeBindOpcodesFile(
      StringRef("\x40", 1)); // BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM
  Expected<std::unique_ptr<MachOObjectFile>> ObjOrErr = parseMachO(File);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  Error Err = Error::success();
  for (const MachOBindEntry &Entry : (*ObjOrErr)->bindTable(Err))
    (void)Entry;
  EXPECT_THAT_ERROR(
      std::move(Err),
      FailedWithMessage(malformed(
          "for BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM symbol name extends "
          "past opcodes for opcode at: 0x0")));
}

TEST(MachOObjectFileTest, LinkerOptionPaddingAtEndOfFile) {
  // An LC_LINKER_OPTION command, padded with null bytes, that ends at the end
  // of the file.
  std::vector<uint8_t> Commands;
  append32(Commands, MachO::LC_LINKER_OPTION);
  append32(Commands, sizeof(MachO::linker_option_command) + 4);
  append32(Commands, 1); // count
  appendBytes(Commands, StringRef("a\0\0\0", 4));
  std::vector<uint8_t> File = makeMachO(Commands, 1, {});
  EXPECT_THAT_EXPECTED(parseMachO(File), Succeeded());
}

} // namespace
