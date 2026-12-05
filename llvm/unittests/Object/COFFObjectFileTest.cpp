//===- COFFObjectFileTest.cpp - Tests for COFFObjectFile ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallVector.h"
#include "llvm/Object/COFF.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <cstddef>
#include <string>
#include <vector>

using namespace llvm;
using namespace llvm::object;

TEST(COFFObjectFileTest, CHPERangeEntry) {
  chpe_range_entry range;

  range.StartOffset = 0x1000;
  EXPECT_EQ(range.getStart(), 0x1000u);
  EXPECT_EQ(range.getType(), chpe_range_type::Arm64);

  range.StartOffset = 0x2000 | chpe_range_type::Arm64EC;
  EXPECT_EQ(range.getStart(), 0x2000u);
  EXPECT_EQ(range.getType(), chpe_range_type::Arm64EC);

  range.StartOffset = 0x3000 | chpe_range_type::Amd64;
  EXPECT_EQ(range.getStart(), 0x3000u);
  EXPECT_EQ(range.getType(), chpe_range_type::Amd64);
}

TEST(COFFObjectFileTest, PESignatureOffsetOutOfBounds) {
  const uint32_t SignatureOffsets[] = {sizeof(dos_header) + 1, 0x2020,
                                       UINT32_MAX};
  for (uint32_t SignatureOffset : SignatureOffsets) {
    SCOPED_TRACE(SignatureOffset);
    dos_header DH = {};
    DH.Magic[0] = 'M';
    DH.Magic[1] = 'Z';
    DH.AddressOfNewExeHeader = SignatureOffset;

    std::vector<char> Buf(sizeof(DH) + sizeof(COFF::PEMagic));
    memcpy(Buf.data(), &DH, sizeof(DH));
    Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = COFFObjectFile::create(
        MemoryBufferRef(StringRef(Buf.data(), Buf.size()), "dos-header-only"));
    EXPECT_THAT_ERROR(
        ObjOrErr.takeError(),
        FailedWithMessage("The end of the file was unexpectedly encountered"));
  }
}

namespace {

// Helpers to build small PE/COFF files for the bounds checking tests below.
// Each file is kept in a std::vector so that the allocation ends exactly at
// the last byte of the file and any access past it is visible to sanitizers.

constexpr uint32_t NumDataDirectories = 16;
constexpr uint32_t PESignatureOffset = sizeof(dos_header);
constexpr uint32_t PEFileHeaderOffset =
    PESignatureOffset + sizeof(COFF::PEMagic);
constexpr uint32_t OptionalHeaderOffset =
    PEFileHeaderOffset + sizeof(coff_file_header);
constexpr uint32_t DataDirectoryOffset =
    OptionalHeaderOffset + sizeof(pe32plus_header);
constexpr uint32_t PESectionTableOffset =
    DataDirectoryOffset + NumDataDirectories * sizeof(data_directory);

const char EOFMessage[] = "The end of the file was unexpectedly encountered";

template <typename T>
void writeAt(std::vector<uint8_t> &Buf, size_t Offset, const T &Value) {
  ASSERT_LE(Offset + sizeof(T), Buf.size());
  memcpy(Buf.data() + Offset, &Value, sizeof(T));
}

void write16(std::vector<uint8_t> &Buf, size_t Offset, uint16_t Value) {
  ASSERT_LE(Offset + sizeof(Value), Buf.size());
  support::endian::write16le(Buf.data() + Offset, Value);
}

void write32(std::vector<uint8_t> &Buf, size_t Offset, uint32_t Value) {
  ASSERT_LE(Offset + sizeof(Value), Buf.size());
  support::endian::write32le(Buf.data() + Offset, Value);
}

void write64(std::vector<uint8_t> &Buf, size_t Offset, uint64_t Value) {
  ASSERT_LE(Offset + sizeof(Value), Buf.size());
  support::endian::write64le(Buf.data() + Offset, Value);
}

void writeBytes(std::vector<uint8_t> &Buf, size_t Offset, StringRef Bytes) {
  ASSERT_LE(Offset + Bytes.size(), Buf.size());
  memcpy(Buf.data() + Offset, Bytes.data(), Bytes.size());
}

coff_section makeSection(StringRef Name, uint32_t VirtualAddress,
                         uint32_t VirtualSize, uint32_t PointerToRawData,
                         uint32_t SizeOfRawData) {
  coff_section Sec = {};
  memcpy(Sec.Name, Name.data(), std::min<size_t>(Name.size(), COFF::NameSize));
  Sec.VirtualAddress = VirtualAddress;
  Sec.VirtualSize = VirtualSize;
  Sec.PointerToRawData = PointerToRawData;
  Sec.SizeOfRawData = SizeOfRawData;
  Sec.Characteristics =
      COFF::IMAGE_SCN_CNT_INITIALIZED_DATA | COFF::IMAGE_SCN_MEM_READ;
  return Sec;
}

void writePEHeaders(std::vector<uint8_t> &Buf, uint16_t Machine,
                    uint16_t NumberOfSections, uint16_t SizeOfOptionalHeader) {
  dos_header DH = {};
  DH.Magic[0] = 'M';
  DH.Magic[1] = 'Z';
  DH.AddressOfNewExeHeader = PESignatureOffset;
  writeAt(Buf, 0, DH);
  writeBytes(Buf, PESignatureOffset,
             StringRef(COFF::PEMagic, sizeof(COFF::PEMagic)));
  coff_file_header FH = {};
  FH.Machine = Machine;
  FH.NumberOfSections = NumberOfSections;
  FH.SizeOfOptionalHeader = SizeOfOptionalHeader;
  writeAt(Buf, PEFileHeaderOffset, FH);
}

// Returns a PE32+ image of FileSize bytes with the given section headers and
// empty data directories.
std::vector<uint8_t> makePE32PlusImage(uint16_t Machine,
                                       ArrayRef<coff_section> Sections,
                                       size_t FileSize) {
  std::vector<uint8_t> Buf(FileSize);
  writePEHeaders(Buf, Machine, Sections.size(),
                 sizeof(pe32plus_header) +
                     NumDataDirectories * sizeof(data_directory));
  pe32plus_header OH = {};
  OH.Magic = COFF::PE32Header::PE32_PLUS;
  OH.ImageBase = 0x180000000ULL;
  OH.SectionAlignment = 0x1000;
  OH.FileAlignment = 0x200;
  OH.SizeOfImage = 0x10000;
  OH.SizeOfHeaders = 0x200;
  OH.NumberOfRvaAndSize = NumDataDirectories;
  writeAt(Buf, OptionalHeaderOffset, OH);
  for (size_t I = 0; I != Sections.size(); ++I)
    writeAt(Buf, PESectionTableOffset + I * sizeof(coff_section), Sections[I]);
  return Buf;
}

void setDataDirectory(std::vector<uint8_t> &Buf, unsigned Index, uint32_t RVA,
                      uint32_t Size) {
  size_t Offset = DataDirectoryOffset + Index * sizeof(data_directory);
  write32(Buf, Offset + offsetof(data_directory, RelativeVirtualAddress), RVA);
  write32(Buf, Offset + offsetof(data_directory, Size), Size);
}

Expected<std::unique_ptr<COFFObjectFile>>
createObject(const std::vector<uint8_t> &Buf) {
  return COFFObjectFile::create(MemoryBufferRef(
      StringRef(reinterpret_cast<const char *>(Buf.data()), Buf.size()),
      "test"));
}

} // namespace

TEST(COFFObjectFileTest, TruncatedPE32PlusHeader) {
  // There is room for a PE32 optional header, but not for the larger PE32+
  // header announced by the magic number.
  std::vector<uint8_t> Buf(OptionalHeaderOffset + sizeof(pe32_header));
  writePEHeaders(Buf, COFF::IMAGE_FILE_MACHINE_AMD64, 0, 0);
  write16(Buf, OptionalHeaderOffset, COFF::PE32Header::PE32_PLUS);
  EXPECT_THAT_EXPECTED(createObject(Buf), FailedWithMessage(EOFMessage));
}

TEST(COFFObjectFileTest, LoadConfigLargerThanFile) {
  // The load config directory covers only the Size field of the structure,
  // and that field claims more bytes than are left in the file.
  constexpr uint32_t ConfigOffset =
      0x100 - offsetof(coff_load_configuration64, CHPEMetadataPointer);
  static_assert(ConfigOffset >= sizeof(uint32_t), "no room for the Size field");
  coff_section Sec = makeSection(".rdata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::LOAD_CONFIG_TABLE, 0x1000 + ConfigOffset,
                   sizeof(uint32_t));
  write32(Buf, 0x200 + ConfigOffset, sizeof(coff_load_configuration64));
  EXPECT_THAT_EXPECTED(createObject(Buf), FailedWithMessage(EOFMessage));
}

TEST(COFFObjectFileTest, DelayImportTableSmallerThanEntry) {
  // A 16-byte delay import table at the end of the file holds no complete
  // 32-byte descriptor.
  coff_section Sec = makeSection(".didat", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  writeBytes(Buf, 0x200, StringRef("a.dll", 6));
  setDataDirectory(Buf, COFF::DELAY_IMPORT_DESCRIPTOR, 0x10F0, 16);
  write32(Buf, 0x2F0 + offsetof(delay_import_directory_table_entry, Name),
          0x1000);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  unsigned NumEntries = 0;
  for (const DelayImportDirectoryEntryRef &Dir :
       (*ObjOrErr)->delay_import_directories()) {
    StringRef Name;
    if (Error E = Dir.getName(Name)) {
      consumeError(std::move(E));
      break;
    }
    ++NumEntries;
  }
  EXPECT_EQ(NumEntries, 0u);
}

TEST(COFFObjectFileTest, ImportTableSmallerThanEntry) {
  // A 4-byte import table at the end of the file.
  coff_section Sec = makeSection(".idata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::IMPORT_TABLE, 0x10FC, 4);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  if (ObjOrErr)
    EXPECT_EQ(std::distance((*ObjOrErr)->import_directory_begin(),
                            (*ObjOrErr)->import_directory_end()),
              0);
  EXPECT_THAT_EXPECTED(ObjOrErr, FailedWithMessage(EOFMessage));
}

TEST(COFFObjectFileTest, ImportTableWithoutTerminator) {
  // One import descriptor that ends at the end of the file, without the null
  // descriptor that should follow it.
  constexpr uint32_t DirOffset =
      0x100 - sizeof(coff_import_directory_table_entry);
  coff_section Sec = makeSection(".idata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  writeBytes(Buf, 0x200, StringRef("a.dll", 6));
  setDataDirectory(Buf, COFF::IMPORT_TABLE, 0x1000 + DirOffset,
                   sizeof(coff_import_directory_table_entry));
  write32(Buf,
          0x200 + DirOffset +
              offsetof(coff_import_directory_table_entry, NameRVA),
          0x1000);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  unsigned NumEntries = 0;
  for (const ImportDirectoryEntryRef &Dir : (*ObjOrErr)->import_directories()) {
    StringRef Name;
    EXPECT_THAT_ERROR(Dir.getName(Name), Succeeded());
    EXPECT_EQ(Name, "a.dll");
    ++NumEntries;
  }
  EXPECT_EQ(NumEntries, 1u);
}

TEST(COFFObjectFileTest, ImportLookupTableWithoutTerminator) {
  // The import lookup table holds one entry that ends at the end of the file,
  // without the null entry that should follow it.
  coff_section Sec = makeSection(".idata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::IMPORT_TABLE, 0x1000,
                   2 * sizeof(coff_import_directory_table_entry));
  write32(Buf,
          0x200 +
              offsetof(coff_import_directory_table_entry, ImportLookupTableRVA),
          0x10F8);
  write32(Buf, 0x200 + offsetof(coff_import_directory_table_entry, NameRVA),
          0x1080);
  writeBytes(Buf, 0x280, StringRef("a.dll", 6));
  write64(Buf, 0x2F8, 0x8000000000000001ULL); // Import by ordinal 1.
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  unsigned NumEntries = 0;
  for (const ImportDirectoryEntryRef &Dir : (*ObjOrErr)->import_directories()) {
    EXPECT_EQ(std::distance(Dir.lookup_table_begin(), Dir.lookup_table_end()),
              1);
    ++NumEntries;
  }
  EXPECT_EQ(NumEntries, 1u);
}

TEST(COFFObjectFileTest, DebugDataPastEndOfFile) {
  // The CodeView record of the debug directory lies in the part of .rdata
  // that is missing from the file.
  coff_section Sec = makeSection(".rdata", 0x1000, 0x200, 0x200, 0x200);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::DEBUG_DIRECTORY, 0x1000, sizeof(debug_directory));
  write32(Buf, 0x200 + offsetof(debug_directory, Type),
          COFF::IMAGE_DEBUG_TYPE_CODEVIEW);
  write32(Buf, 0x200 + offsetof(debug_directory, SizeOfData), 0x40);
  write32(Buf, 0x200 + offsetof(debug_directory, AddressOfRawData), 0x1100);
  write32(Buf, 0x200 + offsetof(debug_directory, PointerToRawData), 0x300);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  const codeview::DebugInfo *PDBInfo = nullptr;
  StringRef PDBFileName;
  EXPECT_THAT_ERROR((*ObjOrErr)->getDebugPDBInfo(PDBInfo, PDBFileName),
                    FailedWithMessage(EOFMessage));
}

TEST(COFFObjectFileTest, ExportTableSmallerThanHeader) {
  // A 4-byte export table at the end of the file.
  coff_section Sec = makeSection(".edata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::EXPORT_TABLE, 0x10FC, 4);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  if (ObjOrErr)
    EXPECT_EQ(std::distance((*ObjOrErr)->export_directory_begin(),
                            (*ObjOrErr)->export_directory_end()),
              0);
  EXPECT_THAT_EXPECTED(ObjOrErr, FailedWithMessage(EOFMessage));
}

TEST(COFFObjectFileTest, ExportAddressTablePastEndOfFile) {
  // Two exports, but only the first export address table entry is in the
  // file.
  coff_section Sec = makeSection(".edata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::EXPORT_TABLE, 0x1000,
                   sizeof(export_directory_table_entry));
  write32(Buf,
          0x200 + offsetof(export_directory_table_entry, AddressTableEntries),
          2);
  write32(Buf,
          0x200 + offsetof(export_directory_table_entry, ExportAddressTableRVA),
          0x10FC);
  write32(Buf, 0x2FC, 0x1000);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  unsigned NumValid = 0, NumInvalid = 0;
  for (const ExportDirectoryEntryRef &Exp : (*ObjOrErr)->export_directories()) {
    uint32_t RVA;
    if (Error E = Exp.getExportRVA(RVA)) {
      consumeError(std::move(E));
      ++NumInvalid;
    } else {
      EXPECT_EQ(RVA, 0x1000u);
      ++NumValid;
    }
  }
  EXPECT_EQ(NumValid, 1u);
  EXPECT_EQ(NumInvalid, 1u);
}

TEST(COFFObjectFileTest, ExportNamePointerTablePastEndOfFile) {
  // Two named exports, but only the first name pointer is in the file.
  coff_section Sec = makeSection(".edata", 0x1000, 0x100, 0x200, 0x100);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::EXPORT_TABLE, 0x1000,
                   sizeof(export_directory_table_entry));
  write32(Buf,
          0x200 + offsetof(export_directory_table_entry, AddressTableEntries),
          2);
  write32(Buf,
          0x200 + offsetof(export_directory_table_entry, NumberOfNamePointers),
          2);
  write32(Buf,
          0x200 + offsetof(export_directory_table_entry, ExportAddressTableRVA),
          0x1080);
  write32(Buf, 0x200 + offsetof(export_directory_table_entry, OrdinalTableRVA),
          0x1090);
  write32(Buf, 0x200 + offsetof(export_directory_table_entry, NamePointerRVA),
          0x10FC);
  write16(Buf, 0x290, 0);
  write16(Buf, 0x292, 1);
  writeBytes(Buf, 0x2A0, StringRef("f", 2));
  write32(Buf, 0x2FC, 0x10A0);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  SmallVector<std::string, 2> Names;
  unsigned NumInvalid = 0;
  for (const ExportDirectoryEntryRef &Exp : (*ObjOrErr)->export_directories()) {
    StringRef Name;
    if (Error E = Exp.getSymbolName(Name)) {
      consumeError(std::move(E));
      ++NumInvalid;
    } else {
      Names.push_back(Name.str());
    }
  }
  EXPECT_THAT(Names, testing::ElementsAre("f"));
  EXPECT_EQ(NumInvalid, 1u);
}
