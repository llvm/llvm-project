//===- COFFObjectFileTest.cpp - Tests for COFFObjectFile ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallVector.h"
#include "llvm/Object/COFF.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"
#include <optional>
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
  auto *Dirs =
      reinterpret_cast<data_directory *>(Buf.data() + DataDirectoryOffset);
  Dirs[Index].RelativeVirtualAddress = RVA;
  Dirs[Index].Size = Size;
}

Expected<std::unique_ptr<COFFObjectFile>>
createObject(const std::vector<uint8_t> &Buf) {
  return COFFObjectFile::create(MemoryBufferRef(
      StringRef(reinterpret_cast<const char *>(Buf.data()), Buf.size()),
      "test"));
}

// An ARM64X image whose load config, at the start of .rdata, points to a
// version 2 dynamic value relocation table with one ARM64X fixup block.
constexpr uint32_t RDataRVA = 0x1000;
constexpr uint32_t RDataOffset = 0x200;
constexpr uint32_t RDataSize = 0x200;
constexpr uint32_t DVRTOffset = 0x180; // Offset of the DVRT in .rdata.

std::vector<uint8_t> makeARM64XImage(size_t FileSize,
                                     ArrayRef<coff_section> ExtraSections,
                                     uint32_t PageRVA,
                                     ArrayRef<uint16_t> Fixups) {
  SmallVector<coff_section, 2> Sections;
  Sections.push_back(
      makeSection(".rdata", RDataRVA, RDataSize, RDataOffset, RDataSize));
  Sections.append(ExtraSections.begin(), ExtraSections.end());
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_ARM64X, Sections, FileSize);

  constexpr uint32_t ConfigSize = sizeof(coff_load_configuration64);
  static_assert(ConfigSize <= DVRTOffset, "load config overlaps the DVRT");
  setDataDirectory(Buf, COFF::LOAD_CONFIG_TABLE, RDataRVA, ConfigSize);
  auto *Config =
      reinterpret_cast<coff_load_configuration64 *>(Buf.data() + RDataOffset);
  Config->Size = ConfigSize;
  Config->DynamicValueRelocTableOffset = DVRTOffset;
  Config->DynamicValueRelocTableSection = 1;

  uint32_t BlockSize = alignTo(sizeof(coff_base_reloc_block_header) +
                                   Fixups.size() * sizeof(uint16_t),
                               sizeof(uint32_t));
  size_t Offset = RDataOffset + DVRTOffset;
  auto *Table =
      reinterpret_cast<coff_dynamic_reloc_table *>(Buf.data() + Offset);
  Table->Version = 2;
  Table->Size = sizeof(coff_dynamic_relocation64_v2) + BlockSize;
  Offset += sizeof(coff_dynamic_reloc_table);

  auto *Reloc =
      reinterpret_cast<coff_dynamic_relocation64_v2 *>(Buf.data() + Offset);
  Reloc->HeaderSize = sizeof(coff_dynamic_relocation64_v2);
  Reloc->FixupInfoSize = BlockSize;
  Reloc->Symbol = COFF::IMAGE_DYNAMIC_RELOCATION_ARM64X;
  Offset += sizeof(coff_dynamic_relocation64_v2);

  auto *Block =
      reinterpret_cast<coff_base_reloc_block_header *>(Buf.data() + Offset);
  Block->PageRVA = PageRVA;
  Block->BlockSize = BlockSize;
  Offset += sizeof(coff_base_reloc_block_header);

  auto *OutFixups =
      reinterpret_cast<support::ulittle16_t *>(Buf.data() + Offset);
  for (size_t I = 0; I != Fixups.size(); ++I)
    OutFixups[I] = Fixups[I];
  return Buf;
}

// Encodes an ARM64X fixup that stores the 8-byte Value at PageOffset.
SmallVector<uint16_t, 5> makeARM64XValueFixup(uint16_t PageOffset,
                                              uint64_t Value) {
  SmallVector<uint16_t, 5> Entries;
  Entries.push_back((3 << 14) |
                    (COFF::IMAGE_DVRT_ARM64X_FIXUP_TYPE_VALUE << 12) |
                    PageOffset);
  for (unsigned I = 0; I != 4; ++I)
    Entries.push_back(static_cast<uint16_t>(Value >> (16 * I)));
  return Entries;
}

// Writes the COFF header and a string table holding ".obj.arm64ec" of an
// ARM64 object file with the given section headers. All sections are named
// "/4", i.e. ".obj.arm64ec". Returns the offset after the string table.
uint32_t writeARM64Object(std::vector<uint8_t> &Buf,
                          ArrayRef<coff_section> Sections) {
  const uint32_t StringTableOffset =
      sizeof(coff_file_header) + Sections.size() * sizeof(coff_section);
  coff_file_header FH = {};
  FH.Machine = COFF::IMAGE_FILE_MACHINE_ARM64;
  FH.NumberOfSections = Sections.size();
  FH.PointerToSymbolTable = StringTableOffset;
  writeAt(Buf, 0, FH);
  for (size_t I = 0; I != Sections.size(); ++I)
    writeAt(Buf, sizeof(coff_file_header) + I * sizeof(coff_section),
            Sections[I]);
  StringRef Name(kArm64ECSectionName.data(), kArm64ECSectionName.size() + 1);
  *reinterpret_cast<support::ulittle32_t *>(Buf.data() + StringTableOffset) =
      sizeof(uint32_t) + Name.size();
  writeBytes(Buf, StringTableOffset + sizeof(uint32_t), Name);
  return StringTableOffset + sizeof(uint32_t) + Name.size();
}

constexpr uint32_t ARM64ObjectStringTableSize =
    sizeof(uint32_t) + kArm64ECSectionName.size() + 1;

} // namespace

TEST(COFFObjectFileTest, ImportNamePastEndOfFile) {
  // .idata claims 0x100 more bytes of raw data than the file has, and the
  // import name RVA points into that missing part.
  coff_section Sec = makeSection(".idata", 0x1000, 0x200, 0x200, 0x200);
  std::vector<uint8_t> Buf =
      makePE32PlusImage(COFF::IMAGE_FILE_MACHINE_AMD64, Sec, 0x300);
  setDataDirectory(Buf, COFF::IMPORT_TABLE, 0x1000,
                   2 * sizeof(coff_import_directory_table_entry));
  auto *Import =
      reinterpret_cast<coff_import_directory_table_entry *>(Buf.data() + 0x200);
  Import->NameRVA = 0x1100;
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  unsigned NumEntries = 0;
  for (const ImportDirectoryEntryRef &Dir : (*ObjOrErr)->import_directories()) {
    StringRef Name;
    EXPECT_THAT_ERROR(Dir.getName(Name), FailedWithMessage(EOFMessage));
    ++NumEntries;
  }
  EXPECT_EQ(NumEntries, 1u);
}

TEST(COFFObjectFileTest, ARM64XHeaderFixupPastEndOfFile) {
  // An ARM64X fixup of the PE header area (page RVA 0) that would write the
  // last 8 bytes of the first page, in a file that is smaller than a page.
  constexpr uint32_t FileSize = 0xFF8;
  std::vector<uint8_t> Buf = makeARM64XImage(
      FileSize, {}, 0, makeARM64XValueFixup(0xFF8, 0x1122334455667788ULL));
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  if (ObjOrErr)
    EXPECT_FALSE((*ObjOrErr)->getHybridObjectView());
  EXPECT_THAT_EXPECTED(
      ObjOrErr, FailedWithMessage("Invalid ARM64X relocation RVA (4088)"));
}

TEST(COFFObjectFileTest, ARM64XFixupPastEndOfFile) {
  // An ARM64X fixup in .data, whose raw data is declared to extend past the
  // end of the file, targets the first bytes after the file.
  constexpr uint32_t FileSize = 0x400;
  coff_section Data =
      makeSection(".data", 0x2000, 0x1000, FileSize - 0x10, 0x1000);
  std::vector<uint8_t> Buf =
      makeARM64XImage(FileSize, Data, 0x2000,
                      makeARM64XValueFixup(0x10, 0x1122334455667788ULL));
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  if (ObjOrErr)
    EXPECT_FALSE((*ObjOrErr)->getHybridObjectView());
  EXPECT_THAT_EXPECTED(ObjOrErr, FailedWithMessage(EOFMessage));
}

TEST(COFFObjectFileTest, ARM64XFixupAfterStrippedFixup) {
  // The first ARM64X fixup ends in the stripped part of .data1, which doesn't
  // prevent loading the object, but the fixups after it must not be applied
  // without being validated: the second one targets the first bytes after the
  // end of the file.
  constexpr uint32_t FileSize = 0x410;
  coff_section Sections[] = {
      makeSection(".data1", 0x2000, 0x10, 0x400, 0x4),
      makeSection(".data2", 0x2010, 0x1000, 0x400, 0x1000)};
  SmallVector<uint16_t, 10> Fixups;
  Fixups.append(makeARM64XValueFixup(0, 0x1122334455667788ULL));
  Fixups.append(makeARM64XValueFixup(0x20, 0x1122334455667788ULL));
  std::vector<uint8_t> Buf =
      makeARM64XImage(FileSize, Sections, 0x2000, Fixups);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  EXPECT_TRUE((*ObjOrErr)->dynamic_relocs().empty());
  EXPECT_FALSE((*ObjOrErr)->getHybridObjectView());
}

TEST(COFFObjectFileTest, ARM64XFixupInFile) {
  // A well-formed ARM64X fixup at the very end of a section is applied to the
  // hybrid view.
  constexpr uint32_t FileSize = 0x600;
  coff_section Data = makeSection(".data", 0x2000, 0x200, 0x400, 0x200);
  std::vector<uint8_t> Buf =
      makeARM64XImage(FileSize, Data, 0x2000,
                      makeARM64XValueFixup(0x1F8, 0x1122334455667788ULL));
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  std::unique_ptr<MemoryBuffer> View = (*ObjOrErr)->getHybridObjectView();
  ASSERT_TRUE(View);
  ASSERT_EQ(View->getBufferSize(), FileSize);
  EXPECT_EQ(support::endian::read64le(View->getBufferStart() + 0x5F8),
            0x1122334455667788ULL);
}

TEST(COFFObjectFileTest, HybridSectionOverlappingHeaders) {
  // The raw data of .obj.arm64ec starts inside the COFF header and covers the
  // rest of the file, so a copy without it is smaller than the headers that
  // would need to be updated in it.
  constexpr uint32_t RawDataOffset = 16;
  constexpr uint32_t FileSize = sizeof(coff_file_header) +
                                sizeof(coff_section) +
                                ARM64ObjectStringTableSize;
  std::vector<uint8_t> Buf(FileSize);
  ASSERT_EQ(writeARM64Object(Buf, makeSection("/4", 0, 0, RawDataOffset,
                                              FileSize - RawDataOffset)),
            FileSize);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  EXPECT_FALSE((*ObjOrErr)->findHybridObjectSection());
  EXPECT_FALSE((*ObjOrErr)->stripHybridSection());
}

TEST(COFFObjectFileTest, HybridSectionPastEndOfFile) {
  // Two .obj.arm64ec sections. The raw data of the first one extends past the
  // end of the file, so the second one is the hybrid object.
  const char Payload[] = "payload";
  constexpr uint32_t PayloadOffset = sizeof(coff_file_header) +
                                     2 * sizeof(coff_section) +
                                     ARM64ObjectStringTableSize;
  constexpr uint32_t FileSize = PayloadOffset + sizeof(Payload);
  std::vector<uint8_t> Buf(FileSize);
  coff_section Sections[] = {
      makeSection("/4", 0, 0, PayloadOffset + 2, sizeof(Payload) * 2),
      makeSection("/4", 0, 0, PayloadOffset, sizeof(Payload))};
  ASSERT_EQ(writeARM64Object(Buf, Sections), PayloadOffset);
  writeBytes(Buf, PayloadOffset, StringRef(Payload, sizeof(Payload)));
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  std::optional<MemoryBufferRef> Hybrid =
      (*ObjOrErr)->findHybridObjectSection();
  ASSERT_TRUE(Hybrid);
  EXPECT_EQ(Hybrid->getBuffer(), StringRef(Payload, sizeof(Payload)));
  std::unique_ptr<MemoryBuffer> Native = (*ObjOrErr)->stripHybridSection();
  ASSERT_TRUE(Native);
  EXPECT_EQ(Native->getBufferSize(), FileSize - sizeof(Payload));
}

TEST(COFFObjectFileTest, RelocationsOutOfBounds) {
  // The only section claims one relocation in a table that starts at the end
  // of the file.
  constexpr uint32_t FileSize = sizeof(coff_file_header) + sizeof(coff_section);
  std::vector<uint8_t> Buf(FileSize);
  coff_file_header FH = {};
  FH.Machine = COFF::IMAGE_FILE_MACHINE_AMD64;
  FH.NumberOfSections = 1;
  writeAt(Buf, 0, FH);
  coff_section Sec = makeSection(".data", 0, 0, 0, 0);
  Sec.PointerToRelocations = FileSize;
  Sec.NumberOfRelocations = 1;
  writeAt(Buf, sizeof(coff_file_header), Sec);
  Expected<std::unique_ptr<COFFObjectFile>> ObjOrErr = createObject(Buf);
  ASSERT_THAT_EXPECTED(ObjOrErr, Succeeded());
  Expected<const coff_section *> SecOrErr = (*ObjOrErr)->getSection(1);
  ASSERT_THAT_EXPECTED(SecOrErr, Succeeded());
  EXPECT_TRUE((*ObjOrErr)->getRelocations(*SecOrErr).empty());
}
