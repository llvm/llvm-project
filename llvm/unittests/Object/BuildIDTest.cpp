//===- BuildIDTest.cpp - Tests for getBuildID ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Object/BuildID.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Object/COFF.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/ObjectYAML/yaml2obj.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/YAMLTraits.h"
#include "llvm/Testing/Support/Error.h"

#include "gtest/gtest.h"
#include <cstddef>
#include <cstring>

using namespace llvm;
using namespace llvm::object;

template <class ELFT>
static Expected<ELFObjectFile<ELFT>> toBinary(SmallVectorImpl<char> &Storage,
                                              StringRef Yaml) {
  raw_svector_ostream OS(Storage);
  yaml::Input YIn(Yaml);
  if (!yaml::convertYAML(YIn, OS, [](const Twine &Msg) {}))
    return createStringError(std::errc::invalid_argument,
                             "unable to convert YAML");
  return ELFObjectFile<ELFT>::create(MemoryBufferRef(OS.str(), "dummyELF"));
}

static StringRef getInvalidNoteELF(bool WithShdr) {
  static std::string WithSection(R"(
--- !ELF
FileHeader:
  Class:          ELFCLASS64
  Data:           ELFDATA2LSB
  Type:           ET_EXEC
  Machine:        EM_X86_64
ProgramHeaders:
  - Type:         PT_NOTE
    FileSize:     0x1a
    FirstSec:     .note.gnu.build-id
    LastSec:      .note.gnu.build-id
Sections:
  - Name:         .note.gnu.build-id
    Type:         SHT_NOTE
    AddressAlign: 0x04
    Notes:
      - Name:     "GNU"
        Desc:     "abb50d82b6bdc861"
        Type:     3
)");
  static std::string WithoutSection(WithSection + R"(
  - Type:         SectionHeaderTable
    NoHeaders:    true
)");
  if (WithShdr)
    return WithSection;
  return WithoutSection;
}

// The BuildID can be looked up from a section header, if there is no program
// header.
TEST(BuildIDTest, InvalidPhdrFileSizeWithShdrs) {
  SmallString<0> Storage;
  Expected<ELFObjectFile<ELF64LE>> ElfOrErr =
      toBinary<ELF64LE>(Storage, getInvalidNoteELF(true));
  ASSERT_THAT_EXPECTED(ElfOrErr, Succeeded());
  BuildIDRef BuildID = getBuildID(&ElfOrErr.get());
  EXPECT_EQ(
      StringRef(reinterpret_cast<const char *>(BuildID.data()), BuildID.size()),
      "\xAB\xB5\x0D\x82\xB6\xBD\xC8\x61");
}

// The code handles a malformed program header that points at data outside the
// file.
TEST(BuildIDTest, InvalidPhdrFileSizeNoShdrs) {
  SmallString<0> Storage;
  Expected<ELFObjectFile<ELF64LE>> ElfOrErr =
      toBinary<ELF64LE>(Storage, getInvalidNoteELF(false));
  ASSERT_THAT_EXPECTED(ElfOrErr, Succeeded());
  BuildIDRef BuildID = getBuildID(&ElfOrErr.get());
  EXPECT_EQ(
      StringRef(reinterpret_cast<const char *>(BuildID.data()), BuildID.size()),
      "");
}

// The code handles a malformed section header that points at data outside the
// file.
TEST(BuildIDTest, InvalidSectionHeader) {
  SmallString<0> Storage;
  Expected<ELFObjectFile<ELF64LE>> ElfOrErr = toBinary<ELF64LE>(Storage, R"(
--- !ELF
FileHeader:
  Class:          ELFCLASS64
  Data:           ELFDATA2LSB
  Type:           ET_EXEC
  Machine:        EM_X86_64
ProgramHeaders:
  - Type:         PT_NOTE
    FirstSec:     .note.gnu.build-id
    LastSec:      .note.gnu.build-id
Sections:
  - Name:         .note.gnu.build-id
    Type:         SHT_NOTE
    AddressAlign: 0x04
    ShOffset:     0x1a1
    Notes:
      - Name:     "GNU"
        Desc:     "abb50d82b6bdc861"
        Type:     3
)");
  ASSERT_THAT_EXPECTED(ElfOrErr, Succeeded());
  BuildIDRef BuildID = getBuildID(&ElfOrErr.get());
  EXPECT_EQ(
      StringRef(reinterpret_cast<const char *>(BuildID.data()), BuildID.size()),
      "\xAB\xB5\x0D\x82\xB6\xBD\xC8\x61");
}

namespace {

namespace TestRSDS {
constexpr char Signature[] = "RSDS";
constexpr size_t SignatureSize = sizeof(Signature) - 1;
constexpr size_t GuidSize = 16;
constexpr size_t GuidOffset = SignatureSize;
constexpr size_t AgeSize = sizeof(uint32_t);
constexpr size_t AgeOffset = GuidOffset + GuidSize;
constexpr size_t FixedSize = AgeOffset + AgeSize;
constexpr size_t PDBFileNameWithNullTerminatorSize = sizeof("test.pdb");
constexpr size_t CompleteRecordSize =
    FixedSize + PDBFileNameWithNullTerminatorSize;
} // namespace TestRSDS

class COFFBuildIDTest : public testing::Test {
protected:
  static constexpr size_t SecondPayloadOffset = 64;
  static constexpr uint32_t InitialPDBAge = 1;
  static constexpr uint32_t PayloadRVA = 0x2000;
  static constexpr uint32_t SecondPayloadRVA = PayloadRVA + SecondPayloadOffset;

  SmallString<0> Storage;
  size_t DebugOffset = 0;
  size_t PayloadOffset = 0;
  size_t PayloadSectionOffset = 0;
  size_t DirectoryOffset = 0;

  static constexpr uint8_t GUID[TestRSDS::GuidSize] = {
      0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
      0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};

  void write32(size_t Offset, uint32_t Value) {
    support::endian::write32le(Storage.data() + Offset, Value);
  }

  Expected<std::unique_ptr<COFFObjectFile>> object() {
    return COFFObjectFile::create(MemoryBufferRef(Storage, "test.exe"));
  }

  void init(bool Is64 = true, bool IsDLL = false) {
    Storage.clear();
    std::string Yaml = R"(
--- !COFF
OptionalHeader:
  ImageBase: 0x400000
  SectionAlignment: 4096
  FileAlignment: 512
  DLLCharacteristics: []
  Debug:
    RelativeVirtualAddress: 0x1000
    Size: 56
header:
  Machine: )";
    Yaml += Is64 ? "IMAGE_FILE_MACHINE_AMD64\n" : "IMAGE_FILE_MACHINE_I386\n";
    Yaml += IsDLL ? "  Characteristics: [ IMAGE_FILE_EXECUTABLE_IMAGE, "
                    "IMAGE_FILE_DLL ]\n"
                  : "  Characteristics: [ IMAGE_FILE_EXECUTABLE_IMAGE ]\n";
    Yaml += R"(
sections:
  - Name: .debug
    Characteristics: [ IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_READ ]
    VirtualAddress: 0x1000
    VirtualSize: 256
    SectionData: ')" +
            std::string(512, '0') + R"('
  - Name: .rdata
    Characteristics: [ IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_READ ]
    VirtualAddress: 0x2000
    VirtualSize: 256
    SectionData: ')" +
            std::string(512, '0') + R"('
symbols: []
)";
    raw_svector_ostream OS(Storage);
    yaml::Input YIn(Yaml);
    ASSERT_TRUE(yaml::convertYAML(YIn, OS, [](const Twine &) {}));

    auto Obj = object();
    ASSERT_THAT_EXPECTED(Obj, Succeeded());
    auto Section = (*Obj)->sections().begin();
    const coff_section *DebugSection = (*Obj)->getCOFFSection(*Section);
    ++Section;
    const coff_section *PayloadSection = (*Obj)->getCOFFSection(*Section);
    DebugOffset = DebugSection->PointerToRawData;
    PayloadOffset = PayloadSection->PointerToRawData;
    PayloadSectionOffset =
        reinterpret_cast<const char *>(PayloadSection) - Storage.data();
    DirectoryOffset = reinterpret_cast<const char *>(
                          (*Obj)->getDataDirectory(COFF::DEBUG_DIRECTORY)) -
                      Storage.data();

    write32(DebugOffset + offsetof(debug_directory, Type),
            COFF::IMAGE_DEBUG_TYPE_CODEVIEW);
    write32(DebugOffset + offsetof(debug_directory, SizeOfData),
            TestRSDS::CompleteRecordSize);
    write32(DebugOffset + offsetof(debug_directory, AddressOfRawData),
            PayloadRVA);
    memcpy(Storage.data() + PayloadOffset, TestRSDS::Signature,
           TestRSDS::SignatureSize);
    memcpy(Storage.data() + PayloadOffset + TestRSDS::GuidOffset, GUID,
           TestRSDS::GuidSize);
    write32(PayloadOffset + TestRSDS::AgeOffset, InitialPDBAge);
    memcpy(Storage.data() + PayloadOffset + TestRSDS::FixedSize, "test.pdb",
           TestRSDS::PDBFileNameWithNullTerminatorSize);
  }

  void expectMalformed() {
    auto Obj = object();
    ASSERT_THAT_EXPECTED(Obj, Succeeded());
    const codeview::DebugInfo *Info = nullptr;
    StringRef FileName = "unchanged";
    EXPECT_THAT_ERROR((*Obj)->getDebugPDBInfo(Info, FileName), Failed());
    EXPECT_EQ(Info, nullptr);
    EXPECT_EQ(FileName, "unchanged");
    EXPECT_TRUE(getBuildID(Obj->get()).empty());
  }

  void expectGuid(ArrayRef<uint8_t> ExpectedGUID) {
    auto Obj = object();
    ASSERT_THAT_EXPECTED(Obj, Succeeded());
    const codeview::DebugInfo *Info = nullptr;
    StringRef FileName;
    ASSERT_THAT_ERROR((*Obj)->getDebugPDBInfo(Info, FileName), Succeeded());
    ASSERT_NE(Info, nullptr);
    EXPECT_EQ(Info->Signature.CVSignature, OMF::Signature::PDB70);
    EXPECT_EQ(ArrayRef(Info->PDB70.Signature), ExpectedGUID);
    EXPECT_EQ(FileName, "test.pdb");
    EXPECT_EQ(getBuildID(Obj->get()), ExpectedGUID);
  }
};

// The build ID is the raw RSDS GUID, independent of the PDB age or image type.
TEST_F(COFFBuildIDTest, RawRSDSGuidAndAge) {
  for (bool Is64 : {false, true}) {
    for (bool IsDLL : {false, true}) {
      ASSERT_NO_FATAL_FAILURE(init(Is64, IsDLL));
      for (uint32_t Age : {1u, 42u}) {
        write32(PayloadOffset + TestRSDS::AgeOffset, Age);
        auto Obj = object();
        ASSERT_THAT_EXPECTED(Obj, Succeeded());
        EXPECT_EQ(getBuildID(Obj->get()), ArrayRef(GUID));
      }
    }
  }
}

// Images without a supported CodeView record and relocatable objects have no
// build ID.
TEST_F(COFFBuildIDTest, MissingAndUnsupported) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(DirectoryOffset + offsetof(data_directory, RelativeVirtualAddress),
          0);
  auto NoDirectory = object();
  ASSERT_THAT_EXPECTED(NoDirectory, Succeeded());
  EXPECT_TRUE(getBuildID(NoDirectory->get()).empty());

  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, Type), 0);
  auto NoCodeView = object();
  ASSERT_THAT_EXPECTED(NoCodeView, Succeeded());
  EXPECT_TRUE(getBuildID(NoCodeView->get()).empty());

  ASSERT_NO_FATAL_FAILURE(init());
  memcpy(Storage.data() + PayloadOffset, "NB10", 4);
  auto Unsupported = object();
  ASSERT_THAT_EXPECTED(Unsupported, Succeeded());
  EXPECT_TRUE(getBuildID(Unsupported->get()).empty());

  SmallString<0> ObjectStorage;
  raw_svector_ostream OS(ObjectStorage);
  yaml::Input YIn(R"(
--- !COFF
header:
  Machine: IMAGE_FILE_MACHINE_AMD64
sections: []
symbols: []
)");
  ASSERT_TRUE(yaml::convertYAML(YIn, OS, [](const Twine &) {}));
  auto Relocatable =
      COFFObjectFile::create(MemoryBufferRef(ObjectStorage, "test.obj"));
  ASSERT_THAT_EXPECTED(Relocatable, Succeeded());
  EXPECT_TRUE(getBuildID(Relocatable->get()).empty());
}

TEST_F(COFFBuildIDTest, ConsistentDebugDirectoryAddressAndPointer) {
  ASSERT_NO_FATAL_FAILURE(init());
  ASSERT_LE(PayloadOffset, UINT32_MAX);
  write32(DebugOffset + offsetof(debug_directory, PointerToRawData),
          static_cast<uint32_t>(PayloadOffset));
  ASSERT_NO_FATAL_FAILURE(expectGuid(GUID));
}

TEST_F(COFFBuildIDTest, StaleDebugDirectoryPointerIgnored) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, PointerToRawData),
          UINT32_MAX);
  ASSERT_NO_FATAL_FAILURE(expectGuid(GUID));
}

TEST_F(COFFBuildIDTest, ConflictingDebugDirectoryPointerIgnored) {
  ASSERT_NO_FATAL_FAILURE(init());
  ASSERT_LE(PayloadOffset + SecondPayloadOffset, UINT32_MAX);
  memcpy(Storage.data() + PayloadOffset + SecondPayloadOffset,
         Storage.data() + PayloadOffset, TestRSDS::CompleteRecordSize);
  Storage[PayloadOffset + SecondPayloadOffset + TestRSDS::GuidOffset] = '\x7f';
  write32(DebugOffset + offsetof(debug_directory, PointerToRawData),
          static_cast<uint32_t>(PayloadOffset + SecondPayloadOffset));

  uint8_t SecondGUID[sizeof(GUID)];
  memcpy(SecondGUID, GUID, sizeof(GUID));
  SecondGUID[0] = 0x7f;
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData),
          SecondPayloadRVA);
  ASSERT_NO_FATAL_FAILURE(expectGuid(SecondGUID));
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData),
          PayloadRVA);
  ASSERT_NO_FATAL_FAILURE(expectGuid(GUID));
}

// An unmapped CodeView record is unsupported even with a valid file pointer.
TEST_F(COFFBuildIDTest, ZeroAddressOfRawData) {
  ASSERT_NO_FATAL_FAILURE(init());
  ASSERT_LE(PayloadOffset, UINT32_MAX);
  write32(DebugOffset + offsetof(debug_directory, PointerToRawData),
          static_cast<uint32_t>(PayloadOffset));
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData), 0);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

TEST_F(COFFBuildIDTest, InvalidAddressDoesNotUseDebugDirectoryPointer) {
  ASSERT_NO_FATAL_FAILURE(init());
  ASSERT_LE(PayloadOffset, UINT32_MAX);
  write32(DebugOffset + offsetof(debug_directory, PointerToRawData),
          static_cast<uint32_t>(PayloadOffset));
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData),
          UINT32_MAX);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

// Only the first CodeView record is used, even if it is malformed.
TEST_F(COFFBuildIDTest, FirstCodeViewRecord) {
  ASSERT_NO_FATAL_FAILURE(init());
  size_t Second = DebugOffset + sizeof(debug_directory);
  write32(Second + offsetof(debug_directory, Type),
          COFF::IMAGE_DEBUG_TYPE_CODEVIEW);
  write32(Second + offsetof(debug_directory, SizeOfData),
          TestRSDS::CompleteRecordSize);
  write32(Second + offsetof(debug_directory, AddressOfRawData),
          SecondPayloadRVA);
  memcpy(Storage.data() + PayloadOffset + SecondPayloadOffset,
         Storage.data() + PayloadOffset, TestRSDS::CompleteRecordSize);
  Storage[PayloadOffset + SecondPayloadOffset + TestRSDS::GuidOffset] = '\x7f';
  auto Obj = object();
  ASSERT_THAT_EXPECTED(Obj, Succeeded());
  EXPECT_EQ(getBuildID(Obj->get()), ArrayRef(GUID));
  write32(DebugOffset + offsetof(debug_directory, SizeOfData),
          TestRSDS::FixedSize - sizeof(uint8_t));
  EXPECT_TRUE(getBuildID(Obj->get()).empty());
  write32(DebugOffset + offsetof(debug_directory, Type), 0);
  BuildIDRef SecondID = getBuildID(Obj->get());
  ASSERT_EQ(SecondID.size(), TestRSDS::GuidSize);
  EXPECT_EQ(SecondID[0], 0x7f);
}

// The PDB filename is restricted to the bytes declared in the CodeView record.
TEST_F(COFFBuildIDTest, BoundedPDBFileName) {
  ASSERT_NO_FATAL_FAILURE(init());
  auto Obj = object();
  ASSERT_THAT_EXPECTED(Obj, Succeeded());
  const codeview::DebugInfo *Info = nullptr;
  StringRef FileName;
  ASSERT_THAT_ERROR((*Obj)->getDebugPDBInfo(Info, FileName), Succeeded());
  ASSERT_NE(Info, nullptr);
  EXPECT_EQ(FileName, "test.pdb");
  write32(DebugOffset + offsetof(debug_directory, SizeOfData),
          TestRSDS::FixedSize + sizeof(char));
  ASSERT_THAT_ERROR((*Obj)->getDebugPDBInfo(Info, FileName), Succeeded());
  EXPECT_EQ(FileName, "t");
}

// An empty PDB path does not prevent extraction of the RSDS GUID.
TEST_F(COFFBuildIDTest, EmptyPDBPathStillHasBuildID) {
  ASSERT_NO_FATAL_FAILURE(init());
  Storage[PayloadOffset + TestRSDS::FixedSize] = '\0';
  write32(DebugOffset + offsetof(debug_directory, SizeOfData),
          TestRSDS::FixedSize + sizeof(char));
  auto Obj = object();
  ASSERT_THAT_EXPECTED(Obj, Succeeded());
  EXPECT_EQ(getBuildID(Obj->get()), ArrayRef(GUID));
}

// The fixed-size RSDS payload contains the signature and GUID; a filename is
// not required for Build ID extraction.
TEST_F(COFFBuildIDTest, RSDSGuidWithoutPDBFileName) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, SizeOfData),
          TestRSDS::FixedSize);
  auto Obj = object();
  ASSERT_THAT_EXPECTED(Obj, Succeeded());
  EXPECT_EQ(getBuildID(Obj->get()), ArrayRef(GUID));

  const codeview::DebugInfo *Info = nullptr;
  StringRef FileName;
  EXPECT_THAT_ERROR((*Obj)->getDebugPDBInfo(Info, FileName), Failed());
}

// Invalid payload sizes, addresses, and file bounds are rejected without
// producing a build ID.
TEST_F(COFFBuildIDTest, MalformedPayload) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, SizeOfData),
          TestRSDS::FixedSize - sizeof(uint8_t));
  ASSERT_NO_FATAL_FAILURE(expectMalformed());

  ASSERT_NO_FATAL_FAILURE(init());
  write32(PayloadSectionOffset + offsetof(coff_section, SizeOfRawData), 28);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());

  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData), 0x20f0);
  write32(DebugOffset + offsetof(debug_directory, SizeOfData), 32);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());

  ASSERT_NO_FATAL_FAILURE(init());
  Storage.resize(PayloadOffset + TestRSDS::FixedSize);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());

  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData), 0x3000);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());

  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, SizeOfData), UINT32_MAX);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());

  ASSERT_NO_FATAL_FAILURE(init());
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData),
          UINT32_MAX);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

// A debug directory that is incomplete in its declared size or file contents
// prevents the object from being parsed.
TEST_F(COFFBuildIDTest, TruncatedDebugDirectory) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(DirectoryOffset + offsetof(data_directory, Size), 27);
  EXPECT_THAT_EXPECTED(object(), Failed());

  ASSERT_NO_FATAL_FAILURE(init());
  Storage.resize(DebugOffset + 27);
  EXPECT_THAT_EXPECTED(object(), Failed());
}

// A payload in the virtual section but beyond its raw data is rejected.
TEST_F(COFFBuildIDTest, OffsetBeyondRawContentsRejected) {
  ASSERT_NO_FATAL_FAILURE(init());
  memmove(Storage.data() + PayloadOffset + 28, Storage.data() + PayloadOffset,
          33);
  write32(PayloadSectionOffset + offsetof(coff_section, SizeOfRawData), 16);
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData), 0x201c);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

// A section with no raw-data pointer cannot supply a nonempty payload.
TEST_F(COFFBuildIDTest, ZeroRawDataPointerWithNonzeroSizeRejected) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(PayloadSectionOffset + offsetof(coff_section, PointerToRawData), 0);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

// An empty range inside a virtual-only section is valid, but a nonempty range
// or an RVA at the section end is not.
TEST_F(COFFBuildIDTest, EmptyRangeInVirtualOnlySection) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(PayloadSectionOffset + offsetof(coff_section, SizeOfRawData), 0);
  write32(PayloadSectionOffset + offsetof(coff_section, PointerToRawData), 0);
  auto Obj = object();
  ASSERT_THAT_EXPECTED(Obj, Succeeded());
  ArrayRef<uint8_t> Contents(GUID);
  EXPECT_THAT_ERROR((*Obj)->getRvaAndSizeAsBytes(0x20ff, 0, Contents),
                    Succeeded());
  EXPECT_TRUE(Contents.empty());
  EXPECT_THAT_ERROR((*Obj)->getRvaAndSizeAsBytes(0x20ff, 1, Contents),
                    Failed());
  EXPECT_THAT_ERROR((*Obj)->getRvaAndSizeAsBytes(0x2100, 0, Contents),
                    Failed());
}

// A raw-data pointer beyond the end of the file cannot supply a payload.
TEST_F(COFFBuildIDTest, RawDataPointerBeyondFileRejected) {
  ASSERT_NO_FATAL_FAILURE(init());
  ASSERT_LT(Storage.size(), UINT32_MAX);
  write32(PayloadSectionOffset + offsetof(coff_section, PointerToRawData),
          static_cast<uint32_t>(Storage.size() + 1));
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

// A payload offset beyond the file is rejected even if its section starts
// within the file.
TEST_F(COFFBuildIDTest, PayloadOffsetBeyondFileRejected) {
  ASSERT_NO_FATAL_FAILURE(init());
  ASSERT_GT(Storage.size(), 16u);
  ASSERT_LE(Storage.size(), UINT32_MAX);
  write32(PayloadSectionOffset + offsetof(coff_section, PointerToRawData),
          static_cast<uint32_t>(Storage.size() - 16));
  write32(DebugOffset + offsetof(debug_directory, AddressOfRawData), 0x201c);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

// A complete payload remains usable even if later section data is truncated.
TEST_F(COFFBuildIDTest, FileBackedPayloadWithTruncatedSectionTail) {
  ASSERT_NO_FATAL_FAILURE(init());
  size_t FileOffset = Storage.size() - TestRSDS::CompleteRecordSize;
  memcpy(Storage.data() + FileOffset, Storage.data() + PayloadOffset,
         TestRSDS::CompleteRecordSize);
  write32(PayloadSectionOffset + offsetof(coff_section, PointerToRawData),
          FileOffset);
  auto Obj = object();
  ASSERT_THAT_EXPECTED(Obj, Succeeded());
  EXPECT_EQ(getBuildID(Obj->get()), ArrayRef(GUID));
}

// A virtual-only section cannot supply the bytes needed for a CodeView record.
TEST_F(COFFBuildIDTest, VirtualOnlySectionRejected) {
  ASSERT_NO_FATAL_FAILURE(init());
  write32(PayloadSectionOffset + offsetof(coff_section, SizeOfRawData), 0);
  write32(PayloadSectionOffset + offsetof(coff_section, PointerToRawData), 0);
  ASSERT_NO_FATAL_FAILURE(expectMalformed());
}

} // namespace
