//===-- ObjectFileMachOTest.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ObjectFile/Mach-O/ObjectFileMachO.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/FileSpec.h"
#include "lldb/lldb-defines.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

#ifdef __APPLE__
#include <dlfcn.h>
#endif

using namespace lldb;
using namespace lldb_private;
using namespace llvm;

namespace {
class ObjectFileMachOTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileMachO> subsystems;
};
} // namespace

#if defined(__APPLE__)
TEST_F(ObjectFileMachOTest, ModuleFromSharedCacheInfo) {
  ArchSpec arch("arm64-apple-macosx-");

  Platform::SetHostPlatform(PlatformRemoteMacOSX::CreateInstance(true, &arch));

  SharedCacheImageInfo image_info = HostInfo::GetSharedCacheImageInfo(
      "/usr/lib/libobjc.A.dylib", lldb::eSymbolSharedCacheUseHostSharedCache);
  EXPECT_TRUE(image_info.GetUUID());
  EXPECT_TRUE(image_info.GetExtractor());

  ModuleSpec spec(FileSpec(), UUID(), image_info.GetExtractor());
  lldb::ModuleSP module = std::make_shared<Module>(spec);
  ObjectFile *OF = module->GetObjectFile();
  ASSERT_TRUE(llvm::isa<ObjectFileMachO>(OF));
  EXPECT_TRUE(
      OF->GetArchitecture().IsCompatibleMatch(HostInfo::GetArchitecture()));
  Symtab *symtab = OF->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  void *libobjc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY);
  ASSERT_NE(libobjc, nullptr);

  // This function checks that if we read something from the
  // ObjectFile we get through the shared cache in-mmeory
  // buffer, it matches what we get by reading directly the
  // memory of the symbol.
  auto check_symbol = [&](const char *sym_name) {
    std::vector<uint32_t> symbol_indices;
    symtab->FindAllSymbolsWithNameAndType(ConstString(sym_name),
                                          lldb::eSymbolTypeAny, symbol_indices);
    EXPECT_EQ(symbol_indices.size(), 1u);

    const Symbol *sym = symtab->SymbolAtIndex(symbol_indices[0]);
    ASSERT_NE(sym, nullptr);
    Address base = sym->GetAddress();
    size_t size = sym->GetByteSize();
    ASSERT_NE(size, 0u);
    uint8_t buffer[size];
    EXPECT_EQ(OF->ReadSectionData(base.GetSection().get(), base.GetOffset(),
                                  buffer, size),
              size);

    void *sym_addr = dlsym(libobjc, sym_name);
    ASSERT_NE(sym_addr, nullptr);
    EXPECT_EQ(memcmp(buffer, sym_addr, size), 0);
  };

  // Read a symbol from the __TEXT segment...
  check_symbol("objc_begin_catch");
  // ... and one from the __DATA segment
  check_symbol("OBJC_IVAR_$_NSObject.isa");
}

TEST_F(ObjectFileMachOTest, SharedCacheImageExtractorIsShared) {
  auto get_extractor = [] {
    return HostInfo::GetSharedCacheImageInfo(
               "/usr/lib/libobjc.A.dylib",
               lldb::eSymbolSharedCacheUseHostSharedCache)
        .GetExtractor();
  };
  lldb::DataExtractorSP extractor_sp = get_extractor();
  ASSERT_TRUE(extractor_sp);
  EXPECT_EQ(extractor_sp, get_extractor());
}

TEST_F(ObjectFileMachOTest, IndirectSymbolsInTheSharedCache) {
  SharedCacheImageInfo image_info = HostInfo::GetSharedCacheImageInfo(
      "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit",
      lldb::eSymbolSharedCacheUseHostSharedCache);
  ModuleSpec spec(FileSpec(), UUID(), image_info.GetExtractor());
  lldb::ModuleSP module = std::make_shared<Module>(spec);

  ObjectFile *OF = module->GetObjectFile();
  ASSERT_TRUE(llvm::isa<ObjectFileMachO>(OF));
  EXPECT_TRUE(
      OF->GetArchitecture().IsCompatibleMatch(HostInfo::GetArchitecture()));

  // Check that we can parse the symbol table several times over without
  // crashing.
  Symtab symtab(OF);
  for (size_t i = 0; i < 10; i++)
    OF->ParseSymtab(symtab);
}
#endif

// Regression fixture: a Mach-O whose load commands all have cmdsize = 0.
// With ncmds set near INT_MAX the functions hang.  The fix breaks out of
// the loop as soon as cmdsize < sizeof(load_command).  Found by
// lldb-target-fuzzer.
TEST_F(ObjectFileMachOTest, ZeroCmdSize) {
  // Minimal little-endian x86_64 Mach-O: mach_header_64 (32 bytes) followed
  // by a single load_command with cmdsize = 0.  ncmds is set to 0x7FFFFFFF so
  // that without the fix the loops in GetAllArchSpecs/GetUUID never return in
  // practice; with the fix they break on the very first iteration.
  // Reaching the assertion below is the regression check.
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x01000007
  cpusubtype:      0x80000003
  filetype:        0x00000002
  ncmds:           0x7FFFFFFF
  sizeofcmds:      8
  flags:           0x00000000
  reserved:        0x00000000
LoadCommands:
  - cmd:             LC_THREAD
    cmdsize:         0
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  ModuleSpec Spec = ExpectedFile->moduleSpec();
  lldb::DataExtractorSP DataSP = Spec.GetExtractor();
  // Before the fix GetAllArchSpecs loops ~0x7FFFFFFF times and never returns.
  (void)ObjectFile::GetModuleSpecifications(FileSpec(), DataSP, 0,
                                            DataSP->GetByteSize());
}

// A Mach-O whose MH_DYLIB_IN_CACHE flag is set but which has no __LINKEDIT
// segment.
TEST_F(ObjectFileMachOTest, ParseSymtabSharedCacheMissingLinkedit) {
  const char *yamldata = R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x01000007
  cpusubtype:      0x00000003
  filetype:        0x00000006
  ncmds:           2
  sizeofcmds:      96
  flags:           0x80000000
  reserved:        0x00000000
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __TEXT
    vmaddr:          0
    vmsize:          4096
    fileoff:         0
    filesize:        0
    maxprot:         7
    initprot:        5
    nsects:          0
    flags:           0
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          0
    nsyms:           0
    stroff:          0
    strsize:         0
...
)";

  llvm::Expected<TestFile> file = TestFile::fromYaml(yamldata);
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  lldb::ModuleSP module = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *OF = module->GetObjectFile();
  ASSERT_TRUE(llvm::isa<ObjectFileMachO>(OF));

  // Simply no crashing is the regression check.
  Symtab symtab(OF);
  OF->ParseSymtab(symtab);
}

// An LC_SYMTAB whose nsyms claims far more symbols than the file could
// possibly hold.
TEST_F(ObjectFileMachOTest, ParseSymtabHugeSymbolCountIsBounded) {
  const char *yamldata = R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x01000007
  cpusubtype:      0x00000003
  filetype:        0x00000001
  ncmds:           2
  sizeofcmds:      96
  flags:           0x00000000
  reserved:        0x00000000
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __TEXT
    vmaddr:          0
    vmsize:          4096
    fileoff:         0
    filesize:        0
    maxprot:         7
    initprot:        5
    nsects:          0
    flags:           0
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          0
    nsyms:           0x80000000
    stroff:          0
    strsize:         16
...
)";

  llvm::Expected<TestFile> file = TestFile::fromYaml(yamldata);
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  lldb::ModuleSP module = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *OF = module->GetObjectFile();
  ASSERT_TRUE(llvm::isa<ObjectFileMachO>(OF));

  Symtab symtab(OF);
  OF->ParseSymtab(symtab);
}

namespace {
// Gives the tests access to the protected corefile image list parser.
class CorefileObjectFileMachO : public ObjectFileMachO {
public:
  using ObjectFileMachO::GetCorefileAllImageInfos;
  using ObjectFileMachO::ObjectFileMachO;
};

void PutU32(std::vector<uint8_t> &buf, uint32_t value) {
  for (unsigned i = 0; i < sizeof(value); ++i)
    buf.push_back(static_cast<uint8_t>(value >> (8 * i)));
}

void PutU64(std::vector<uint8_t> &buf, uint64_t value) {
  for (unsigned i = 0; i < sizeof(value); ++i)
    buf.push_back(static_cast<uint8_t>(value >> (8 * i)));
}

void PutBytes(std::vector<uint8_t> &buf, llvm::StringRef bytes) {
  buf.insert(buf.end(), bytes.begin(), bytes.end());
}

void PutOwner(std::vector<uint8_t> &buf, llvm::StringRef owner) {
  char data_owner[16] = {};
  memcpy(data_owner, owner.data(), std::min<size_t>(owner.size(), 16));
  buf.insert(buf.end(), data_owner, data_owner + sizeof(data_owner));
}

constexpr uint64_t kHeaderSize = sizeof(llvm::MachO::mach_header_64);
constexpr uint64_t kNoteSize = sizeof(llvm::MachO::note_command);

// Starts a little-endian arm64 MH_CORE file.
std::vector<uint8_t> MakeCoreHeader(uint32_t ncmds, uint32_t sizeofcmds) {
  std::vector<uint8_t> buf;
  PutU32(buf, llvm::MachO::MH_MAGIC_64);
  PutU32(buf, llvm::MachO::CPU_TYPE_ARM64);
  PutU32(buf, llvm::MachO::CPU_SUBTYPE_ARM64_ALL);
  PutU32(buf, llvm::MachO::MH_CORE);
  PutU32(buf, ncmds);
  PutU32(buf, sizeofcmds);
  PutU32(buf, 0); // flags
  PutU32(buf, 0); // reserved
  return buf;
}

void PutNote(std::vector<uint8_t> &buf, llvm::StringRef owner,
             uint64_t payload_offset, uint64_t payload_size) {
  PutU32(buf, llvm::MachO::LC_NOTE);
  PutU32(buf, kNoteSize);
  PutOwner(buf, owner);
  PutU64(buf, payload_offset);
  PutU64(buf, payload_size);
}

// A corefile with a single LC_NOTE whose payload follows the load command.
std::vector<uint8_t> MakeCoreWithNote(llvm::StringRef owner,
                                      llvm::ArrayRef<uint8_t> payload,
                                      uint64_t payload_size) {
  std::vector<uint8_t> buf = MakeCoreHeader(1, kNoteSize);
  PutNote(buf, owner, kHeaderSize + kNoteSize, payload_size);
  buf.insert(buf.end(), payload.begin(), payload.end());
  return buf;
}

std::vector<uint8_t> MakeCoreWithNote(llvm::StringRef owner,
                                      llvm::ArrayRef<uint8_t> payload) {
  return MakeCoreWithNote(owner, payload, payload.size());
}

// The file's bytes live in a heap buffer of exactly the file's size, so a
// read past the end of the file is a read past the end of the allocation.
lldb::DataExtractorSP MakeExtractor(llvm::ArrayRef<uint8_t> bytes) {
  return std::make_shared<lldb_private::DataExtractor>(
      std::make_shared<DataBufferHeap>(bytes.data(), bytes.size()));
}

ObjectFileMachO *GetMachOObjectFile(lldb::ModuleSP &module,
                                    llvm::ArrayRef<uint8_t> bytes) {
  module = std::make_shared<Module>(
      ModuleSpec(FileSpec(), UUID(), MakeExtractor(bytes)));
  return llvm::dyn_cast_or_null<ObjectFileMachO>(module->GetObjectFile());
}

std::shared_ptr<CorefileObjectFileMachO>
GetCorefileObjectFile(lldb::ModuleSP &module, llvm::ArrayRef<uint8_t> bytes) {
  lldb::DataExtractorSP extractor_sp = MakeExtractor(bytes);
  module =
      std::make_shared<Module>(ModuleSpec(FileSpec(), UUID(), extractor_sp));
  auto objfile_sp = std::make_shared<CorefileObjectFileMachO>(
      module, extractor_sp, 0, nullptr, 0, bytes.size());
  if (!objfile_sp->ParseHeader())
    return nullptr;
  return objfile_sp;
}

// struct all_image_infos_header followed by one struct image_entry.
std::vector<uint8_t> MakeAllImageInfosPayload(uint64_t payload_offset,
                                              uint64_t filepath_offset,
                                              uint64_t seg_addrs_offset,
                                              uint32_t segment_count) {
  std::vector<uint8_t> payload;
  PutU32(payload, 1);                    // version
  PutU32(payload, 1);                    // imgcount
  PutU64(payload, payload_offset + 24);  // entries_fileoff
  PutU32(payload, 48);                   // entries_size
  PutU32(payload, 0);                    // unused
  PutU64(payload, filepath_offset);      // filepath_offset
  PutBytes(payload, "0123456789abcdef"); // uuid
  PutU64(payload, 0x100000000);          // load_address
  PutU64(payload, seg_addrs_offset);     // seg_addrs_offset
  PutU32(payload, segment_count);        // segment_count
  PutU32(payload, 1);                    // executing
  return payload;
}
} // namespace

// The well-formed LC_NOTE payloads the tests below truncate.
TEST_F(ObjectFileMachOTest, CorefileLCNotesWellFormed) {
  const uint64_t payload_start = kHeaderSize + 4 * kNoteSize;
  std::vector<uint8_t> payload;

  const uint64_t addrable_offset = payload_start + payload.size();
  PutU32(payload, 4);  // version
  PutU32(payload, 39); // lo_addr_bits
  PutU32(payload, 55); // hi_addr_bits
  const uint64_t addrable_size =
      payload_start + payload.size() - addrable_offset;

  const uint64_t kernver_offset = payload_start + payload.size();
  PutU32(payload, 1); // version
  PutBytes(payload, llvm::StringRef("Darwin Kernel", 14));
  const uint64_t kernver_size = payload_start + payload.size() - kernver_offset;

  const uint64_t load_binary_offset = payload_start + payload.size();
  PutU32(payload, 1); // version
  PutBytes(payload, "fedcba9876543210");
  PutU64(payload, 0x200000000); // load_address
  PutU64(payload, 0x1000);      // slide
  PutBytes(payload, llvm::StringRef("/usr/lib/dyld", 14));
  const uint64_t load_binary_size =
      payload_start + payload.size() - load_binary_offset;

  const uint64_t infos_offset = payload_start + payload.size();
  const uint64_t filepath_offset = infos_offset + 72;
  const uint64_t seg_addrs_offset = filepath_offset + 8;
  std::vector<uint8_t> infos = MakeAllImageInfosPayload(
      infos_offset, filepath_offset, seg_addrs_offset, 1);
  PutBytes(infos, llvm::StringRef("/bin/a\0", 8));
  PutBytes(infos, llvm::StringRef("__TEXT\0\0\0\0\0\0\0\0\0\0", 16));
  PutU64(infos, 0x100000000); // vmaddr
  PutU64(infos, 0);           // unused
  payload.insert(payload.end(), infos.begin(), infos.end());

  std::vector<uint8_t> core = MakeCoreHeader(4, 4 * kNoteSize);
  PutNote(core, "addrable bits", addrable_offset, addrable_size);
  PutNote(core, "kern ver str", kernver_offset, kernver_size);
  PutNote(core, "load binary", load_binary_offset, load_binary_size);
  PutNote(core, "all image infos", infos_offset, infos.size());
  core.insert(core.end(), payload.begin(), payload.end());

  lldb::ModuleSP module;
  auto objfile = GetCorefileObjectFile(module, core);
  ASSERT_TRUE(objfile);

  AddressableBits bits = objfile->GetAddressableBits();
  EXPECT_EQ(bits.GetLowmemAddressableBits(), 39u);
  EXPECT_EQ(bits.GetHighmemAddressableBits(), 55u);
  EXPECT_EQ(objfile->GetIdentifierString(), std::string("Darwin Kernel", 14));

  auto image_infos = objfile->GetCorefileAllImageInfos();
  ASSERT_EQ(image_infos.all_image_infos.size(), 2u);
  const auto &image = image_infos.all_image_infos[0];
  EXPECT_EQ(image.filename, "/bin/a");
  EXPECT_EQ(image.load_address, 0x100000000u);
  ASSERT_EQ(image.segment_load_addresses.size(), 1u);
  EXPECT_EQ(std::get<0>(image.segment_load_addresses[0]), "__TEXT");
  EXPECT_EQ(std::get<1>(image.segment_load_addresses[0]), 0x100000000u);
  const auto &binary = image_infos.all_image_infos[1];
  EXPECT_EQ(binary.filename, "/usr/lib/dyld");
  EXPECT_EQ(binary.load_address, 0x200000000u);
  EXPECT_EQ(binary.slide, 0x1000u);
}

// An LC_NOTE load command that ends right after its data_owner field.
TEST_F(ObjectFileMachOTest, LCNoteTruncatedAfterDataOwner) {
  std::vector<uint8_t> core = MakeCoreHeader(1, 24);
  PutU32(core, llvm::MachO::LC_NOTE);
  PutU32(core, kNoteSize);
  PutOwner(core, "kern ver str");

  lldb::ModuleSP module;
  ObjectFileMachO *objfile = GetMachOObjectFile(module, core);
  ASSERT_TRUE(objfile);
  EXPECT_TRUE(objfile->FindLC_NOTEByName("kern ver str").empty());
  EXPECT_EQ(objfile->GetIdentifierString(), "");
}

// A version 3 "addrable bits" payload that ends after its version field.
TEST_F(ObjectFileMachOTest, AddressableBitsV3TruncatedPayload) {
  std::vector<uint8_t> payload;
  PutU32(payload, 3); // version
  std::vector<uint8_t> core = MakeCoreWithNote("addrable bits", payload);

  lldb::ModuleSP module;
  ObjectFileMachO *objfile = GetMachOObjectFile(module, core);
  ASSERT_TRUE(objfile);
  AddressableBits bits = objfile->GetAddressableBits();
  EXPECT_EQ(bits.GetLowmemAddressableBits(), 0u);
  EXPECT_EQ(bits.GetHighmemAddressableBits(), 0u);
}

// A version 4 "addrable bits" payload that ends before hi_addr_bits.
TEST_F(ObjectFileMachOTest, AddressableBitsV4TruncatedPayload) {
  std::vector<uint8_t> payload;
  PutU32(payload, 4);  // version
  PutU32(payload, 39); // lo_addr_bits
  std::vector<uint8_t> core = MakeCoreWithNote("addrable bits", payload);

  lldb::ModuleSP module;
  ObjectFileMachO *objfile = GetMachOObjectFile(module, core);
  ASSERT_TRUE(objfile);
  AddressableBits bits = objfile->GetAddressableBits();
  EXPECT_EQ(bits.GetLowmemAddressableBits(), 0u);
  EXPECT_EQ(bits.GetHighmemAddressableBits(), 0u);
}

// A "kern ver str" payload_size smaller than its version field.
TEST_F(ObjectFileMachOTest, KernVerStrPayloadSizeTooSmall) {
  std::vector<uint8_t> payload;
  PutU32(payload, 1); // version
  PutBytes(payload, llvm::StringRef("xnu\0", 4));
  std::vector<uint8_t> core =
      MakeCoreWithNote("kern ver str", payload, /*payload_size=*/0);

  lldb::ModuleSP module;
  ObjectFileMachO *objfile = GetMachOObjectFile(module, core);
  ASSERT_TRUE(objfile);
  EXPECT_LE(objfile->GetIdentifierString().size(), core.size());
}

// An "all image infos" entries_fileoff past the end of the file.
TEST_F(ObjectFileMachOTest, AllImageInfosEntriesPastEndOfFile) {
  std::vector<uint8_t> payload;
  PutU32(payload, 1);       // version
  PutU32(payload, 1);       // imgcount
  PutU64(payload, 0x10000); // entries_fileoff
  PutU32(payload, 48);      // entries_size
  PutU32(payload, 0);       // unused
  std::vector<uint8_t> core = MakeCoreWithNote("all image infos", payload);

  lldb::ModuleSP module;
  auto objfile = GetCorefileObjectFile(module, core);
  ASSERT_TRUE(objfile);
  EXPECT_TRUE(objfile->GetCorefileAllImageInfos().all_image_infos.empty());
}

// An "all image infos" image_entry whose filepath_offset is past the end of
// the file.
TEST_F(ObjectFileMachOTest, AllImageInfosFilePathPastEndOfFile) {
  const uint64_t payload_offset = kHeaderSize + kNoteSize;
  std::vector<uint8_t> payload = MakeAllImageInfosPayload(
      payload_offset, /*filepath_offset=*/0x10000, /*seg_addrs_offset=*/0,
      /*segment_count=*/0);
  std::vector<uint8_t> core = MakeCoreWithNote("all image infos", payload);

  lldb::ModuleSP module;
  auto objfile = GetCorefileObjectFile(module, core);
  ASSERT_TRUE(objfile);
  auto image_infos = objfile->GetCorefileAllImageInfos();
  ASSERT_EQ(image_infos.all_image_infos.size(), 1u);
  EXPECT_EQ(image_infos.all_image_infos[0].filename, "");
  EXPECT_EQ(image_infos.all_image_infos[0].load_address, 0x100000000u);
}

// An "all image infos" image_entry whose segment_count is far larger than
// the file could hold, with seg_addrs_offset past the end of the file.
TEST_F(ObjectFileMachOTest, AllImageInfosSegmentsPastEndOfFile) {
  const uint64_t payload_offset = kHeaderSize + kNoteSize;
  const uint64_t filepath_offset = payload_offset + 72;
  std::vector<uint8_t> payload = MakeAllImageInfosPayload(
      payload_offset, filepath_offset, /*seg_addrs_offset=*/0x10000,
      /*segment_count=*/UINT32_MAX);
  PutBytes(payload, llvm::StringRef("/bin/a\0", 8));
  std::vector<uint8_t> core = MakeCoreWithNote("all image infos", payload);

  lldb::ModuleSP module;
  auto objfile = GetCorefileObjectFile(module, core);
  ASSERT_TRUE(objfile);
  auto image_infos = objfile->GetCorefileAllImageInfos();
  ASSERT_EQ(image_infos.all_image_infos.size(), 1u);
  EXPECT_EQ(image_infos.all_image_infos[0].filename, "/bin/a");
  EXPECT_TRUE(image_infos.all_image_infos[0].segment_load_addresses.empty());
}

// A "load binary" payload that ends after its version field.
TEST_F(ObjectFileMachOTest, LoadBinaryTruncatedPayload) {
  std::vector<uint8_t> payload;
  PutU32(payload, 1); // version
  std::vector<uint8_t> core = MakeCoreWithNote("load binary", payload);

  lldb::ModuleSP module;
  auto objfile = GetCorefileObjectFile(module, core);
  ASSERT_TRUE(objfile);
  EXPECT_TRUE(objfile->GetCorefileAllImageInfos().all_image_infos.empty());
}

// A "load binary" payload whose name has no terminator before the end of the
// file.
TEST_F(ObjectFileMachOTest, LoadBinaryUnterminatedFilename) {
  std::vector<uint8_t> payload;
  PutU32(payload, 1); // version
  PutBytes(payload, "fedcba9876543210");
  PutU64(payload, 0x200000000); // load_address
  PutU64(payload, 0x1000);      // slide
  PutBytes(payload, "/usr/lib/dyld");
  std::vector<uint8_t> core = MakeCoreWithNote("load binary", payload);

  lldb::ModuleSP module;
  auto objfile = GetCorefileObjectFile(module, core);
  ASSERT_TRUE(objfile);
  auto image_infos = objfile->GetCorefileAllImageInfos();
  ASSERT_EQ(image_infos.all_image_infos.size(), 1u);
  EXPECT_EQ(image_infos.all_image_infos[0].filename, "");
  EXPECT_EQ(image_infos.all_image_infos[0].load_address, 0x200000000u);
}
