//===-- MemoryModuleSymtabCacheTest.cpp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/ObjectFile/Mach-O/ObjectFileMachO.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Target/Process.h"
#include "lldb/Target/Target.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

using namespace lldb_private;
using namespace lldb;

namespace {

// An arm64 executable linked at 0x100000000, with four symbols, three of them
// in __text.  __TEXT's and __LINKEDIT's addresses are their file offsets plus
// the same amount, so the file's bytes are the image's memory as it is loaded
// there.  It has no indirect symbols, so ObjectFileMachO reads each name out
// of memory on its own instead of reading the string table in one block, and
// a test can make some names unreadable and not others.
constexpr addr_t kImageAddress = 0x100000000;
constexpr llvm::StringLiteral kImageYAML = R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x2
  ncmds:           5
  sizeofcmds:      352
  flags:           0x200085
  reserved:        0x0
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         152
    segname:         __TEXT
    vmaddr:          0x100000000
    vmsize:          0x4000
    fileoff:         0
    filesize:        0x4000
    maxprot:         5
    initprot:        5
    nsects:          1
    flags:           0
    Sections:
      - sectname:        __text
        segname:         __TEXT
        addr:            0x100003F00
        size:            32
        offset:          0x3F00
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x80000400
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         C0035FD6C0035FD6C0035FD6C0035FD6C0035FD6C0035FD6C0035FD6C0035FD6
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __LINKEDIT
    vmaddr:          0x100004000
    vmsize:          0x4000
    fileoff:         0x4000
    filesize:        104
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          16384
    nsyms:           4
    stroff:          16448
    strsize:         40
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       0
    iextdefsym:      0
    nextdefsym:      4
    iundefsym:       4
    nundefsym:       0
    tocoff:          0
    ntoc:            0
    modtaboff:       0
    nmodtab:         0
    extrefsymoff:    0
    nextrefsyms:     0
    indirectsymoff:  0
    nindirectsyms:   0
    extreloff:       0
    nextrel:         0
    locreloff:       0
    nlocrel:         0
  - cmd:             LC_UUID
    cmdsize:         24
    uuid:            5A4D1C4E-0B49-3E7C-9E36-2C7AD2E1B3F0
LinkEditData:
  NameList:
    - n_strx:          2
      n_type:          0xF
      n_sect:          1
      n_desc:          16
      n_value:         0x100000000
    - n_strx:          22
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         0x100003F00
    - n_strx:          28
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         0x100003F08
    - n_strx:          33
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         0x100003F10
  StringTable:
    - ' '
    - __mh_execute_header
    - _main
    - _foo
    - _bar
    - ''
    - ''
...
)";

// An x86-64 ELF executable linked at kImageAddress, whose file is laid out
// the way it is loaded.  Its section headers are at the end, past what is read
// with its header, so as for a module in memory without them, ObjectFileELF
// finds the dynamic symbol table through PT_DYNAMIC: DT_SYMTAB, DT_STRTAB, and
// DT_GNU_HASH for the number of symbols.
//
// .gnu.hash comes last, at 0x500.  Its hash chain ends at the third hash
// value, at 0x500 + 16 + 8 + 4 + 2 * 4 (after the header, the Bloom filter
// word and the one bucket); if that can't be read, it counts one symbol fewer
// than there are.
constexpr llvm::StringLiteral kELFImageYAML = R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x100000400
ProgramHeaders:
  - Type:            PT_LOAD
    Flags:           [ PF_X, PF_R ]
    VAddr:           0x100000000
    Offset:          0x0
    Align:           0x1000
    FirstSec:        .note.gnu.build-id
    LastSec:         .gnu.hash
  - Type:            PT_DYNAMIC
    Flags:           [ PF_R ]
    VAddr:           0x100000300
    FirstSec:        .dynamic
    LastSec:         .dynamic
  - Type:            PT_NOTE
    Flags:           [ PF_R ]
    VAddr:           0x100000100
    FirstSec:        .note.gnu.build-id
    LastSec:         .note.gnu.build-id
Sections:
  - Name:            .note.gnu.build-id
    Type:            SHT_NOTE
    Flags:           [ SHF_ALLOC ]
    Address:         0x100000100
    Offset:          0x100
    AddressAlign:    0x4
    Notes:
      - Name:            GNU
        Desc:            5D2A6E0F1C8B4A3E9F7D2B6C1A0E8F44
        Type:            NT_GNU_BUILD_ID
  - Name:            .dynsym
    Type:            SHT_DYNSYM
    Flags:           [ SHF_ALLOC ]
    Address:         0x100000200
    Offset:          0x200
    AddressAlign:    0x8
    Link:            .dynstr
  - Name:            .dynstr
    Type:            SHT_STRTAB
    Flags:           [ SHF_ALLOC ]
    Address:         0x100000280
    Offset:          0x280
    AddressAlign:    0x1
  - Name:            .dynamic
    Type:            SHT_DYNAMIC
    Flags:           [ SHF_ALLOC ]
    Address:         0x100000300
    Offset:          0x300
    AddressAlign:    0x8
    Link:            .dynstr
    Entries:
      # DT_HASH is read first, but it is past the end of the image, so it can't
      # be read. The symbol table is still complete: DT_GNU_HASH has the count.
      - Tag:             DT_HASH
        Value:           0x100000f00
      - Tag:             DT_GNU_HASH
        Value:           0x100000500
      - Tag:             DT_SYMTAB
        Value:           0x100000200
      - Tag:             DT_STRTAB
        Value:           0x100000280
      - Tag:             DT_STRSZ
        Value:           0x80
      - Tag:             DT_SYMENT
        Value:           0x18
      - Tag:             DT_NULL
        Value:           0x0
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x100000400
    Offset:          0x400
    AddressAlign:    0x10
    Size:            0x40
  - Name:            .gnu.hash
    Type:            SHT_GNU_HASH
    Flags:           [ SHF_ALLOC ]
    Address:         0x100000500
    Offset:          0x500
    AddressAlign:    0x8
    Link:            .dynsym
    Header:
      SymNdx:          0x1
      Shift2:          0x0
    BloomFilter:     [ 0x0 ]
    HashBuckets:     [ 0x1 ]
    HashValues:      [ 0x10, 0x20, 0x31 ]
DynamicSymbols:
  - Name:            elf_function_a
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x100000400
    Size:            0x10
  - Name:            elf_function_b
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x100000410
    Size:            0x10
  - Name:            elf_function_c
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x100000420
    Size:            0x10
...
)";

/// A live process whose memory is the image, at kImageAddress.  It must be
/// live: Process::ReadModuleFromMemory() turns off symbol table caching for a
/// corefile's modules.
class ImageProcess : public Process {
public:
  ImageProcess(TargetSP target_sp, ListenerSP listener_sp,
               llvm::ArrayRef<uint8_t> image)
      : Process(target_sp, listener_sp), m_image(image) {}

  /// Make only the first \a size bytes of the image readable, or none of them
  /// for a size of 0, like memory that the process unmapped.
  void SetReadableSize(size_t size) {
    m_readable_size = size;
    // Process::ReadMemory() caches what it reads.
    m_memory_cache.Clear();
  }

  void SetImage(llvm::ArrayRef<uint8_t> image) {
    m_image = image;
    m_memory_cache.Clear();
  }

  bool CanDebug(TargetSP target, bool plugin_specified_by_name) override {
    return true;
  }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override {
    const addr_t addr = process_addr.GetValue();
    const size_t readable_size = std::min(m_image.size(), m_readable_size);
    if (addr < kImageAddress || addr - kImageAddress >= readable_size) {
      error = Status::FromErrorString("not mapped");
      return 0;
    }
    const size_t offset = addr - kImageAddress;
    const size_t num_bytes = std::min(size, readable_size - offset);
    std::memcpy(buf, m_image.data() + offset, num_bytes);
    return num_bytes;
  }
  bool DoUpdateThreadList(ThreadList &old_thread_list,
                          ThreadList &new_thread_list) override {
    return false;
  }
  llvm::StringRef GetPluginName() override { return "image"; }

private:
  llvm::ArrayRef<uint8_t> m_image;
  size_t m_readable_size = std::numeric_limits<size_t>::max();
};

class MemoryModuleSymtabCacheTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo, PlatformMacOSX, ObjectFileMachO,
                ObjectFileELF>
      subsystems;

protected:
  void SetUp() override {
    llvm::Expected<TestFile> file = TestFile::fromYaml(kImageYAML);
    ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
    // The image's memory covers both segments, past the end of the file.
    DataExtractorSP extractor_sp = file->moduleSpec().GetExtractor();
    ASSERT_TRUE(extractor_sp);
    m_image.assign(extractor_sp->GetDataStart(), extractor_sp->GetDataEnd());
    m_image.resize(0x8000, 0);

    llvm::SmallString<128> cache_dir;
    ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory(
        "lldb-memory-module-symtab-cache", cache_dir));
    m_cache_dir = std::string(cache_dir);
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    m_saved_cache_path = properties.GetLLDBIndexCachePath();
    m_saved_memory_module_symtab =
        properties.GetLLDBIndexCacheTypeMemoryModuleSymtab();
    properties.SetLLDBIndexCachePath(FileSpec(m_cache_dir));
    // Memory modules' symbol tables are cached by default.
    ASSERT_TRUE(properties.GetLLDBIndexCacheTypeMemoryModuleSymtab());

    ArchSpec arch("arm64-apple-macosx");
    Platform::SetHostPlatform(
        PlatformRemoteMacOSX::CreateInstance(true, &arch));
    m_debugger_sp = Debugger::CreateInstance();
    ASSERT_TRUE(m_debugger_sp);
    PlatformSP platform_sp;
    m_debugger_sp->GetTargetList().CreateTarget(
        *m_debugger_sp, "", arch, eLoadDependentsNo, platform_sp, m_target_sp);
    ASSERT_TRUE(m_target_sp);
    m_process_sp = std::make_shared<ImageProcess>(
        m_target_sp, Listener::MakeListener("image"), m_image);
    struct TargetHack : public Target {
      void SetProcess(ProcessSP process) { m_process_sp = process; }
    };
    static_cast<TargetHack *>(m_target_sp.get())->SetProcess(m_process_sp);
  }

  void TearDown() override {
    // Release every module before removing the cache directory, including the
    // last memory module, which isn't in the target.
    m_module_sp.reset();
    m_process_sp.reset();
    m_target_sp.reset();
    if (m_debugger_sp)
      Debugger::Destroy(m_debugger_sp);
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    properties.SetLLDBIndexCachePath(m_saved_cache_path);
    SetMemoryModuleSymtabCacheEnabled(m_saved_memory_module_symtab);
    if (!m_cache_dir.empty())
      llvm::sys::fs::remove_directories(m_cache_dir);
  }

  static void SetMemoryModuleSymtabCacheEnabled(bool enabled) {
    llvm::consumeError(
        ModuleList::GetGlobalModuleListProperties()
            .SetPropertyValue(nullptr, eVarSetOperationAssign,
                              "lldb-index-cache.type.memory-module-symtab",
                              enabled ? "true" : "false")
            .ToError());
  }

  void UseELFImage() {
    llvm::Expected<TestFile> file = TestFile::fromYaml(kELFImageYAML);
    ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
    DataExtractorSP extractor_sp = file->moduleSpec().GetExtractor();
    ASSERT_TRUE(extractor_sp);
    m_elf_image.assign(extractor_sp->GetDataStart(),
                       extractor_sp->GetDataEnd());
    GetImageProcess().SetImage(m_elf_image);
  }

  ImageProcess &GetImageProcess() {
    return *static_cast<ImageProcess *>(m_process_sp.get());
  }

  /// Read a new module out of the process's memory, starting with
  /// \a size_to_read bytes of it, and return its symbol table.
  Symtab *ReadSymtab(size_t size_to_read = 512) {
    llvm::Expected<ModuleSP> module_or_err = m_process_sp->ReadModuleFromMemory(
        FileSpec("a.out"), kImageAddress, size_to_read);
    if (!module_or_err) {
      ADD_FAILURE() << llvm::toString(module_or_err.takeError());
      return nullptr;
    }
    m_module_sp = *module_or_err;
    ObjectFile *objfile = m_module_sp->GetObjectFile();
    if (!objfile || !objfile->IsInMemory()) {
      ADD_FAILURE() << "the module isn't a memory module";
      return nullptr;
    }
    return objfile->GetSymtab();
  }

  std::vector<std::string> GetCacheFiles(llvm::StringRef kind) {
    std::vector<std::string> paths;
    std::error_code ec;
    for (llvm::sys::fs::directory_iterator it(m_cache_dir, ec), end;
         !ec && it != end; it.increment(ec))
      if (llvm::sys::path::filename(it->path()).contains(kind))
        paths.push_back(it->path());
    return paths;
  }

  std::vector<uint8_t> m_image;
  std::vector<uint8_t> m_elf_image;
  std::string m_cache_dir;
  FileSpec m_saved_cache_path;
  bool m_saved_memory_module_symtab = true;
  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
  ProcessSP m_process_sp;
  ModuleSP m_module_sp;
};

} // namespace

// A memory module whose __LINKEDIT segment can't be read has no symbols.  Its
// symbol table must not be cached: a later session that can read the segment
// uses the same cache key, and would find no symbols.
TEST_F(MemoryModuleSymtabCacheTest, NothingIsCachedWithoutReadableSymbols) {
  GetImageProcess().SetReadableSize(0x4000);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_EQ(symtab->GetNumSymbols(), 0u);
  EXPECT_TRUE(symtab->IsIncomplete());
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());

  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateParsedFromObjectFile);
  EXPECT_GE(symtab->GetNumSymbols(), 4u);
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
}

// A memory module's symbol table that was only partly read, here without the
// last symbols' names, isn't cached, and the reason is logged.  A cached copy
// would stand in for all of the symbols in later sessions.
TEST_F(MemoryModuleSymtabCacheTest, IncompleteSymbolTableIsNotCached) {
  SubsystemRAII<LLDBLogChannel> log_channel;
  std::string log_text;
  ASSERT_THAT_ERROR(
      Log::EnableLogChannel(std::make_shared<CallbackLogHandler>(
                                [](const char *message, void *baton) {
                                  *static_cast<std::string *>(baton) += message;
                                },
                                &log_text),
                            0, "lldb", {"symbol"}),
      llvm::Succeeded());
  llvm::scope_exit disable_log(
      [] { llvm::consumeError(Log::DisableLogChannel("lldb", {"symbol"})); });
  auto find = [](Symtab &symtab, const char *name) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString(name), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };

  // The string table is at 0x4040, and "_foo" is at offset 28 in it, after
  // "_main": __mh_execute_header and _main can be read, _foo and _bar can't.
  GetImageProcess().SetReadableSize(0x4040 + 28);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_TRUE(symtab->IsIncomplete());
  EXPECT_NE(find(*symtab, "main"), nullptr);
  EXPECT_EQ(find(*symtab, "foo"), nullptr);
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
  EXPECT_TRUE(llvm::StringRef(log_text).contains(
      "not saving the symbol table of a.out to the index cache, the object "
      "file couldn't read all of it"))
      << log_text;

  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_NE(find(*symtab, "foo"), nullptr);
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
}

// Without section headers, ObjectFileELF reads a memory module's dynamic
// symbol table through PT_DYNAMIC. If part of DT_GNU_HASH can't be read, it
// marks the symbol table incomplete, so it isn't cached.
TEST_F(MemoryModuleSymtabCacheTest, IncompleteELFSymbolTableIsNotCached) {
  UseELFImage();
  auto count_functions = [](Symtab &symtab) {
    int count = 0;
    for (const char *name :
         {"elf_function_a", "elf_function_b", "elf_function_c"})
      if (symtab.FindFirstSymbolWithNameAndType(
              ConstString(name), eSymbolTypeAny, Symtab::eDebugAny,
              Symtab::eVisibilityAny))
        ++count;
    return count;
  };
  struct Case {
    const char *what;
    size_t readable_size;
    int num_functions;
  };
  const Case cases[] = {
      {"the end of the DT_GNU_HASH chain", 0x500 + 16 + 8 + 4 + 2 * 4, 2},
      {"all of DT_GNU_HASH", 0x500, 0},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.what);
    GetImageProcess().SetReadableSize(c.readable_size);
    Symtab *symtab = ReadSymtab();
    ASSERT_TRUE(symtab);
    EXPECT_TRUE(symtab->IsIncomplete());
    EXPECT_EQ(count_functions(*symtab), c.num_functions);
    EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
  }

  // Now only DT_HASH, past the end of the image, can't be read, and
  // DT_GNU_HASH gives the count, so the symbol table is complete.
  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_EQ(count_functions(*symtab), 3);
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
}

// A name that isn't terminated within the dynamic string table marks the
// symbol table incomplete too.  DT_STRSZ is patched here so that the table
// ends before the last name's terminator.
TEST_F(MemoryModuleSymtabCacheTest, ELFNameThatCantBeReadIsIncomplete) {
  UseELFImage();
  // DT_STRSZ is the fifth entry of .dynamic, which is at 0x300 in the image,
  // and is 0x80. The three names take 46 bytes with their terminators and the
  // empty name's.
  constexpr size_t kStrSzOffset = 0x300 + 4 * 16 + 8;
  ASSERT_EQ(llvm::support::endian::read64le(m_elf_image.data() + kStrSzOffset),
            0x80u);
  llvm::support::endian::write64le(m_elf_image.data() + kStrSzOffset, 45);
  GetImageProcess().SetImage(m_elf_image);

  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_TRUE(symtab->IsIncomplete());
  // Only the name that ends the table is lost, and yaml2obj picks the order
  // of the names, so count the ones that are found.
  int count = 0;
  for (const char *name :
       {"elf_function_a", "elf_function_b", "elf_function_c"})
    if (symtab->FindFirstSymbolWithNameAndType(
            ConstString(name), eSymbolTypeAny, Symtab::eDebugAny,
            Symtab::eVisibilityAny))
      ++count;
  EXPECT_EQ(count, 2);
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
}
