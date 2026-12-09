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
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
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

  /// A process that isn't alive, like one that exited or was detached from,
  /// can't read any memory.  Unlike after DestroyProcess(), the modules'
  /// ObjectFile::HasProcess() is still true.
  void SetAlive(bool alive) {
    m_alive = alive;
    m_memory_cache.Clear();
  }

  bool CanDebug(TargetSP target, bool plugin_specified_by_name) override {
    return true;
  }
  Status DoDestroy() override { return {}; }
  void RefreshStateAfterStop() override {}
  bool IsAlive() override {
    ++m_num_is_alive_calls;
    return m_alive;
  }
  int GetNumIsAliveCalls() const { return m_num_is_alive_calls; }
  size_t DoReadMemory(const ProcessAddress &process_addr, void *buf,
                      size_t size, Status &error) override {
    if (!m_alive) {
      error = Status::FromErrorString("the process is gone");
      return 0;
    }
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
  bool m_alive = true;
  int m_num_is_alive_calls = 0;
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
    m_saved_bloom_filter = properties.GetLLDBIndexCacheTypeBloomFilter();
    m_saved_memory_module_symtab =
        properties.GetLLDBIndexCacheTypeMemoryModuleSymtab();
    properties.SetLLDBIndexCachePath(FileSpec(m_cache_dir));
    properties.SetLLDBIndexCacheTypeBloomFilter(true);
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
    SetTargetProcess(m_process_sp);
  }

  void TearDown() override {
    // Release every module before removing the cache directory, including the
    // last memory module, which isn't in the target, so that their Bloom
    // filters unmap the files in it first.
    m_module_sp.reset();
    m_process_sp.reset();
    m_target_sp.reset();
    if (m_debugger_sp)
      Debugger::Destroy(m_debugger_sp);
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    properties.SetLLDBIndexCachePath(m_saved_cache_path);
    properties.SetLLDBIndexCacheTypeBloomFilter(m_saved_bloom_filter);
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

  void SetTargetProcess(ProcessSP process_sp) {
    struct TargetHack : public Target {
      void SetProcess(ProcessSP process) { m_process_sp = process; }
    };
    static_cast<TargetHack *>(m_target_sp.get())->SetProcess(process_sp);
  }

  /// Destroy the process.  The modules that it read refer to it weakly, so
  /// they outlive it, and their ObjectFile::HasProcess() becomes false.
  void DestroyProcess() {
    SetTargetProcess(nullptr);
    m_process_sp.reset();
  }

  /// Read a new module out of the process's memory, starting with
  /// \a size_to_read bytes of it, and return its symbol table.  With
  /// \a readable_size_after_module, only that much of the image can be read
  /// once the module exists, so only what the object file reads later fails.
  Symtab *
  ReadSymtab(size_t size_to_read = 512,
             std::optional<size_t> readable_size_after_module = std::nullopt) {
    llvm::Expected<ModuleSP> module_or_err = m_process_sp->ReadModuleFromMemory(
        FileSpec("a.out"), kImageAddress, size_to_read);
    if (!module_or_err) {
      ADD_FAILURE() << llvm::toString(module_or_err.takeError());
      return nullptr;
    }
    m_module_sp = *module_or_err;
    if (readable_size_after_module)
      GetImageProcess().SetReadableSize(*readable_size_after_module);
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

  /// Rewrite the symbol table cache file with what \a edit makes of its bytes.
  /// \a edit also gets the offset of the symbol table's header, which starts
  /// with "SYMB".  The string table comes before it, and none of the image's
  /// names contain "SYMB".
  void EditSymtabCacheFile(std::function<void(std::string &, size_t)> edit) {
    std::vector<std::string> paths = GetCacheFiles("-symtab-");
    ASSERT_EQ(paths.size(), 1u);
    auto buffer_or_err = llvm::MemoryBuffer::getFile(paths[0]);
    ASSERT_TRUE(buffer_or_err);
    std::string bytes = (*buffer_or_err)->getBuffer().str();
    buffer_or_err->reset();
    const size_t header_offset = bytes.find("SYMB");
    ASSERT_NE(header_offset, std::string::npos);
    edit(bytes, header_offset);
    std::error_code ec;
    llvm::raw_fd_ostream os(paths[0], ec);
    ASSERT_FALSE(ec);
    os << bytes;
  }

  static std::chrono::system_clock::time_point
  GetAccessTime(const std::string &path) {
    llvm::sys::fs::file_status status;
    if (llvm::sys::fs::status(path, status))
      return {};
    return std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        status.getLastAccessedTime());
  }

  /// Make \a path look last used \a age ago, keeping its modification time.
  static void SetAge(const std::string &path, std::chrono::seconds age) {
    llvm::sys::fs::file_status status;
    ASSERT_FALSE(llvm::sys::fs::status(path, status));
    ASSERT_FALSE(llvm::sys::fs::setLastAccessAndModificationTime(
        path, std::chrono::system_clock::now() - age,
        status.getLastModificationTime()));
  }

  /// Check that the next module loads its symbols straight away, from where
  /// \a state says, and saves both cache files again, and that the module
  /// after it defers loading them.
  void CheckNotDeferredThenDeferred(SymtabState state) {
    Symtab *symtab = ReadSymtab();
    ASSERT_TRUE(symtab);
    EXPECT_TRUE(symtab->AreSymbolsLoaded())
        << "loading the symbols should not have been deferred";
    EXPECT_TRUE(symtab->GetState() & state);
    EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
    EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
    EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);

    symtab = ReadSymtab();
    ASSERT_TRUE(symtab);
    EXPECT_FALSE(symtab->AreSymbolsLoaded())
        << "loading the symbols should have been deferred";
  }

  std::vector<uint8_t> m_image;
  std::vector<uint8_t> m_elf_image;
  std::string m_cache_dir;
  FileSpec m_saved_cache_path;
  bool m_saved_bloom_filter = true;
  bool m_saved_memory_module_symtab = true;
  DebuggerSP m_debugger_sp;
  TargetSP m_target_sp;
  ProcessSP m_process_sp;
  ModuleSP m_module_sp;
  size_t m_num_symbols = 0;
};

} // namespace

// When a memory module's symbol table is cached, loading its symbols is only
// deferred if they can be loaded from the cache file later, when the process
// might not be readable.  The cache file must be there, be usable, and have
// the symbols that the Bloom filter was built from.  If not, both files are
// rebuilt from the symbols that are read now.
TEST_F(MemoryModuleSymtabCacheTest, DeferralChecksTheSymtabCacheFile) {
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateParsedFromObjectFile);
  m_num_symbols = symtab->GetNumSymbols();
  EXPECT_GE(m_num_symbols, 4u);
  ASSERT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  ASSERT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());

  {
    SCOPED_TRACE("the symbol table cache file has another format version");
    EditSymtabCacheFile([](std::string &bytes, size_t header_offset) {
      bytes[header_offset + 4] ^= 0xff;
    });
    CheckNotDeferredThenDeferred(eSymtabStateParsedFromObjectFile);
  }
  {
    SCOPED_TRACE("the symbol table cache file ends in its header");
    EditSymtabCacheFile([](std::string &bytes, size_t header_offset) {
      bytes.resize(header_offset + 2);
    });
    CheckNotDeferredThenDeferred(eSymtabStateParsedFromObjectFile);
  }
  {
    // The file is usable but doesn't match the Bloom filter. Either could be
    // wrong, so both are removed, and the symbols are read out of memory and
    // cached again.
    SCOPED_TRACE("the symbol table cache file doesn't match the Bloom filter");
    EditSymtabCacheFile([](std::string &bytes, size_t header_offset) {
      // The flags come after the identifier and the version, in the host's
      // byte order.  Flip bit 1, kSymtabFlagHasSourceFiles.
      const size_t flags_offset = header_offset + 8;
      ASSERT_GE(bytes.size(), flags_offset + 4);
      uint32_t flags = 0;
      std::memcpy(&flags, bytes.data() + flags_offset, sizeof(flags));
      flags ^= 1u << 1;
      std::memcpy(bytes.data() + flags_offset, &flags, sizeof(flags));
    });
    CheckNotDeferredThenDeferred(eSymtabStateParsedFromObjectFile);
  }
  {
    SCOPED_TRACE("the symbol table cache file is gone");
    std::vector<std::string> paths = GetCacheFiles("-symtab-");
    ASSERT_EQ(paths.size(), 1u);
    ASSERT_FALSE(llvm::sys::fs::remove(paths[0]));
    CheckNotDeferredThenDeferred(eSymtabStateParsedFromObjectFile);
  }
}

// Reading a memory module's symbols out of the process is expensive, so a
// session that defers loading them marks the symbol table's cache file used
// along with the Bloom filter's, and pruning keeps both while sessions see the
// module. (A module read from a file doesn't, see
// TestModuleCacheBloomFilter.test_cache_files_are_marked_used.)
TEST_F(MemoryModuleSymtabCacheTest, DeferralMarksTheSymtabCacheFileUsed) {
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  std::vector<std::string> paths = GetCacheFiles("-symtab-");
  ASSERT_EQ(paths.size(), 1u);
  std::vector<std::string> filter_paths = GetCacheFiles("-bloomfilter-");
  ASSERT_EQ(filter_paths.size(), 1u);
  paths.push_back(filter_paths[0]);

  // Unused for 30 days, which pruning would remove.
  for (const std::string &path : paths)
    SetAge(path, std::chrono::hours(30 * 24));
  const auto before = std::chrono::system_clock::now();
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded())
      << "loading the symbols should have been deferred";
  for (const std::string &path : paths)
    EXPECT_GE(GetAccessTime(path), before - std::chrono::seconds(2)) << path;
}

// A memory module whose __LINKEDIT segment can't be read has no symbols.  Its
// symbol table and Bloom filter must not be cached: a later session that can
// read the segment uses the same cache keys, and would find no symbols.
TEST_F(MemoryModuleSymtabCacheTest, NothingIsCachedWithoutReadableSymbols) {
  GetImageProcess().SetReadableSize(0x4000);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(symtab->GetNumSymbols(), 0u);
  EXPECT_TRUE(symtab->IsIncomplete());
  // Building the name indexes would save a filter.
  symtab->PreloadSymbols();
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
  EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());

  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateParsedFromObjectFile);
  EXPECT_GE(symtab->GetNumSymbols(), 4u);
  symtab->PreloadSymbols();
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
}

// A memory module has a Bloom filter even if its symbol table isn't cached.
// The next module defers loading its symbols, and reads them out of memory
// when a lookup needs them.
TEST_F(MemoryModuleSymtabCacheTest, DeferralWithoutSymtabCache) {
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  m_num_symbols = symtab->GetNumSymbols();
  EXPECT_GE(m_num_symbols, 4u);
  // Building the name indexes saves the filter.
  symtab->PreloadSymbols();
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
  ASSERT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded())
      << "loading the symbols should have been deferred";
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateParsedFromObjectFile);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  // The filter matches the symbols, so it is kept, and the symbol table still
  // isn't cached.
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
}

// When a memory module's symbol table is cached, a deferred load reads all of
// the symbols from the cache file, so it works after the process can't be
// read any more, and neither file is removed.
TEST_F(MemoryModuleSymtabCacheTest,
       DeferredLoadFromTheSymtabCacheAfterTheProcessIsGone) {
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  ASSERT_GE(m_num_symbols, 4u);
  const std::vector<std::string> symtab_files = GetCacheFiles("-symtab-");
  const std::vector<std::string> filter_files = GetCacheFiles("-bloomfilter-");
  ASSERT_EQ(symtab_files.size(), 1u);
  ASSERT_EQ(filter_files.size(), 1u);

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  GetImageProcess().SetAlive(false);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_FALSE(symtab->GetState() & eSymtabStateParsedFromObjectFile);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_EQ(GetCacheFiles("-symtab-"), symtab_files);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-"), filter_files);
}

// A symbol table cache file that exists but can't be read, which might not
// stay that way, isn't a reason to remove it, or the Bloom filter that was
// built from the same symbols.  Loading isn't deferred: the symbols are read
// out of the process now, and the next module defers again once the cache
// file can be read.
TEST_F(MemoryModuleSymtabCacheTest, UnreadableSymtabCacheFileKeepsBothFiles) {
#ifdef _WIN32
  GTEST_SKIP() << "removing read permission doesn't work on Windows";
#else
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  ASSERT_GE(m_num_symbols, 4u);
  const std::vector<std::string> symtab_files = GetCacheFiles("-symtab-");
  const std::vector<std::string> filter_files = GetCacheFiles("-bloomfilter-");
  ASSERT_EQ(symtab_files.size(), 1u);
  ASSERT_EQ(filter_files.size(), 1u);
  auto read_file = [](const std::string &path) {
    auto buffer_or_err = llvm::MemoryBuffer::getFile(path);
    return buffer_or_err ? (*buffer_or_err)->getBuffer().str() : std::string();
  };
  const std::string filter_bytes = read_file(filter_files[0]);
  ASSERT_FALSE(filter_bytes.empty());
  // A filter that was removed and made again would have the same bytes, but a
  // newer modification time.
  const auto filter_time =
      std::chrono::system_clock::now() - std::chrono::hours(1);
  {
    llvm::sys::fs::file_status filter_status;
    ASSERT_FALSE(llvm::sys::fs::status(filter_files[0], filter_status));
    ASSERT_FALSE(llvm::sys::fs::setLastAccessAndModificationTime(
        filter_files[0], filter_status.getLastAccessedTime(), filter_time));
  }
  auto get_modification_time = [](const std::string &path) {
    llvm::sys::fs::file_status status;
    if (llvm::sys::fs::status(path, status))
      return llvm::sys::TimePoint<>();
    return status.getLastModificationTime();
  };
  const llvm::sys::TimePoint<> filter_modification_time =
      get_modification_time(filter_files[0]);

  llvm::sys::fs::file_status status;
  ASSERT_FALSE(llvm::sys::fs::status(symtab_files[0], status));
  const llvm::sys::fs::perms original_permissions = status.permissions();
  ASSERT_FALSE(llvm::sys::fs::setPermissions(symtab_files[0],
                                             llvm::sys::fs::perms::no_perms));
  llvm::scope_exit restore_permissions([&] {
    llvm::sys::fs::setPermissions(symtab_files[0], original_permissions);
  });
  int fd = -1;
  if (!llvm::sys::fs::openFileForRead(symtab_files[0], fd)) {
    llvm::sys::Process::SafelyCloseFileDescriptor(fd);
    GTEST_SKIP() << "the file can be read without permission, as by root";
  }

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_TRUE(symtab->AreSymbolsLoaded())
      << "the symbols should have been read out of the process";
  EXPECT_TRUE(symtab->GetState() & eSymtabStateParsedFromObjectFile);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-"), filter_files);
  EXPECT_EQ(read_file(filter_files[0]), filter_bytes);
  EXPECT_EQ(get_modification_time(filter_files[0]), filter_modification_time)
      << "the filter should not have been removed and saved again";
  // Saving the symbols again can replace the file that couldn't be read.
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);

  llvm::sys::fs::setPermissions(symtab_files[0], original_permissions);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded())
      << "the files should defer loading the symbols again";
#endif
}

// The symbol table never calls Process::IsAlive(), which locks the process's
// state: the symbol table runs with the module's mutex held, as in
// Module::PreloadSymbols(), and threads that hold the process's state while
// they use modules take the two in the other order.  A process that can't be
// read makes the object file's reads fail instead, which marks the symbol
// table incomplete.
TEST_F(MemoryModuleSymtabCacheTest, SymbolTableNeverAsksIfTheProcessIsAlive) {
  const int before = GetImageProcess().GetNumIsAliveCalls();
  // Parsing the symbols and saving them.
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  symtab->PreloadSymbols();
  symtab->SaveToCache();
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  // A deferred load, from the symbol table cache, after the process exited.
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  GetImageProcess().SetAlive(false);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_EQ(GetImageProcess().GetNumIsAliveCalls(), before);
  GetImageProcess().SetAlive(true);

  // And one that reads them from the process, which can't be read.
  SetMemoryModuleSymtabCacheEnabled(false);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  GetImageProcess().SetAlive(false);
  EXPECT_EQ(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->IsIncomplete());
  EXPECT_EQ(GetImageProcess().GetNumIsAliveCalls(), before);
}

// A memory module's symbol table isn't saved once its process is destroyed,
// even if its symbols are complete.  That is not the same as a process that
// can't be read (SetAlive(false)): ObjectFile::HasProcess() is only false
// once the process is destroyed.
TEST_F(MemoryModuleSymtabCacheTest,
       SymtabIsNotSavedAfterTheProcessIsDestroyed) {
  // Don't cache the symbols while they are read, so that SaveToCache() below
  // is the first save, of complete symbols.
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_GE(symtab->GetNumSymbols(), 4u);
  ASSERT_TRUE(m_module_sp->GetObjectFile()->HasProcess());
  SetMemoryModuleSymtabCacheEnabled(true);
  DestroyProcess();
  ASSERT_FALSE(m_module_sp->GetObjectFile()->HasProcess());

  symtab->SaveToCache();
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
}

// A deferred load from memory after the process is destroyed finds no symbols,
// and keeps the Bloom filter.  The object file's reads fail too, so it also
// reports the symbol table incomplete: this doesn't tell which of the two
// keeps the filter, only that a load without a process works.
TEST_F(MemoryModuleSymtabCacheTest, DeferredLoadAfterTheProcessIsDestroyed) {
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  EXPECT_GE(m_num_symbols, 4u);
  symtab->PreloadSymbols();
  ASSERT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  DestroyProcess();
  ASSERT_FALSE(m_module_sp->GetObjectFile()->HasProcess());
  // The symbols can't be read, so this finds none of them, but it isn't the
  // filter that is wrong: it is kept for the next session.
  EXPECT_EQ(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->IsIncomplete());
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
}

// Neither a memory module's symbol table that was only partly read, here
// without the last symbols' names, nor its Bloom filter is cached, and the
// reason is logged.  Either would stand in for all of the symbols in later
// sessions.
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
  // Building the name indexes would save a filter.
  symtab->PreloadSymbols();
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
  EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());
  // A memory module's object file has no path, so the messages name the
  // module, see Symtab::GetFileSpecForLog().
  EXPECT_TRUE(llvm::StringRef(log_text).contains(
      "not saving the symbol table of a.out to the index cache, the object "
      "file couldn't read all of it"))
      << log_text;
  EXPECT_TRUE(llvm::StringRef(log_text).contains(
      "not saving a Bloom filter of the symbol table of a.out to the index "
      "cache, the object file couldn't read all of the symbol table"))
      << log_text;

  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_NE(find(*symtab, "foo"), nullptr);
  symtab->PreloadSymbols();
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
}

// Without section headers, ObjectFileELF reads a memory module's dynamic
// symbol table through PT_DYNAMIC. If part of DT_GNU_HASH can't be read, it
// marks the symbol table incomplete, so neither it nor its Bloom filter is
// cached.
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
    symtab->PreloadSymbols();
    EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
    EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());
  }

  // Now only DT_HASH, past the end of the image, can't be read, and
  // DT_GNU_HASH gives the count, so the symbol table is complete.
  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->IsIncomplete());
  EXPECT_EQ(count_functions(*symtab), 3);
  symtab->PreloadSymbols();
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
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

// A memory module read along with its section headers, as
// DynamicLoaderPOSIXDYLD reads the vdso, has its dynamic symbols in a .dynsym
// section rather than only through PT_DYNAMIC. Its symbols are cached and
// deferred like the others.
TEST_F(MemoryModuleSymtabCacheTest, ELFImageWithSectionHeaders) {
  UseELFImage();
  auto find = [](Symtab &symtab, const char *name) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString(name), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };
  Symtab *symtab = ReadSymtab(m_elf_image.size());
  ASSERT_TRUE(symtab);
  ASSERT_TRUE(
      m_module_sp->GetSectionList()->FindSectionByName(ConstString(".dynsym")));
  EXPECT_FALSE(symtab->IsIncomplete());
  const Symbol *symbol = find(*symtab, "elf_function_b");
  ASSERT_NE(symbol, nullptr);
  EXPECT_EQ(symbol->GetFileAddress(), 0x100000410u);
  m_num_symbols = symtab->GetNumSymbols();
  symtab->PreloadSymbols();
  EXPECT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);

  symtab = ReadSymtab(m_elf_image.size());
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(find(*symtab, "no_such_function"), nullptr);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  symbol = find(*symtab, "elf_function_b");
  ASSERT_NE(symbol, nullptr);
  EXPECT_EQ(symbol->GetFileAddress(), 0x100000410u);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
}

// A module that has section headers gets its symbol table from the sections
// that they describe.  If a section is bigger than what the process returns
// for it, or isn't a table of symbols, the symbol table is incomplete, so
// neither it nor its Bloom filter is cached.
TEST_F(MemoryModuleSymtabCacheTest, ELFSectionsThatCantBeReadAreIncomplete) {
  UseELFImage();
  namespace endian = llvm::support::endian;
  const uint64_t section_headers = endian::read64le(m_elf_image.data() + 0x28);
  const unsigned num_headers = endian::read16le(m_elf_image.data() + 0x3c);
  const unsigned header_size = endian::read16le(m_elf_image.data() + 0x3a);
  // The offset of a field in the header of the section loaded at \a address.
  auto find_header_field = [&](uint64_t address, unsigned field_offset) {
    for (unsigned i = 0; i < num_headers; ++i) {
      const uint8_t *header =
          m_elf_image.data() + section_headers + i * header_size;
      if (endian::read64le(header + 0x10) == address)
        return section_headers + i * header_size + field_offset;
    }
    ADD_FAILURE() << "no section at " << address;
    return uint64_t(0);
  };
  constexpr unsigned kSizeField = 0x20;
  constexpr unsigned kEntrySizeField = 0x38;
  const uint64_t dynstr_size = find_header_field(0x100000280, kSizeField);
  const uint64_t dynsym_entry_size =
      find_header_field(0x100000200, kEntrySizeField);
  const std::vector<uint8_t> original = m_elf_image;
  struct {
    const char *what;
    uint64_t field;
    uint64_t value;
  } cases[] = {
      {".dynstr is bigger than the image", dynstr_size, 0x10000},
      {".dynsym has no entry size", dynsym_entry_size, 0},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(c.what);
    m_elf_image = original;
    endian::write64le(m_elf_image.data() + c.field, c.value);
    GetImageProcess().SetImage(m_elf_image);
    Symtab *symtab = ReadSymtab(m_elf_image.size());
    ASSERT_TRUE(symtab);
    ASSERT_TRUE(m_module_sp->GetSectionList()->FindSectionByName(
        ConstString(".dynsym")));
    EXPECT_TRUE(symtab->IsIncomplete());
    symtab->PreloadSymbols();
    EXPECT_TRUE(GetCacheFiles("-symtab-").empty());
    EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());
  }
  m_elf_image = original;
  GetImageProcess().SetImage(m_elf_image);
  Symtab *symtab = ReadSymtab(m_elf_image.size());
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->IsIncomplete());
}

// If a live process's memory can't be read by the time a lookup needs a
// deferred memory module's symbols that aren't cached, the lookup finds
// nothing. The object file knows that it couldn't read the symbol table, see
// Symtab::SetIsIncomplete(), so the filter, which was built from all of the
// symbols, is kept, and the next module defers with it again.
TEST_F(MemoryModuleSymtabCacheTest, DeferredLoadWithoutReadableSymbols) {
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  symtab->PreloadSymbols();
  ASSERT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());

  GetImageProcess().SetReadableSize(0);
  EXPECT_EQ(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->IsIncomplete());
  EXPECT_EQ(symtab->GetNumSymbols(), 0u);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);

  GetImageProcess().SetReadableSize(std::numeric_limits<size_t>::max());
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded())
      << "the filter should still defer loading the symbols";
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
}

// If the process has exited or was detached from by the time a lookup needs a
// deferred memory module's uncached symbols, the lookup finds nothing.  The
// symbols read don't match the filter, but the object file's reads failed, so
// it reports the symbol table incomplete, and the filter is kept for the next
// session.
TEST_F(MemoryModuleSymtabCacheTest,
       DeferredLoadAfterTheProcessIsGoneKeepsTheFilter) {
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  ASSERT_GT(m_num_symbols, 0u);
  symtab->PreloadSymbols();
  const std::vector<std::string> paths = GetCacheFiles("-bloomfilter-");
  ASSERT_EQ(paths.size(), 1u);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());

  // "foo" is in the filter, so looking it up loads the symbols, of which none
  // can be read.
  GetImageProcess().SetAlive(false);
  EXPECT_EQ(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(symtab->GetNumSymbols(), 0u);
  std::optional<Symtab::DeferredLoadStats> stats =
      symtab->GetDeferredLoadStats();
  ASSERT_TRUE(stats);
  EXPECT_EQ(stats->matched_name, "foo");
  EXPECT_EQ(GetCacheFiles("-bloomfilter-"), paths);
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());

  GetImageProcess().SetAlive(true);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded())
      << "the filter should still defer loading the symbols";
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  EXPECT_EQ(GetCacheFiles("-bloomfilter-"), paths);
}

// A deferred load that reads all of a memory module's symbols out of memory,
// but finds a different number of them than its Bloom filter recorded, can't
// tell whether this read or the one that the filter was built from is wrong.
// So it removes the filter rather than rebuilding it from these symbols, and
// the next module reads the symbols when it is created and saves a new one.
TEST_F(MemoryModuleSymtabCacheTest, OutOfDateFilterIsRemovedNotRebuilt) {
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  ASSERT_GT(m_num_symbols, 1u);
  symtab->PreloadSymbols();
  std::vector<std::string> paths = GetCacheFiles("-bloomfilter-");
  ASSERT_EQ(paths.size(), 1u);
  {
    // The version, then the number of symbols, in the host's byte order.
    auto buffer_or_err = llvm::MemoryBuffer::getFile(paths[0]);
    ASSERT_TRUE(buffer_or_err);
    std::string bytes = (*buffer_or_err)->getBuffer().str();
    buffer_or_err->reset();
    ASSERT_GE(bytes.size(), 8u);
    const uint32_t recorded = m_num_symbols - 1;
    std::memcpy(bytes.data() + 4, &recorded, sizeof(recorded));
    std::error_code ec;
    llvm::raw_fd_ostream os(paths[0], ec);
    ASSERT_FALSE(ec);
    os << bytes;
  }

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols - 1);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  // Building the name indexes would save a rebuilt filter.
  symtab->PreloadSymbols();
  EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_TRUE(symtab->AreSymbolsLoaded())
      << "there should be no filter to defer with";
  symtab->PreloadSymbols();
  EXPECT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  EXPECT_FALSE(symtab->AreSymbolsLoaded())
      << "the new filter should defer loading the symbols";
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
}

// The same goes for the flags that the Bloom filter recorded: a deferred load
// whose symbols don't have them removes the filter rather than rebuilding it.
TEST_F(MemoryModuleSymtabCacheTest, FilterWithWrongFlagsIsRemovedNotRebuilt) {
  SetMemoryModuleSymtabCacheEnabled(false);
  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  m_num_symbols = symtab->GetNumSymbols();
  ASSERT_FALSE(symtab->HasDebugMap());
  symtab->PreloadSymbols();
  std::vector<std::string> paths = GetCacheFiles("-bloomfilter-");
  ASSERT_EQ(paths.size(), 1u);
  {
    // The version, the number of symbols, then the flags, in the host's byte
    // order.  Bit 0 is kSymtabFlagHasDebugMap.
    auto buffer_or_err = llvm::MemoryBuffer::getFile(paths[0]);
    ASSERT_TRUE(buffer_or_err);
    std::string bytes = (*buffer_or_err)->getBuffer().str();
    buffer_or_err->reset();
    ASSERT_GE(bytes.size(), 12u);
    uint32_t flags = 0;
    std::memcpy(&flags, bytes.data() + 8, sizeof(flags));
    flags |= 1u << 0;
    std::memcpy(bytes.data() + 8, &flags, sizeof(flags));
    std::error_code ec;
    llvm::raw_fd_ostream os(paths[0], ec);
    ASSERT_FALSE(ec);
    os << bytes;
  }

  symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->HasDebugMap());
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_FALSE(symtab->HasDebugMap());
  // Building the name indexes would save a rebuilt filter.
  symtab->PreloadSymbols();
  EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());
}

// A deferred load that loads a memory module's symbols from the symbol table
// cache, and finds a different number of them than its Bloom filter recorded,
// can't tell whether the filter or the cache file was built from an incomplete
// read of the process's memory. So it removes both, rather than rebuilding the
// filter from these symbols, and the next module reads the symbols out of
// memory when it is created and caches them again.
TEST_F(MemoryModuleSymtabCacheTest, OutOfDateFilterAndSymtabCacheFileRemoved) {
  Symtab *first_symtab = ReadSymtab();
  ASSERT_TRUE(first_symtab);
  ASSERT_TRUE(first_symtab->AreSymbolsLoaded());
  m_num_symbols = first_symtab->GetNumSymbols();
  ASSERT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  ASSERT_EQ(GetCacheFiles("-bloomfilter-").size(), 1u);
  // ReadSymtab() replaces m_module_sp; keep the first module, and with it its
  // symbol table, alive.
  ModuleSP first_module_sp = m_module_sp;

  Symtab *symtab = ReadSymtab();
  ASSERT_TRUE(symtab);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());

  // Then the cache file is replaced by one with another symbol, as if another
  // session had cached a different read of the process's memory.
  std::vector<std::string> paths = GetCacheFiles("-symtab-");
  ASSERT_EQ(paths.size(), 1u);
  ASSERT_FALSE(llvm::sys::fs::remove(paths[0]));
  first_symtab->AddSymbol(Symbol(
      /*symID=*/m_num_symbols, "extra", eSymbolTypeAbsolute, /*external=*/true,
      /*is_debug=*/false, /*is_trampoline=*/false, /*is_artificial=*/false,
      /*section_sp=*/SectionSP(), /*value=*/0x1234, /*size=*/0,
      /*size_is_valid=*/false, /*contains_linker_annotations=*/false,
      /*flags=*/0));
  first_symtab->SaveToCache();
  ASSERT_EQ(GetCacheFiles("-symtab-").size(), 1u);
  first_module_sp.reset();

  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("foo"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_EQ(symtab->GetNumSymbols(), m_num_symbols + 1);
  // Building the name indexes would save a rebuilt filter.
  symtab->PreloadSymbols();
  EXPECT_TRUE(GetCacheFiles("-bloomfilter-").empty());
  EXPECT_TRUE(GetCacheFiles("-symtab-").empty());

  CheckNotDeferredThenDeferred(eSymtabStateParsedFromObjectFile);
}
