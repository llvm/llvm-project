//===-- SymtabTest.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Language/CPlusPlus/CPlusPlusLanguage.h"
#include "Plugins/Language/ObjC/ObjCLanguage.h"
#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/ObjectFile/Mach-O/ObjectFileMachO.h"
#include "Plugins/ObjectFile/wasm/ObjectFileWasm.h"
#include "Plugins/SymbolFile/DWARF/SymbolFileDWARF.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"
#include "Plugins/SymbolLocator/Default/SymbolLocatorDefault.h"
#include "Plugins/SymbolVendor/ELF/SymbolVendorELF.h"
#include "Plugins/TypeSystem/Clang/TypeSystemClang.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"

#include "lldb/Core/DataFileCache.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/CompileUnit.h"
#include "lldb/Symbol/Symbol.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Target/Statistics.h"
#include "lldb/Utility/DataEncoder.h"
#include "lldb/Utility/DataExtractor.h"
#include "lldb/Utility/Endian.h"
#include "lldb/Utility/LLDBLog.h"
#include "lldb/Utility/Log.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/DJB.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

#include "gtest/gtest.h"

using namespace lldb;
using namespace lldb_private;
using namespace lldb_private::plugin::dwarf;

class SymtabTest : public testing::Test {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileMachO, SymbolFileDWARF,
                ObjectFileELF, SymbolFileSymtab, TypeSystemClang>
      subsystem;

protected:
  // Bloom filters are cached by default.  Turn them off for each test: these
  // tests make modules that share a UUID, so one test's Bloom filter could
  // defer loading another module's symbols.  DeferredSymbolsFile turns them
  // on again.
  void SetUp() override {
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    m_saved_enable_bloom_filter = properties.GetLLDBIndexCacheTypeBloomFilter();
    properties.SetLLDBIndexCacheTypeBloomFilter(false);
  }

  void TearDown() override {
    ModuleList::GetGlobalModuleListProperties()
        .SetLLDBIndexCacheTypeBloomFilter(m_saved_enable_bloom_filter);
  }

private:
  bool m_saved_enable_bloom_filter = true;
};

namespace {
/// Exposes whether SymbolFileSymtab has built its symbol indexes.
class SymbolFileSymtabTester : public SymbolFileSymtab {
public:
  using SymbolFileSymtab::SymbolFileSymtab;
  bool SymbolIndexesInitialized() const { return m_symbol_indexes_initialized; }
};

/// Exposes whether a Symtab knows if it has source files without needing to
/// search all of its symbols.
class SymtabTester : public Symtab {
public:
  using Symtab::Symtab;
  bool HasSourceFilesIsKnown() const { return m_has_source_files.has_value(); }

  /// Return the size of the \a type name index, building the name indexes
  /// first if needed.
  size_t GetNameIndexSize(lldb::FunctionNameType type) {
    InitNameIndexes();
    return m_name_to_symbol_indices[type].GetSize();
  }
};
} // namespace

/// Make an external code symbol with no address.
static Symbol MakeCodeSymbol(uint32_t id, llvm::StringRef name) {
  return Symbol(id, name, eSymbolTypeCode, /*external=*/true,
                /*is_debug=*/false, /*is_trampoline=*/false,
                /*is_artificial=*/false, /*section_sp=*/SectionSP(),
                /*value=*/0, /*size=*/0, /*size_is_valid=*/false,
                /*contains_linker_annotations=*/false, /*flags=*/0);
}

static Symbol MakeUndefinedSymbol(uint32_t id, llvm::StringRef name,
                                  bool is_weak) {
  Symbol symbol(id, name, eSymbolTypeUndefined, /*external=*/true,
                /*is_debug=*/false, /*is_trampoline=*/false,
                /*is_artificial=*/false, /*section_sp=*/SectionSP(),
                /*value=*/0, /*size=*/0, /*size_is_valid=*/false,
                /*contains_linker_annotations=*/false, /*flags=*/0);
  symbol.SetIsWeak(is_weak);
  return symbol;
}

static Symbol MakeSymbol(uint32_t id, SymbolType type, uint32_t flags) {
  return Symbol(id, "symbol", type, /*external=*/false, /*is_debug=*/true,
                /*is_trampoline=*/false, /*is_artificial=*/false,
                /*section_sp=*/SectionSP(), /*value=*/0, /*size=*/0,
                /*size_is_valid=*/false,
                /*contains_linker_annotations=*/false, flags);
}

/// Parse the symbol table of \a objfile and check that the object file
/// plug-in set whether it has source files and a debug map, so they don't
/// need to be calculated by searching all of the symbols.
static void CheckParsedHasSourceFilesAndDebugMap(ObjectFile *objfile,
                                                 bool has_source_files,
                                                 bool has_debug_map) {
  SymtabTester symtab(objfile);
  std::lock_guard<std::recursive_mutex> guard(symtab.GetMutex());
  objfile->ParseSymtab(symtab);
  EXPECT_TRUE(symtab.HasSourceFilesIsKnown());
  EXPECT_EQ(symtab.HasSourceFiles(), has_source_files);
  EXPECT_EQ(symtab.HasDebugMap(), has_debug_map);

  // Symtab::LoadSymbols() calls Finalize() after ParseSymtab(), which must
  // keep the values the object file plug-in set.
  symtab.Finalize();
  EXPECT_TRUE(symtab.HasSourceFilesIsKnown());
  EXPECT_EQ(symtab.HasSourceFiles(), has_source_files);
  EXPECT_EQ(symtab.HasDebugMap(), has_debug_map);
}

static void EncodeDecode(const Symtab &object, ByteOrder byte_order) {
  const uint8_t addr_size = 8;
  DataEncoder file(byte_order, addr_size);

  object.Encode(file);
  llvm::ArrayRef<uint8_t> bytes = file.GetData();
  DataExtractor data(bytes.data(), bytes.size(), byte_order, addr_size);
  SymtabTester decoded_object(object.GetObjectFile());
  offset_t data_offset = 0;
  decoded_object.Decode(data, &data_offset);
  ASSERT_EQ(object.GetNumSymbols(), decoded_object.GetNumSymbols());
  for (size_t i = 0; i < object.GetNumSymbols(); ++i)
    EXPECT_EQ(*object.SymbolAtIndex(i), *decoded_object.SymbolAtIndex(i));
  // Whether there are source files is decoded rather than calculated by
  // searching all of the symbols.
  EXPECT_TRUE(decoded_object.HasSourceFilesIsKnown());
  EXPECT_EQ(object.HasDebugMap(), decoded_object.HasDebugMap());
  EXPECT_EQ(object.HasSourceFiles(), decoded_object.HasSourceFiles());
}

static void EncodeDecode(const Symtab &object) {
  EncodeDecode(object, eByteOrderLittle);
  EncodeDecode(object, eByteOrderBig);
}

/// Decode \a bytes, encoded from a binary with the same UUID as the one
/// \a expected was parsed from, using the ObjectFile of \a expected, and
/// check that the decoded symbols match \a expected's.
static void DecodeAndCompare(llvm::ArrayRef<uint8_t> bytes,
                             const Symtab &expected) {
  DataExtractor data(bytes.data(), bytes.size(), eByteOrderLittle, 8);
  Symtab decoded(expected.GetObjectFile());
  offset_t data_offset = 0;
  ASSERT_TRUE(decoded.Decode(data, &data_offset));
  ASSERT_EQ(expected.GetNumSymbols(), decoded.GetNumSymbols());
  for (size_t i = 0; i < expected.GetNumSymbols(); ++i)
    EXPECT_EQ(*expected.SymbolAtIndex(i), *decoded.SymbolAtIndex(i));
}

TEST_F(SymtabTest, EncodeDecodeSymtab) {

  auto ExpectedFile = TestFile::fromYaml(R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x2
  ncmds:           17
  sizeofcmds:      792
  flags:           0x200085
  reserved:        0x0
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __PAGEZERO
    vmaddr:          0
    vmsize:          4294967296
    fileoff:         0
    filesize:        0
    maxprot:         0
    initprot:        0
    nsects:          0
    flags:           0
  - cmd:             LC_SEGMENT_64
    cmdsize:         232
    segname:         __TEXT
    vmaddr:          4294967296
    vmsize:          16384
    fileoff:         0
    filesize:        16384
    maxprot:         5
    initprot:        5
    nsects:          2
    flags:           0
    Sections:
      - sectname:        __text
        segname:         __TEXT
        addr:            0x100003F94
        size:            36
        offset:          0x3F94
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x80000400
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         FF8300D1E80300AA00008052FF1F00B9E81B00B9E10B00F9E20700F9FF830091C0035FD6
      - sectname:        __unwind_info
        segname:         __TEXT
        addr:            0x100003FB8
        size:            72
        offset:          0x3FB8
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         010000001C000000000000001C000000000000001C00000002000000943F00003400000034000000B93F00000000000034000000030000000C000100100001000000000000200002
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __LINKEDIT
    vmaddr:          4294983680
    vmsize:          16384
    fileoff:         16384
    filesize:        674
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_DYLD_CHAINED_FIXUPS
    cmdsize:         16
    dataoff:         16384
    datasize:        56
  - cmd:             LC_DYLD_EXPORTS_TRIE
    cmdsize:         16
    dataoff:         16440
    datasize:        48
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          16496
    nsyms:           10
    stroff:          16656
    strsize:         128
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       8
    iextdefsym:      8
    nextdefsym:      2
    iundefsym:       10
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
  - cmd:             LC_LOAD_DYLINKER
    cmdsize:         32
    name:            12
    Content:         '/usr/lib/dyld'
    ZeroPadBytes:    7
  - cmd:             LC_UUID
    cmdsize:         24
    uuid:            1EECD2B8-16EA-3FEC-AB3C-F46139DBD0E2
  - cmd:             LC_BUILD_VERSION
    cmdsize:         32
    platform:        1
    minos:           786432
    sdk:             786432
    ntools:          1
    Tools:
      - tool:            3
        version:         46596096
  - cmd:             LC_SOURCE_VERSION
    cmdsize:         16
    version:         0
  - cmd:             LC_MAIN
    cmdsize:         24
    entryoff:        16276
    stacksize:       0
  - cmd:             LC_LOAD_DYLIB
    cmdsize:         48
    dylib:
      name:            24
      timestamp:       2
      current_version: 78643968
      compatibility_version: 65536
    Content:         '/usr/lib/libc++.1.dylib'
    ZeroPadBytes:    1
  - cmd:             LC_LOAD_DYLIB
    cmdsize:         56
    dylib:
      name:            24
      timestamp:       2
      current_version: 85917696
      compatibility_version: 65536
    Content:         '/usr/lib/libSystem.B.dylib'
    ZeroPadBytes:    6
  - cmd:             LC_FUNCTION_STARTS
    cmdsize:         16
    dataoff:         16488
    datasize:        8
  - cmd:             LC_DATA_IN_CODE
    cmdsize:         16
    dataoff:         16496
    datasize:        0
  - cmd:             LC_CODE_SIGNATURE
    cmdsize:         16
    dataoff:         16784
    datasize:        274
LinkEditData:
  NameList:
    - n_strx:          28
      n_type:          0x64
      n_sect:          0
      n_desc:          0
      n_value:         0
    - n_strx:          64
      n_type:          0x64
      n_sect:          0
      n_desc:          0
      n_value:         0
    - n_strx:          73
      n_type:          0x66
      n_sect:          0
      n_desc:          1
      n_value:         1639532873
    - n_strx:          1
      n_type:          0x2E
      n_sect:          1
      n_desc:          0
      n_value:         4294983572
    - n_strx:          115
      n_type:          0x24
      n_sect:          1
      n_desc:          0
      n_value:         4294983572
    - n_strx:          1
      n_type:          0x24
      n_sect:          0
      n_desc:          0
      n_value:         36
    - n_strx:          1
      n_type:          0x4E
      n_sect:          1
      n_desc:          0
      n_value:         36
    - n_strx:          1
      n_type:          0x64
      n_sect:          1
      n_desc:          0
      n_value:         0
    - n_strx:          2
      n_type:          0xF
      n_sect:          1
      n_desc:          16
      n_value:         4294967296
    - n_strx:          22
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         4294983572
  StringTable:
    - ' '
    - __mh_execute_header
    - _main
    - '/Users/gclayton/Documents/src/args/'
    - main.cpp
    - '/Users/gclayton/Documents/src/args/main.o'
    - _main
    - ''
    - ''
    - ''
    - ''
    - ''
    - ''
    - ''
...
)");

  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  // Test encoding and decoding an empty symbol table.
  Symtab symtab(objfile);
  symtab.PreloadSymbols();
  EXPECT_FALSE(symtab.HasDebugMap());
  EXPECT_FALSE(symtab.HasSourceFiles());
  EncodeDecode(symtab);

  // Make sure the debug map and source file values are encoded separately.
  symtab.SetHasDebugMap(true);
  EncodeDecode(symtab);

  // Now encode and decode an actual symbol table from our yaml.
  Symtab *module_symtab = module_sp->GetSymtab();
  ASSERT_NE(module_symtab, nullptr);
  module_symtab->PreloadSymbols();
  // The yaml contains N_SO and N_OSO debug map symbols.
  EXPECT_TRUE(module_symtab->HasDebugMap());
  EXPECT_TRUE(module_symtab->HasSourceFiles());
  EncodeDecode(*module_symtab);
  CheckParsedHasSourceFilesAndDebugMap(objfile, /*has_source_files=*/true,
                                       /*has_debug_map=*/true);
}

TEST_F(SymtabTest, TestHasDebugMapAndSourceFiles) {
  Symtab symtab(/*objfile=*/nullptr);
  EXPECT_FALSE(symtab.HasDebugMap());
  EXPECT_FALSE(symtab.HasSourceFiles());

  symtab.AddSymbol(MakeSymbol(0, eSymbolTypeCode, 0));
  EXPECT_FALSE(symtab.HasSourceFiles());

  symtab.AddSymbol(MakeSymbol(1, eSymbolTypeSourceFile, 0x640000));
  EXPECT_TRUE(symtab.HasSourceFiles());

  // Symtab doesn't search for debug map symbols itself, the object file
  // plug-in says whether there is a debug map.
  symtab.AddSymbol(MakeSymbol(2, eSymbolTypeObjectFile, 0x660001));
  EXPECT_FALSE(symtab.HasDebugMap());
  symtab.SetHasDebugMap(true);
  EXPECT_TRUE(symtab.HasDebugMap());

  // Resize is only used to add symbols, so once there are source files it
  // doesn't calculate this again, even when the object file plug-in set it.
  Symtab resized_symtab(/*objfile=*/nullptr);
  resized_symtab.AddSymbol(MakeSymbol(0, eSymbolTypeCode, 0));
  resized_symtab.SetHasSourceFiles(true);
  resized_symtab.Resize(2);
  EXPECT_TRUE(resized_symtab.HasSourceFiles());

  // A source file symbol may be filled in through the pointer Resize returns,
  // so if there were no source files, Resize makes it calculate this again.
  resized_symtab.SetHasSourceFiles(false);
  Symbol *symbols = resized_symtab.Resize(3);
  symbols[2] = MakeSymbol(2, eSymbolTypeSourceFile, 0x640000);
  EXPECT_TRUE(resized_symtab.HasSourceFiles());

  // Adding a source file symbol updates the value set by the object file
  // plug-in.
  symtab.SetHasSourceFiles(false);
  symtab.AddSymbol(MakeSymbol(3, eSymbolTypeSourceFile, 0x640000));
  EXPECT_TRUE(symtab.HasSourceFiles());

  // Modifying the symbols doesn't change the object file plug-in's debug map
  // value.
  EXPECT_TRUE(symtab.HasDebugMap());
}

TEST_F(SymtabTest, TestSymbolFileSymtabSourceFiles) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x0000000000400180
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
Symbols:
  - Name:            main.c
    Type:            STT_FILE
    Index:           SHN_ABS
  - Name:            _start
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  Symtab *module_symtab = module_sp->GetSymtab();
  ASSERT_NE(module_symtab, nullptr);
  EXPECT_FALSE(module_symtab->HasDebugMap());
  EXPECT_TRUE(module_symtab->HasSourceFiles());

  // SymbolFileSymtab calculates its abilities without building its symbol
  // indexes, make sure the compile units are still found once they are built.
  SymbolFile *symbol_file = module_sp->GetSymbolFile();
  ASSERT_NE(symbol_file, nullptr);
  EXPECT_EQ(symbol_file->GetPluginName(),
            SymbolFileSymtab::GetPluginNameStatic());
  EXPECT_EQ(
      symbol_file->GetAbilities(),
      static_cast<uint32_t>(SymbolFile::Symbols | SymbolFile::CompileUnits));
  ASSERT_EQ(symbol_file->GetNumCompileUnits(), 1u);
  CompUnitSP cu_sp = symbol_file->GetCompileUnitAtIndex(0);
  ASSERT_NE(cu_sp, nullptr);
  EXPECT_EQ(cu_sp->GetPrimaryFile().GetFilename(), "main.c");

  // Calculating the abilities must not build the symbol indexes, only asking
  // for the compile units should.
  SymbolFileSymtabTester tester(module_sp->GetObjectFile()->shared_from_this());
  EXPECT_FALSE(tester.SymbolIndexesInitialized());
  EXPECT_EQ(
      tester.GetAbilities(),
      static_cast<uint32_t>(SymbolFile::Symbols | SymbolFile::CompileUnits));
  EXPECT_FALSE(tester.SymbolIndexesInitialized());
  EXPECT_EQ(tester.GetNumCompileUnits(), 1u);
  EXPECT_TRUE(tester.SymbolIndexesInitialized());
}

namespace {
/// A symbol file that gives an existing symbol a mangled name in place, as
/// SymbolFileWasm does.  It finds the symbol by walking the symbols, so it
/// doesn't build the name indexes itself.
class SymbolFileRenamingSymbol : public SymbolFileSymtab {
public:
  using SymbolFileSymtab::SymbolFileSymtab;
  bool AddOrModifySymbols(Symtab &symtab) override {
    for (size_t i = 0, n = symtab.GetNumSymbols(); i < n; ++i) {
      Symbol *symbol = symtab.SymbolAtIndex(i);
      if (symbol && symbol->GetName() == m_name) {
        symbol->GetMangled().SetMangledName(m_mangled_name);
        return true;
      }
    }
    return false;
  }
  ConstString m_name;
  ConstString m_mangled_name;
};
} // namespace

// The name indexes may be built before the symbol file runs, e.g. when the
// symbol table cache saved or loaded them, so renaming symbols must rebuild
// them.
TEST_F(SymtabTest, TestSymbolFileRenamingSymbolsRebuildsNameIndexes) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x0000000000400180
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
Symbols:
  - Name:            foo
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);

  // Looking up a name builds the name indexes.
  Symbol *symbol = symtab->FindFirstSymbolWithNameAndType(
      ConstString("foo"), eSymbolTypeCode, Symtab::eDebugAny,
      Symtab::eVisibilityAny);
  ASSERT_NE(symbol, nullptr);

  const ConstString mangled("_Z3foov");
  SymbolFileRenamingSymbol symbol_file(objfile->shared_from_this());
  symbol_file.m_name = ConstString("foo");
  symbol_file.m_mangled_name = mangled;
  ASSERT_EQ(symbol_file.GetSymtab(), symtab);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateSymbolFileAddedSymbols);
  EXPECT_EQ(symtab->FindFirstSymbolWithNameAndType(mangled, eSymbolTypeCode,
                                                   Symtab::eDebugAny,
                                                   Symtab::eVisibilityAny),
            symbol);
  std::vector<uint32_t> indexes;
  EXPECT_EQ(symtab->AppendSymbolIndexesWithName(mangled, indexes), 1u);
}

// A symbol added after the name indexes are built must be in them when they
// are rebuilt, and the symbols that were already there must not be in them
// twice.  Compare with a symbol table that had both symbols before it was
// indexed.
TEST_F(SymtabTest, TestAddSymbolRebuildsNameIndexes) {
  // The C++ plug-in adds base names and method names to the name indexes.
  SubsystemRAII<CPlusPlusLanguage> languages;
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  // A function and a method.
  const Symbol bar = MakeCodeSymbol(0, "_Z3barv");
  const Symbol foo = MakeCodeSymbol(1, "_ZN1A3fooEv");

  SymtabTester expected(objfile);
  expected.AddSymbol(bar);
  expected.AddSymbol(foo);

  // Add a symbol after the name indexes are built, as a symbol file's
  // AddOrModifySymbols() does.
  SymtabTester symtab(objfile);
  symtab.AddSymbol(bar);
  EXPECT_GT(symtab.GetNameIndexSize(lldb::eFunctionNameTypeBase), 0u);
  symtab.AddSymbol(foo);

  for (lldb::FunctionNameType type :
       {lldb::eFunctionNameTypeNone, lldb::eFunctionNameTypeBase,
        lldb::eFunctionNameTypeMethod, lldb::eFunctionNameTypeSelector})
    EXPECT_EQ(symtab.GetNameIndexSize(type), expected.GetNameIndexSize(type))
        << "name index for name type " << type;
  EXPECT_GT(expected.GetNameIndexSize(lldb::eFunctionNameTypeMethod), 0u);
}

TEST_F(SymtabTest, TestBloomFilterIsSizedForDistinctNames) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  std::vector<std::string> names;
  Symtab once(objfile);
  Symtab twice(objfile);
  for (uint32_t i = 0; i < 100; ++i) {
    names.push_back("function_" + std::to_string(i));
    once.AddSymbol(MakeCodeSymbol(i, names.back()));
    twice.AddSymbol(MakeCodeSymbol(2 * i, names.back()));
    twice.AddSymbol(MakeCodeSymbol(2 * i + 1, names.back()));
  }

  const BloomFilter once_filter =
      once.BuildBloomFilters(0.001)[Symtab::eBloomFilterFullNames];
  const BloomFilter twice_filter =
      twice.BuildBloomFilters(0.001)[Symtab::eBloomFilterFullNames];
  EXPECT_EQ(twice_filter.GetNumBits(), once_filter.GetNumBits());
  EXPECT_EQ(twice_filter.GetNumBits(),
            BloomFilter(names.size(), 0.001).GetNumBits());
  for (const std::string &name : names)
    EXPECT_TRUE(twice_filter.MayContain(name)) << name;
}

TEST_F(SymtabTest, TestBloomFilterHasWeakButNotOtherUndefinedSymbols) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  constexpr uint32_t kNumOfEach = 100;
  std::vector<std::string> in_filter;
  Symtab symtab(objfile);
  for (uint32_t i = 0; i < kNumOfEach; ++i) {
    in_filter.push_back("defined_" + std::to_string(i));
    symtab.AddSymbol(MakeCodeSymbol(3 * i, in_filter.back()));
    in_filter.push_back("weak_undefined_" + std::to_string(i));
    symtab.AddSymbol(
        MakeUndefinedSymbol(3 * i + 1, in_filter.back(), /*is_weak=*/true));
    symtab.AddSymbol(MakeUndefinedSymbol(
        3 * i + 2, "undefined_" + std::to_string(i), /*is_weak=*/false));
  }

  // The filter's size shows which names were counted: with the other undefined
  // names too, or without the weak ones, it would be a different size.
  const BloomFilter filter =
      symtab.BuildBloomFilters(0.001)[Symtab::eBloomFilterFullNames];
  ASSERT_NE(BloomFilter(in_filter.size(), 0.001).GetNumBits(),
            BloomFilter(3 * kNumOfEach, 0.001).GetNumBits());
  ASSERT_NE(BloomFilter(in_filter.size(), 0.001).GetNumBits(),
            BloomFilter(kNumOfEach, 0.001).GetNumBits());
  EXPECT_EQ(filter.GetNumBits(),
            BloomFilter(in_filter.size(), 0.001).GetNumBits());
  for (const std::string &name : in_filter)
    EXPECT_TRUE(filter.MayContain(name)) << name;

  // At this false positive rate, MayContain() shows which names were inserted.
  // The hashes don't change from run to run, so neither does the result.
  const BloomFilter exact_filter =
      symtab.BuildBloomFilters(1e-12)[Symtab::eBloomFilterFullNames];
  for (const std::string &name : in_filter)
    EXPECT_TRUE(exact_filter.MayContain(name)) << name;
  for (uint32_t i = 0; i < kNumOfEach; ++i) {
    const std::string name = "undefined_" + std::to_string(i);
    EXPECT_FALSE(exact_filter.MayContain(name)) << name;
  }
}

TEST_F(SymtabTest, TestBloomFiltersHaveTheNamesOfTheirIndexes) {
  // The C++ plug-in adds base names and method names to the name indexes.
  SubsystemRAII<CPlusPlusLanguage> languages;
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  // A method, A::method(), and a C function.
  Symtab symtab(objfile);
  symtab.AddSymbol(MakeCodeSymbol(0, "_ZN1A6methodEv"));
  symtab.AddSymbol(MakeCodeSymbol(1, "c_function"));
  // At this rate a name takes more than a word, so the size of a filter shows
  // how many names it was sized for.
  constexpr double kRate = 1e-15;
  ASSERT_LT(BloomFilter::GetNumBitsFor(1, kRate),
            BloomFilter::GetNumBitsFor(2, kRate));
  ASSERT_LT(BloomFilter::GetNumBitsFor(2, kRate),
            BloomFilter::GetNumBitsFor(3, kRate));
  const Symtab::BloomFilters filters = symtab.BuildBloomFilters(kRate);

  // "method" is a method name, and a base name too because A isn't known to be
  // a class (see RegisterBacklogEntry()), but not a full name.
  const std::vector<std::string> all_names = {"_ZN1A6methodEv", "c_function",
                                              "method"};
  const std::pair<Symtab::BloomFilterKind, std::vector<std::string>>
      expected[] = {
          {Symtab::eBloomFilterFullNames, {"_ZN1A6methodEv", "c_function"}},
          {Symtab::eBloomFilterBaseNames, {"method"}},
          {Symtab::eBloomFilterMethodNames, {"method"}},
          {Symtab::eBloomFilterSelectors, {}},
  };
  for (const auto &[kind, names] : expected) {
    SCOPED_TRACE(kind);
    const BloomFilter &filter = filters[kind];
    EXPECT_EQ(filter.GetNumBits(),
              BloomFilter::GetNumBitsFor(names.size(), kRate));
    for (const std::string &name : all_names)
      EXPECT_EQ(filter.MayContain(name), llvm::is_contained(names, name))
          << name;
  }
}

// Cached Bloom filters have the names that InitNameIndexes() indexes, and
// nothing else checks that they match.  If this test fails, the names that the
// name indexes get from these symbols changed: increment
// kBloomFilterCacheVersion in Symtab.cpp, or filters cached before the change
// can rule out names that the indexes have.  Then update this test.
TEST_F(SymtabTest, TestBloomFilterNamesDontChangeWithoutANewCacheVersion) {
  SubsystemRAII<CPlusPlusLanguage, ObjCLanguage> languages;
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  Symtab symtab(objfile);
  symtab.AddSymbol(MakeCodeSymbol(0, "_ZN1A6methodEv"));
  symtab.AddSymbol(MakeCodeSymbol(1, "c_function"));
  symtab.AddSymbol(MakeCodeSymbol(2, "-[NSString(Cat) length]"));
  symtab.AddSymbol(MakeCodeSymbol(3, "+[NSObject alloc]"));
  // ELF symbols can have versions, which the name indexes have with and
  // without, see ObjectFileELF::StripLinkerSymbolAnnotations().
  for (auto [id, name] : {std::pair<uint32_t, const char *>(4, "foo@VER_1"),
                          std::pair<uint32_t, const char *>(5, "bar@@VER_2")}) {
    Symbol versioned = MakeCodeSymbol(id, name);
    versioned.SetContainsLinkerAnnotations(true);
    symtab.AddSymbol(versioned);
  }
  constexpr double kRate = 1e-15;
  const Symtab::BloomFilters filters = symtab.BuildBloomFilters(kRate);

  const std::vector<std::string> all_names = {"_ZN1A6methodEv",
                                              "c_function",
                                              "-[NSString(Cat) length]",
                                              "-[NSString length]",
                                              "+[NSObject alloc]",
                                              "method",
                                              "length",
                                              "alloc",
                                              "foo@VER_1",
                                              "foo",
                                              "bar@@VER_2",
                                              "bar"};
  const std::pair<Symtab::BloomFilterKind, std::vector<std::string>>
      expected[] = {
          {Symtab::eBloomFilterFullNames,
           {"_ZN1A6methodEv", "c_function", "-[NSString(Cat) length]",
            "-[NSString length]", "+[NSObject alloc]", "foo@VER_1", "foo",
            "bar@@VER_2", "bar"}},
          {Symtab::eBloomFilterBaseNames, {"method"}},
          {Symtab::eBloomFilterMethodNames, {"method"}},
          {Symtab::eBloomFilterSelectors, {"length", "alloc"}},
  };
  for (const auto &[kind, names] : expected) {
    SCOPED_TRACE(kind);
    const BloomFilter &filter = filters[kind];
    EXPECT_EQ(filter.GetNumBits(),
              BloomFilter::GetNumBitsFor(names.size(), kRate));
    for (const std::string &name : all_names)
      EXPECT_EQ(filter.MayContain(name), llvm::is_contained(names, name))
          << name;
  }

  // The names above are for this kBloomFilterCacheVersion.  A change to them
  // needs a new version, and a new number here, so that the change shows in
  // this test's diff.
  constexpr llvm::StringLiteral kVersionOfTheseNames = "1";
  const std::string bloom_key = symtab.GetBloomFilterCacheKey();
  const std::string bloom_prefix = module_sp->GetCacheKey() + "-bloomfilter-v";
  ASSERT_TRUE(llvm::StringRef(bloom_key).starts_with(bloom_prefix))
      << bloom_key;
  EXPECT_EQ(
      llvm::StringRef(bloom_key).substr(bloom_prefix.size()).split('.').first,
      kVersionOfTheseNames)
      << "the names above are for kBloomFilterCacheVersion "
      << kVersionOfTheseNames.str() << ", the key is " << bloom_key;
}

namespace {
/// Return the YAML for a linked ELF shared library with a global function for
/// each of \a names, where names[i] is at 0x1000 + 16 * i.
std::string MakeSharedLibraryYaml(llvm::ArrayRef<std::string> names) {
  const size_t num_functions = names.size();
  std::string yaml = R"(--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_DYN
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Size:            )" +
                     std::to_string(16 * num_functions) +
                     R"(
Symbols:
)";
  for (size_t i = 0; i < num_functions; ++i)
    yaml += "  - Name:    '" + names[i] +
            "'\n    Type:    STT_FUNC\n    Section: .text\n"
            "    Binding: STB_GLOBAL\n    Value:   " +
            std::to_string(0x1000 + 16 * i) + "\n    Size:    16\n";
  return yaml + "...\n";
}

/// Return the YAML for a linked ELF shared library with \a num_functions
/// global functions, where function_<i> is at 0x1000 + 16 * i.
std::string MakeSharedLibraryYaml(uint32_t num_functions) {
  std::vector<std::string> names;
  for (uint32_t i = 0; i < num_functions; ++i)
    names.push_back("function_" + std::to_string(i));
  return MakeSharedLibraryYaml(names);
}

/// Uses \a symtab in one of the ways that need its symbols, chosen by \a way,
/// to find function_<i>. Returns what went wrong, or an empty string.
std::string UseSymtab(Module &module, Symtab &symtab, int way, uint32_t i,
                      size_t num_symbols) {
  const ConstString name("function_" + std::to_string(i));
  const Symbol *symbol = nullptr;
  switch (way) {
  case 0: // A name lookup, which checks the Bloom filter first.
    symbol = symtab.FindFirstSymbolWithNameAndType(
        name, eSymbolTypeAny, Symtab::eDebugAny, Symtab::eVisibilityAny);
    break;
  case 1: // A name lookup through the module, which locks the module's mutex
          // while it gets the symbol table.
    symbol = module.FindFirstSymbolWithNameAndType(name);
    break;
  case 2: {
    std::vector<uint32_t> indexes;
    symtab.AppendSymbolIndexesWithName(name, indexes);
    if (indexes.size() == 1)
      symbol = symtab.SymbolAtIndex(indexes[0]);
    break;
  }
  case 3:
    symbol = symtab.FindSymbolContainingFileAddress(0x1000 + 16 * i + 4);
    break;
  case 4:   // Every symbol by index, locking nothing. It skips GetNumSymbols(),
            // which would wait for a load in progress, to check that
            // SymbolAtIndex() waits too.
  case 5: { // Every symbol by index, locking the module's mutex and then the
            // symbol table's mutex, as GetMutex() says to.
    std::unique_lock<std::recursive_mutex> module_guard, symtab_guard;
    size_t count = num_symbols;
    if (way == 5) {
      module_guard = std::unique_lock<std::recursive_mutex>(module.GetMutex());
      symtab_guard = std::unique_lock<std::recursive_mutex>(symtab.GetMutex());
      // While the symbols are deferred, this is the number that the Bloom
      // filter's cache file recorded.  The loop must see all of them.
      count = symtab.GetNumSymbols();
      if (count != num_symbols)
        return "GetNumSymbols() returned " + std::to_string(count);
    }
    for (size_t idx = 0; idx < count; ++idx) {
      const Symbol *s = symtab.SymbolAtIndex(idx);
      if (!s)
        return "no symbol at index " + std::to_string(idx);
      if (s->GetName() == name)
        symbol = s;
    }
    break;
  }
  }
  if (!symbol)
    return "way " + std::to_string(way) + " didn't find " + name.GetString();
  if (symbol->GetName() != name)
    return "way " + std::to_string(way) + " found " +
           symbol->GetName().GetString() + " instead of " + name.GetString();
  // Loading the symbols more than once would add every symbol again.
  if (symtab.GetNumSymbols() != num_symbols)
    return "GetNumSymbols() returned " +
           std::to_string(symtab.GetNumSymbols()) + " after loading";
  return "";
}

/// A temporary object file from YAML, with an index cache of its own, so that
/// no other test's cache files are involved. It restores the settings when it
/// is destroyed.
class CachedSymbolsFile {
public:
  /// With \a cache_symbol_tables, the symbol table cache is enabled, so that
  /// the modules that MakeModule() makes load their symbols from it.
  explicit CachedSymbolsFile(bool cache_symbol_tables = true)
      : m_cache_symbol_tables(cache_symbol_tables) {}
  CachedSymbolsFile(const CachedSymbolsFile &) = delete;
  CachedSymbolsFile &operator=(const CachedSymbolsFile &) = delete;

  ~CachedSymbolsFile() {
    if (!m_cache_dir.empty()) {
      ModuleListProperties &properties =
          ModuleList::GetGlobalModuleListProperties();
      properties.SetLLDBIndexCachePath(m_saved_cache_path);
      if (m_cache_symbol_tables)
        SetSymbolTableCacheEnabled(m_saved_symbol_table_cache);
      llvm::sys::fs::remove_directories(m_cache_dir);
    }
    if (!m_path.empty())
      llvm::sys::fs::remove(m_path);
  }

  /// Write the object file, and make a first module from it, which parses its
  /// symbols, and saves them in the symbol table cache if it is enabled.
  llvm::Error CreateFromYaml(const std::string &yaml) {
    if (llvm::Error error = WriteFileWithIndexCache(yaml))
      return error;
    ModuleSP module_sp = MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    Symtab *symtab = objfile ? objfile->GetSymtab() : nullptr;
    if (!symtab)
      return llvm::createStringError("the first module has no symbol table");
    m_num_symbols = symtab->GetNumSymbols();
    return llvm::Error::success();
  }

  /// Make a Module of its own each time, so that its symbols are loaded again,
  /// from the cache if it is enabled.
  ModuleSP MakeModule() const {
    return std::make_shared<Module>(ModuleSpec(FileSpec(m_path)));
  }

  /// The number of symbols that loading a module's symbols produces.
  size_t GetNumSymbols() const { return m_num_symbols; }

  const std::string &GetPath() const { return m_path; }

  bool HasSymtabFile() const { return HasCacheFile("-symtab-"); }

  /// Return true if a file in the cache has \a kind in its name.  Only the
  /// file name is checked: the cache directory's own name has "-symtab-" in it.
  bool HasCacheFile(llvm::StringRef kind) const {
    std::error_code error;
    for (llvm::sys::fs::recursive_directory_iterator it(m_cache_dir, error),
         end;
         !error && it != end; it.increment(error))
      if (llvm::sys::path::filename(it->path()).contains(kind))
        return true;
    return false;
  }

protected:
  /// Write the object file to a temporary file, which MakeModule() makes its
  /// modules from, and point the index cache at a directory of its own.
  llvm::Error WriteFileWithIndexCache(const std::string &yaml) {
    llvm::Expected<TestFile> file = TestFile::fromYaml(yaml);
    if (!file)
      return file.takeError();
    llvm::Expected<llvm::sys::fs::TempFile> temp_file =
        file->writeToTemporaryFile();
    if (!temp_file)
      return temp_file.takeError();
    m_path = temp_file->TmpName;
    if (llvm::Error error = temp_file->keep())
      return error;

    // A cache of our own, so that no other test's cache files are involved.
    llvm::SmallString<128> cache_dir;
    if (std::error_code error = llvm::sys::fs::createUniqueDirectory(
            "lldb-symtab-cache", cache_dir))
      return llvm::errorCodeToError(error);
    m_cache_dir = std::string(cache_dir);
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    m_saved_cache_path = properties.GetLLDBIndexCachePath();
    m_saved_symbol_table_cache = properties.GetLLDBIndexCacheTypeSymtab();
    properties.SetLLDBIndexCachePath(FileSpec(m_cache_dir));
    if (m_cache_symbol_tables)
      SetSymbolTableCacheEnabled(true);
    return llvm::Error::success();
  }

  const std::string &GetCacheDir() const { return m_cache_dir; }

  size_t m_num_symbols = 0;

private:
  static void SetSymbolTableCacheEnabled(bool enabled) {
    llvm::consumeError(ModuleList::GetGlobalModuleListProperties()
                           .SetPropertyValue(nullptr, eVarSetOperationAssign,
                                             "lldb-index-cache.type.symtab",
                                             enabled ? "true" : "false")
                           .ToError());
  }

  std::string m_path;
  std::string m_cache_dir;
  FileSpec m_saved_cache_path;
  bool m_cache_symbol_tables = false;
  bool m_saved_symbol_table_cache = false;
};

/// A CachedSymbolsFile, by default a linked ELF shared library from
/// MakeSharedLibraryYaml(), whose index cache has the object file's Bloom
/// filter in it. SymtabTest::SetUp() turns Bloom filters off: this turns them
/// on, and restores the setting when it is destroyed.
///
/// The modules that MakeModule() makes find the Bloom filter and defer loading
/// their symbols.
class DeferredSymbolsFile : public CachedSymbolsFile {
public:
  /// With \a cache_symbol_tables, the symbol table cache is enabled too, so
  /// that the modules that MakeModule() makes load their symbols from it.
  explicit DeferredSymbolsFile(bool cache_symbol_tables = false)
      : CachedSymbolsFile(cache_symbol_tables) {}

  ~DeferredSymbolsFile() {
    if (m_enabled_bloom_filter)
      ModuleList::GetGlobalModuleListProperties()
          .SetLLDBIndexCacheTypeBloomFilter(m_saved_bloom_filter);
  }

  /// Writes the library, with \a num_functions functions, and caches its Bloom
  /// filters. With \a build_name_indexes false, the first module only loads
  /// its symbols, which doesn't save the filters.
  llvm::Error Create(uint32_t num_functions, bool build_name_indexes = true) {
    return CreateFromYaml(MakeSharedLibraryYaml(num_functions),
                          build_name_indexes);
  }

  /// Writes a library with a function for each of \a names, and caches its
  /// Bloom filters.
  llvm::Error Create(llvm::ArrayRef<std::string> names) {
    return CreateFromYaml(MakeSharedLibraryYaml(names));
  }

  /// Writes the object file and turns Bloom filters on.  Then a first module
  /// loads its symbols and, with \a build_name_indexes, builds its name
  /// indexes, which saves its Bloom filters.  With \a load_first_module false,
  /// there is no first module, so nothing has loaded the symbols and there
  /// are no cache files yet.
  llvm::Error CreateFromYaml(const std::string &yaml,
                             bool build_name_indexes = true,
                             bool load_first_module = true) {
    if (llvm::Error error = WriteFileWithIndexCache(yaml))
      return error;
    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    m_saved_bloom_filter = properties.GetLLDBIndexCacheTypeBloomFilter();
    m_enabled_bloom_filter = true;
    properties.SetLLDBIndexCacheTypeBloomFilter(true);
    if (!load_first_module)
      return llvm::Error::success();

    // With no Bloom filter in the cache yet, the first module loads its symbols
    // straight away. It saves its filter once the name indexes are built.
    ModuleSP module_sp = CachedSymbolsFile::MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    Symtab *symtab = objfile ? objfile->GetSymtab() : nullptr;
    if (!symtab || !symtab->AreSymbolsLoaded())
      return llvm::createStringError("the first module didn't load its "
                                     "symbols");
    if (build_name_indexes)
      symtab->PreloadSymbols();
    m_num_symbols = symtab->GetNumSymbols();
    return llvm::Error::success();
  }

  /// Returns a new module for the library, whose symbols the cached Bloom
  /// filter defers, or null if they weren't deferred.
  ModuleSP MakeModule() const {
    ModuleSP module_sp = CachedSymbolsFile::MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    Symtab *symtab = objfile ? objfile->GetSymtab() : nullptr;
    if (!symtab || symtab->AreSymbolsLoaded())
      return nullptr;
    return module_sp;
  }

  bool HasBloomFilterFile() const { return HasCacheFile("-bloomfilter-"); }

  /// Returns the sorted paths of the cache files whose names contain \a kind.
  std::vector<std::string> GetCacheFilePaths(llvm::StringRef kind) const {
    std::vector<std::string> paths;
    std::error_code error;
    for (llvm::sys::fs::recursive_directory_iterator it(GetCacheDir(), error),
         end;
         !error && it != end; it.increment(error))
      if (llvm::sys::path::filename(it->path()).contains(kind))
        paths.push_back(it->path());
    llvm::sort(paths);
    return paths;
  }

  /// Changes the number of symbols that the Bloom filter's cache file
  /// recorded, as in a filter that is out of date.
  llvm::Error SetRecordedNumSymbols(uint32_t num_symbols) const {
    return EditBloomFilterFile([&](std::string &bytes) -> llvm::Error {
      // The version, then the number of symbols, in the host's byte order.
      if (bytes.size() < 8)
        return llvm::createStringError("the Bloom filter file is too short");
      std::memcpy(bytes.data() + 4, &num_symbols, sizeof(num_symbols));
      return llvm::Error::success();
    });
  }

  /// Changes the flags that the Bloom filter's cache file recorded, as in a
  /// filter that is out of date. Bit 0 is whether there is a debug map, bit 1
  /// whether there are source files, bit 2 whether there are function starts
  /// and bit 3 whether a non-synthetic symbol contains the entry point, see
  /// kSymtabFlagHasDebugMap and the others in Symtab.cpp.
  llvm::Error SetRecordedFlags(uint32_t flags) const {
    return EditBloomFilterFile([&](std::string &bytes) -> llvm::Error {
      // The version, the number of symbols, then the flags, in the host's
      // byte order.
      if (bytes.size() < 12)
        return llvm::createStringError("the Bloom filter file is too short");
      std::memcpy(bytes.data() + 8, &flags, sizeof(flags));
      return llvm::Error::success();
    });
  }

private:
  llvm::Expected<std::string> GetBloomFilterFilePath() const {
    std::error_code error;
    for (llvm::sys::fs::recursive_directory_iterator it(GetCacheDir(), error),
         end;
         !error && it != end; it.increment(error))
      if (llvm::StringRef(it->path()).contains("-bloomfilter-"))
        return it->path();
    return llvm::createStringError("no Bloom filter file in the cache");
  }

public:
  /// Reads the Bloom filter's cache file, calls \a edit with its bytes, and
  /// writes them back if they changed.
  llvm::Error EditBloomFilterFile(
      llvm::function_ref<llvm::Error(std::string &bytes)> edit) const {
    llvm::Expected<std::string> path = GetBloomFilterFilePath();
    if (!path)
      return path.takeError();
    auto buffer = llvm::MemoryBuffer::getFile(*path);
    if (!buffer)
      return llvm::errorCodeToError(buffer.getError());
    const std::string original = (*buffer)->getBuffer().str();
    buffer->reset();
    std::string bytes = original;
    if (llvm::Error error = edit(bytes))
      return error;
    if (bytes == original)
      return llvm::Error::success();
    std::error_code error;
    llvm::raw_fd_ostream out(*path, error);
    if (error)
      return llvm::errorCodeToError(error);
    out << bytes;
    return llvm::Error::success();
  }

private:
  bool m_saved_bloom_filter = false;
  bool m_enabled_bloom_filter = false;
};
} // namespace

// A lookup only loads deferred symbols if the filter of an index that it
// searches might have the name, so a full name lookup of a C++ method name or
// an ObjC selector doesn't load them.
TEST_F(SymtabTest, TestOnlyTheSearchedNameIndexesFiltersAreChecked) {
  // Needed for the method names and selectors in the name indexes.
  SubsystemRAII<CPlusPlusLanguage, ObjCLanguage> languages;
  DeferredSymbolsFile file;
  const std::vector<std::string> names = {"_ZN1A6methodEv", "c_function",
                                          "-[A selector:]"};
  ASSERT_THAT_ERROR(file.Create(names), llvm::Succeeded());
  auto find = [](Symtab &symtab, const char *name, uint32_t name_type_mask) {
    SymbolContextList sc_list;
    symtab.FindFunctionSymbols(ConstString(name), name_type_mask, sc_list);
    return sc_list.GetSize();
  };

  // Each part loads the symbols, so each needs a new deferred module.
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab &symtab = *module_sp->GetObjectFile()->GetSymtab();
    EXPECT_EQ(symtab.FindFirstSymbolWithNameAndType(
                  ConstString("method"), eSymbolTypeAny, Symtab::eDebugAny,
                  Symtab::eVisibilityAny),
              nullptr);
    EXPECT_EQ(find(symtab, "method", eFunctionNameTypeFull), 0u);
    EXPECT_EQ(find(symtab, "selector:", eFunctionNameTypeFull), 0u);
    EXPECT_FALSE(symtab.AreSymbolsLoaded());

    EXPECT_EQ(find(symtab, "method", eFunctionNameTypeMethod), 1u);
    EXPECT_TRUE(symtab.AreSymbolsLoaded());
  }
  {
    // A base name lookup searches the full name index too, and "c_function" is
    // only a full name.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab &symtab = *module_sp->GetObjectFile()->GetSymtab();
    EXPECT_EQ(find(symtab, "selector:", eFunctionNameTypeBase), 0u);
    EXPECT_FALSE(symtab.AreSymbolsLoaded());
    EXPECT_EQ(find(symtab, "c_function", eFunctionNameTypeBase), 1u);
    EXPECT_TRUE(symtab.AreSymbolsLoaded());
  }
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab &symtab = *module_sp->GetObjectFile()->GetSymtab();
    EXPECT_EQ(find(symtab, "method", eFunctionNameTypeSelector), 0u);
    EXPECT_FALSE(symtab.AreSymbolsLoaded());
    EXPECT_EQ(find(symtab, "selector:", eFunctionNameTypeSelector), 1u);
    EXPECT_TRUE(symtab.AreSymbolsLoaded());
  }
}

// Module::FindFunctions() picks the names to look up and the indexes to search,
// and so the Bloom filters to check, through Module::LookupInfo: for
// "ns::A::method" it looks up the base name "method", for example. Whatever it
// picks, a deferred module must find what a loaded one finds.
TEST_F(SymtabTest, TestModuleFunctionLookupsWhenDeferred) {
  SubsystemRAII<CPlusPlusLanguage, ObjCLanguage> languages;
  DeferredSymbolsFile file;
  const std::vector<std::string> names = {"_ZN2ns1A6methodEv",
                                          "_ZN2ns8functionEi", "c_function",
                                          "-[A selector:]", "+[A classMethod]"};
  ASSERT_THAT_ERROR(file.Create(names), llvm::Succeeded());
  struct Lookup {
    const char *name;
    FunctionNameType type;
    bool present;
  };
  const Lookup lookups[] = {
      {"method", eFunctionNameTypeAuto, true},
      {"A::method", eFunctionNameTypeAuto, true},
      {"ns::A::method", eFunctionNameTypeAuto, true},
      {"_ZN2ns1A6methodEv", eFunctionNameTypeAuto, true},
      {"function", eFunctionNameTypeAuto, true},
      {"ns::function", eFunctionNameTypeAuto, true},
      {"c_function", eFunctionNameTypeAuto, true},
      {"selector:", eFunctionNameTypeAuto, true},
      {"-[A selector:]", eFunctionNameTypeAuto, true},
      {"classMethod", eFunctionNameTypeAuto, true},
      {"+[A classMethod]", eFunctionNameTypeAuto, true},
      {"method", eFunctionNameTypeMethod, true},
      {"function", eFunctionNameTypeBase, true},
      {"c_function", eFunctionNameTypeFull, true},
      {"selector:", eFunctionNameTypeSelector, true},
      {"_ZN2ns1A6methodEv", eFunctionNameTypeFull, true},
      {"B::method", eFunctionNameTypeAuto, false},
      {"other::function", eFunctionNameTypeAuto, false},
      {"-[B selector:]", eFunctionNameTypeAuto, false},
      {"no_such_function", eFunctionNameTypeAuto, false},
  };
  ModuleFunctionSearchOptions options;
  options.include_symbols = true;
  options.include_inlines = false;
  auto find = [&](Module &module, const Lookup &lookup) {
    SymbolContextList sc_list;
    module.FindFunctions(ConstString(lookup.name), CompilerDeclContext(),
                         lookup.type, options, sc_list);
    return sc_list.GetSize();
  };

  ModuleSP loaded_module_sp = file.MakeModule();
  ASSERT_TRUE(loaded_module_sp);
  loaded_module_sp->GetObjectFile()->GetSymtab()->LoadSymbolsIfDeferred();
  for (const Lookup &lookup : lookups) {
    SCOPED_TRACE(llvm::formatv("{0}, name type mask {1:x}", lookup.name,
                               uint32_t(lookup.type))
                     .str());
    const size_t expected = find(*loaded_module_sp, lookup);
    if (lookup.present)
      EXPECT_GT(expected, 0u);
    else
      EXPECT_EQ(expected, 0u);
    // A lookup may load the symbols, so each one gets a new deferred module.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    EXPECT_EQ(find(*module_sp, lookup), expected);
  }
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp);
  EXPECT_EQ(
      find(*module_sp, {"no_such_function", eFunctionNameTypeAuto, false}), 0u);
  EXPECT_FALSE(module_sp->GetObjectFile()->GetSymtab()->AreSymbolsLoaded());
}

// ELF symbol names can have a version, as in foo@@VERS_1.0, and the name
// indexes have them without it too.  A deferred module must find what a loaded
// one finds, with the version or without it.
TEST_F(SymtabTest, TestVersionedELFNameLookupsWhenDeferred) {
  SubsystemRAII<CPlusPlusLanguage> languages;
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(std::vector<std::string>{
                        "versioned_function@@VERS_1.0", "old_function@VERS_0.9",
                        "_ZN2ns8versionedEv@VERS_1.0"}),
                    llvm::Succeeded());
  const char *names[] = {"versioned_function",
                         "versioned_function@@VERS_1.0",
                         "old_function",
                         "old_function@VERS_0.9",
                         "_ZN2ns8versionedEv",
                         "_ZN2ns8versionedEv@VERS_1.0",
                         "versioned",
                         "ns::versioned",
                         "versioned_function@@VERS_2.0"};
  ModuleFunctionSearchOptions options;
  options.include_symbols = true;
  options.include_inlines = false;
  auto find_functions = [&](Module &module, const char *name) {
    SymbolContextList sc_list;
    module.FindFunctions(ConstString(name), CompilerDeclContext(),
                         eFunctionNameTypeAuto, options, sc_list);
    return sc_list.GetSize();
  };
  // The file addresses of the symbols that a symbol name lookup finds.
  auto find_symbols = [](Module &module, const char *name) {
    Symtab &symtab = *module.GetObjectFile()->GetSymtab();
    std::vector<uint32_t> indexes;
    symtab.AppendSymbolIndexesWithNameAndType(ConstString(name), eSymbolTypeAny,
                                              indexes);
    std::vector<addr_t> addresses;
    for (uint32_t index : indexes)
      addresses.push_back(symtab.SymbolAtIndex(index)->GetFileAddress());
    return addresses;
  };

  ModuleSP loaded_module_sp = file.MakeModule();
  ASSERT_TRUE(loaded_module_sp);
  loaded_module_sp->GetObjectFile()->GetSymtab()->LoadSymbolsIfDeferred();
  for (const char *name :
       {"versioned_function", "old_function", "_ZN2ns8versionedEv"}) {
    SCOPED_TRACE(name);
    EXPECT_GT(find_functions(*loaded_module_sp, name), 0u);
    EXPECT_EQ(find_symbols(*loaded_module_sp, name).size(), 1u);
  }
  for (const char *name : names) {
    SCOPED_TRACE(name);
    const size_t expected_functions = find_functions(*loaded_module_sp, name);
    const std::vector<addr_t> expected_symbols =
        find_symbols(*loaded_module_sp, name);
    // A lookup may load the symbols, so each one gets a new deferred module.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    EXPECT_EQ(find_functions(*module_sp, name), expected_functions);
    module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    EXPECT_EQ(find_symbols(*module_sp, name), expected_symbols);
  }
}

// Synthetic symbol names, like the one ObjectFileELF makes for an executable's
// entry point if no symbol contains it, are made from their addresses on demand
// and aren't in the Bloom filters. So a lookup of one can't be ruled out, and
// loads deferred symbols, even if there is no symbol at that address.
TEST_F(SymtabTest, TestSyntheticSymbolNameLookupLoadsTheSymbols) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x0000000000000042
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000000020
    Size:            0x0000000000000040
Symbols:
  - Name:            named_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x0000000000000020
    Size:            0x0000000000000010
...
)"),
                    llvm::Succeeded());
  auto find = [](Symtab &symtab, llvm::StringRef name) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString(name), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };

  std::string synthetic_name;
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    symtab->LoadSymbolsIfDeferred();
    Symbol *entry_symbol = symtab->FindSymbolAtFileAddress(0x42);
    ASSERT_NE(entry_symbol, nullptr);
    ASSERT_TRUE(entry_symbol->IsSyntheticWithAutoGeneratedName());
    synthetic_name = entry_symbol->GetName().GetString();
    ASSERT_TRUE(llvm::StringRef(synthetic_name)
                    .starts_with(Symbol::GetSyntheticSymbolPrefix()));
  }

  for (bool exists : {true, false}) {
    SCOPED_TRACE(exists ? "a symbol at the address" : "no symbol there");
    const std::string name =
        exists ? synthetic_name
               : (Symbol::GetSyntheticSymbolPrefix() + "dead").str();
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    Symbol *symbol = find(*symtab, name);
    EXPECT_EQ(symbol != nullptr, exists);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    std::optional<Symtab::DeferredLoadStats> stats =
        symtab->GetDeferredLoadStats();
    ASSERT_TRUE(stats);
    EXPECT_EQ(stats->matched_name, name);
  }

  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp);
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  EXPECT_EQ(find(*symtab, "no_such_function"), nullptr);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
}

namespace {
/// A symbol file whose AddOrModifySymbols() loads deferred symbols and adds
/// none.
class SymbolFileLoadingSymbols : public SymbolFileSymtab {
public:
  using SymbolFileSymtab::SymbolFileSymtab;
  bool AddOrModifySymbols(Symtab &symtab) override {
    symtab.LoadSymbolsIfDeferred();
    return false;
  }
};
} // namespace

// A Bloom filter whose recorded number of symbols doesn't match the loaded
// symbols, e.g. one built by an LLDB that parses the file differently, is
// replaced when they are loaded, or every later session would use it again.
TEST_F(SymtabTest, TestOutOfDateBloomFilterIsReplaced) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  const size_t num_symbols = file.GetNumSymbols();
  ASSERT_GT(num_symbols, 1u);
  ASSERT_THAT_ERROR(file.SetRecordedNumSymbols(num_symbols - 1),
                    llvm::Succeeded());
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    ObjectFile *objfile = module_sp->GetObjectFile();
    EXPECT_EQ(objfile->GetSymtab()->GetNumSymbols(), num_symbols - 1);
    // The symbol file's AddOrModifySymbols() loads one more symbol than the
    // filter recorded, which GetSymtab() must not count as one it added.
    SymbolFileLoadingSymbols symbol_file(objfile->shared_from_this());
    Symtab *symtab = symbol_file.GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
    EXPECT_FALSE(symtab->GetState() & eSymtabStateSymbolFileAddedSymbols);
    // The new filter is saved once the name indexes are built.
    symtab->PreloadSymbols();
  }
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "the new filter should defer loading the symbols";
  EXPECT_EQ(module_sp->GetObjectFile()->GetSymtab()->GetNumSymbols(),
            num_symbols);
}

// SaveToCache() loads deferred symbols first, and Decode() refuses to add
// symbols to a symbol table whose symbols are deferred, as loading them would
// add them again.
TEST_F(SymtabTest, TestCacheMethodsRespectDeferral) {
  DeferredSymbolsFile file(/*cache_symbol_tables=*/true);
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  const size_t num_symbols = file.GetNumSymbols();

  ModuleSP saved_module_sp = file.MakeModule();
  ASSERT_TRUE(saved_module_sp)
      << "loading the symbols should have been deferred";
  Symtab *saved = saved_module_sp->GetObjectFile()->GetSymtab();
  saved->SaveToCache();
  EXPECT_TRUE(saved->AreSymbolsLoaded());
  EXPECT_EQ(saved->GetNumSymbols(), num_symbols);
  // SaveToCache() built the name indexes, which Encode() needs.
  DataEncoder encoder(endian::InlHostByteOrder(), /*addr_size=*/8);
  ASSERT_TRUE(saved->Encode(encoder));
  const llvm::ArrayRef<uint8_t> bytes = encoder.GetData();

  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  DataExtractor data(bytes.data(), bytes.size(), endian::InlHostByteOrder(),
                     /*addr_size=*/8);
  offset_t offset = 0;
  EXPECT_FALSE(symtab->Decode(data, &offset));
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  symtab->LoadSymbolsIfDeferred();
  EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
}

// A Bloom filter cache file that can't be decoded doesn't defer loading the
// symbols. That includes one with another version, which only corruption gives,
// as the versions are in the cache key too. The file is removed, as
// SetCachedData() never replaces a file, so that a new one is saved once the
// name indexes are built.
TEST_F(SymtabTest, TestUndecodableBloomFilterIsReplaced) {
  // Each removal is logged, with the reason.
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
  // Sets the uint32_t at \a offset in the host's byte order, which the file
  // uses, to \a get_value(its value).
  auto edit_u32 =
      [](std::string &bytes, size_t offset,
         std::function<uint32_t(uint32_t)> get_value) -> llvm::Error {
    if (offset == std::string::npos || bytes.size() < offset + 4)
      return llvm::createStringError("the Bloom filter file is too short");
    uint32_t value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    value = get_value(value);
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
    return llvm::Error::success();
  };
  // Each encoded filter starts with "BLMF", its format version, its number of
  // hashes and its number of words, see BloomFilter::Encode().
  auto first_filter = [](const std::string &bytes) {
    return bytes.find("BLMF");
  };
  auto plus = [](size_t offset, size_t n) {
    return offset == std::string::npos ? offset : offset + n;
  };
  struct Corruption {
    const char *what;
    std::function<llvm::Error(std::string &)> edit;
  };
  const Corruption corruptions[] = {
      {"the cache file's version",
       [&](std::string &bytes) -> llvm::Error {
         return edit_u32(bytes, 0, [](uint32_t v) { return v + 1; });
       }},
      {"a truncated header",
       [](std::string &bytes) -> llvm::Error {
         bytes.resize(6);
         return llvm::Error::success();
       }},
      {"a filter's identifier",
       [&](std::string &bytes) -> llvm::Error {
         const size_t offset = first_filter(bytes);
         if (offset == std::string::npos)
           return llvm::createStringError("no filter in the file");
         bytes[offset + 3] = 'X';
         return llvm::Error::success();
       }},
      {"a filter's format version",
       [&](std::string &bytes) -> llvm::Error {
         return edit_u32(bytes, plus(first_filter(bytes), 4),
                         [](uint32_t v) { return v + 1; });
       }},
      {"a filter with no hashes",
       [&](std::string &bytes) -> llvm::Error {
         return edit_u32(bytes, plus(first_filter(bytes), 8),
                         [](uint32_t) { return 0u; });
       }},
      {"a filter with too many words",
       [&](std::string &bytes) -> llvm::Error {
         return edit_u32(bytes, plus(first_filter(bytes), 12),
                         [](uint32_t) { return UINT32_MAX; });
       }},
      {"a truncated filter",
       [](std::string &bytes) -> llvm::Error {
         if (bytes.size() < 8)
           return llvm::createStringError("the Bloom filter file is too short");
         bytes.resize(bytes.size() - 8);
         return llvm::Error::success();
       }},
  };
  for (const Corruption &corruption : corruptions) {
    SCOPED_TRACE(corruption.what);
    DeferredSymbolsFile file;
    ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
    ASSERT_THAT_ERROR(file.EditBloomFilterFile(corruption.edit),
                      llvm::Succeeded());
    log_text.clear();
    {
      auto module_sp =
          std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
      Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
      ASSERT_NE(symtab, nullptr);
      EXPECT_TRUE(symtab->AreSymbolsLoaded())
          << "the filter should not defer loading the symbols";
      EXPECT_EQ(symtab->GetNumSymbols(), file.GetNumSymbols());
      EXPECT_FALSE(file.HasBloomFilterFile())
          << "the filter should have been removed";
      EXPECT_TRUE(llvm::StringRef(log_text).contains(
          "removing it so that it is replaced"))
          << log_text;
      // The new filter is saved once the name indexes are built.
      symtab->PreloadSymbols();
      EXPECT_TRUE(file.HasBloomFilterFile());
    }
    EXPECT_TRUE(file.MakeModule())
        << "the new filter should defer loading the symbols";
  }
}

// While loading is deferred, the flags that the Bloom filter's cache file
// recorded answer HasDebugMap(), HasSourceFiles(), HasFunctionStarts() and
// EntryPointHasNonSyntheticSymbol(). Like the number of symbols, they are
// checked when the symbols are loaded, and a filter whose flags don't match
// is replaced.
TEST_F(SymtabTest, TestBloomFilterWithWrongFlagsIsReplaced) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  const size_t num_symbols = file.GetNumSymbols();
  // An ELF shared library has no debug map, record that it has one.
  ASSERT_THAT_ERROR(file.SetRecordedFlags(1u << 0), llvm::Succeeded());
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    // Until the symbols are loaded, the flags come from the file.
    EXPECT_TRUE(symtab->HasDebugMap());
    EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
    symtab->LoadSymbolsIfDeferred();
    EXPECT_FALSE(symtab->HasDebugMap());
    EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
    // The new filter is saved once the name indexes are built.
    symtab->PreloadSymbols();
  }
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "the new filter should defer loading the symbols";
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_FALSE(symtab->HasDebugMap());
}

// A filter that is out of date is removed from the cache that it was loaded
// from, not from the one that the settings name when the symbols are loaded:
// if the cache's path changes, or Bloom filters are turned off, in between,
// the next session with the old settings would use it again.
TEST_F(SymtabTest, TestOutOfDateBloomFilterIsRemovedFromItsOwnCache) {
  for (bool turn_off_bloom_filters : {false, true}) {
    SCOPED_TRACE(turn_off_bloom_filters ? "Bloom filters turned off"
                                        : "another cache path");
    DeferredSymbolsFile file;
    ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
    // An ELF shared library has no debug map, record that it has one.
    ASSERT_THAT_ERROR(file.SetRecordedFlags(1u << 0), llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);

    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    llvm::SmallString<128> other_dir;
    ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("lldb-other-index-cache",
                                                      other_dir));
    llvm::scope_exit remove_other_dir(
        [&] { llvm::sys::fs::remove_directories(other_dir); });
    if (turn_off_bloom_filters)
      properties.SetLLDBIndexCacheTypeBloomFilter(false);
    else
      properties.SetLLDBIndexCachePath(FileSpec(other_dir));
    // The settings are restored when file is destroyed.
    symtab->LoadSymbolsIfDeferred();
    EXPECT_FALSE(file.HasBloomFilterFile())
        << "the filter should have been removed from the cache it came from";
  }
}

namespace {
/// A symbol file that adds a symbol, and checks from another thread whether
/// the symbol table's mutex is locked while it does.  The mutex is recursive,
/// so a try_lock on this thread would always succeed.
class SymbolFileCheckingSymtabMutex : public SymbolFileSymtab {
public:
  using SymbolFileSymtab::SymbolFileSymtab;
  bool AddOrModifySymbols(Symtab &symtab) override {
    m_symtab_mutex_was_locked = !std::async(std::launch::async, [&symtab] {
                                   std::unique_lock<std::recursive_mutex> lock(
                                       symtab.GetMutex(), std::try_to_lock);
                                   return lock.owns_lock();
                                 }).get();
    symtab.AddSymbol(MakeCodeSymbol(1000, "added_function"));
    return true;
  }
  std::optional<bool> m_symtab_mutex_was_locked;
};
} // namespace

// AddSymbol() doesn't lock the symbol table's mutex, and other threads can use
// the symbol table through ObjectFile::GetSymtab(), so
// SymbolFileCommon::GetSymtab() must lock it while the symbol file adds its
// symbols.
TEST_F(SymtabTest, TestSymbolFileAddsSymbolsWithTheSymtabMutexLocked) {
  llvm::Expected<TestFile> file = TestFile::fromYaml(MakeSharedLibraryYaml(3));
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  SymbolFileCheckingSymtabMutex symbol_file(objfile->shared_from_this());
  Symtab *symtab = symbol_file.GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_EQ(symbol_file.m_symtab_mutex_was_locked, true);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateSymbolFileAddedSymbols);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("added_function"), eSymbolTypeAny,
                Symtab::eDebugAny, Symtab::eVisibilityAny),
            nullptr);
}

// A deferred load records what it cost, and where and why it happened, for
// "statistics dump".
TEST_F(SymtabTest, TestDeferredLoadStats) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    std::optional<Symtab::DeferredLoadStats> stats =
        symtab->GetDeferredLoadStats();
    ASSERT_TRUE(stats);
    EXPECT_FALSE(stats->loaded);

    // A name lookup that the filter can't rule out.
    EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                  ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                  Symtab::eVisibilityAny),
              nullptr);
    stats = symtab->GetDeferredLoadStats();
    ASSERT_TRUE(stats);
    EXPECT_TRUE(stats->loaded);
    EXPECT_EQ(stats->reason, "PrepareForNameLookup");
    EXPECT_EQ(stats->matched_name, "function_3");
    EXPECT_GE(stats->time, stats->lock_wait_time);
    EXPECT_GE(stats->lock_wait_time, 0.0);
    EXPECT_FALSE(stats->thread.empty());
    // The lookup built the name indexes. With the symbol table cache off,
    // loading the symbols didn't.
    EXPECT_GT(stats->index_time, 0.0);
  }
  {
    // Anything else that needs the symbols, like an address lookup.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    EXPECT_NE(symtab->FindSymbolContainingFileAddress(0x1004), nullptr);
    std::optional<Symtab::DeferredLoadStats> stats =
        symtab->GetDeferredLoadStats();
    ASSERT_TRUE(stats);
    EXPECT_TRUE(stats->loaded);
    EXPECT_EQ(stats->reason, "FindSymbolContainingFileAddress");
    EXPECT_TRUE(stats->matched_name.empty());
    // An address lookup doesn't need the name indexes.
    EXPECT_EQ(stats->index_time, 0.0);
    // Until a name lookup builds them.
    EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                  ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                  Symtab::eVisibilityAny),
              nullptr);
    stats = symtab->GetDeferredLoadStats();
    ASSERT_TRUE(stats);
    EXPECT_GT(stats->index_time, 0.0);
  }
  {
    // LoadSymbolsIfDeferred() gives its caller as the reason.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    ObjectFile *objfile = module_sp->GetObjectFile();
    SymbolFileLoadingSymbols symbol_file(objfile->shared_from_this());
    Symtab *symtab = symbol_file.GetSymtab();
    ASSERT_NE(symtab, nullptr);
    std::optional<Symtab::DeferredLoadStats> stats =
        symtab->GetDeferredLoadStats();
    ASSERT_TRUE(stats);
    EXPECT_TRUE(stats->loaded);
    EXPECT_EQ(stats->reason, "AddOrModifySymbols");
  }
  // A symbol table that was never deferred has none.
  ModuleListProperties &properties =
      ModuleList::GetGlobalModuleListProperties();
  ASSERT_TRUE(properties.SetLLDBIndexCacheTypeBloomFilter(false));
  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  ASSERT_TRUE(properties.SetLLDBIndexCacheTypeBloomFilter(true));
  ASSERT_NE(symtab, nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_FALSE(symtab->GetDeferredLoadStats());
}

// Only the first build of the name indexes after the load counts as the
// deferred load's index time. Loading from the symbol table cache builds them,
// and a symbol file that then adds symbols makes the next lookup build them
// again, which isn't a cost of the load.
TEST_F(SymtabTest, TestDeferredLoadIndexTimeOnlyCountsTheFirstBuild) {
  DeferredSymbolsFile file(/*cache_symbol_tables=*/true);
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  SymbolFileCheckingSymtabMutex symbol_file(
      module_sp->GetObjectFile()->shared_from_this());
  Symtab *symtab = symbol_file.GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateSymbolFileAddedSymbols);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  std::optional<Symtab::DeferredLoadStats> stats =
      symtab->GetDeferredLoadStats();
  ASSERT_TRUE(stats);
  EXPECT_TRUE(stats->loaded);
  EXPECT_EQ(stats->index_time, 0.0);
}

// A Wasm symbol table parsed again after ObjectFile::ClearSymtab() has the
// same symbols as the first one.  The sections are created only once, so this
// fails if the symbols are built along with them and handed to the first
// symbol table.
TEST_F(SymtabTest, TestWasmSymbolTableCanBeParsedAgain) {
  SubsystemRAII<wasm::ObjectFileWasm> plugins;
  llvm::Expected<TestFile> file = TestFile::fromYaml(R"(
--- !WASM
FileHeader:
  Version: 0x1
Sections:
  - Type: TYPE
    Signatures:
      - Index: 0
        ParamTypes: []
        ReturnTypes:
          - I32
  - Type: FUNCTION
    FunctionTypes: [ 0 ]
  - Type: GLOBAL
    Globals:
      - Index: 0
        Type: I32
        Mutable: false
        InitExpr:
          Opcode: I32_CONST
          Value: 42
  - Type: CODE
    Functions:
      - Index: 0
        Locals: []
        Body: 412A0F0B
  - Type: CUSTOM
    Name: name
    FunctionNames:
      - Index: 0
        Name: get_42
    GlobalNames:
      - Index: 0
        Name: g_answer
...
)");
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  auto find = [](Symtab &symtab, const char *name) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString(name), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };
  for (int parse = 0; parse < 2; ++parse) {
    SCOPED_TRACE(parse == 0 ? "first parse" : "parsed again");
    if (parse)
      objfile->ClearSymtab();
    Symtab *symtab = objfile->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_EQ(symtab->GetNumSymbols(), 2u);
    EXPECT_NE(find(*symtab, "get_42"), nullptr);
    EXPECT_NE(find(*symtab, "g_answer"), nullptr);
  }
}

// An arm64 Mach-O dylib with four symbols, three of them in __text, and
// neither LC_FUNCTION_STARTS nor eh_frame, like a stripped binary. It
// re-exports two libraries, one by an @rpath path.
constexpr llvm::StringLiteral kMachODylibYAML = R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x6
  ncmds:           7
  sizeofcmds:      456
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
    uuid:            6B5E2D5F-1C5A-4F8D-AF47-3D8BE3F2C4A1
  - cmd:             LC_REEXPORT_DYLIB
    cmdsize:         56
    dylib:
      name:            24
      timestamp:       0
      current_version: 0
      compatibility_version: 0
    Content:         '/usr/lib/libreexported.dylib'
    ZeroPadBytes:    3
  - cmd:             LC_REEXPORT_DYLIB
    cmdsize:         48
    dylib:
      name:            24
      timestamp:       0
      current_version: 0
      compatibility_version: 0
    Content:         '@rpath/libother.dylib'
    ZeroPadBytes:    2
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

// A Mach-O dylib whose symbol table has a debug map (an N_OSO entry) and source
// files (N_SO entries).
constexpr llvm::StringLiteral kMachODebugMapYAML = R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x6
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
    filesize:        200
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          16384
    nsyms:           8
    stroff:          16512
    strsize:         72
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       4
    iextdefsym:      4
    nextdefsym:      4
    iundefsym:       8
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
    uuid:            3C1F7A2E-9B4D-4E6A-8F21-5D0C7B9E1A44
LinkEditData:
  NameList:
    - n_strx:          38
      n_type:          0x64
      n_sect:          0
      n_desc:          0
      n_value:         0
    - n_strx:          44
      n_type:          0x64
      n_sect:          0
      n_desc:          0
      n_value:         0
    - n_strx:          51
      n_type:          0x66
      n_sect:          3
      n_desc:          1
      n_value:         0
    - n_strx:          1
      n_type:          0x64
      n_sect:          1
      n_desc:          0
      n_value:         0x100003F20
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
    - '/tmp/'
    - main.c
    - '/tmp/main.o'
    - ''
    - ''
    - ''
    - ''
    - ''
    - ''
    - ''
    - ''
    - ''
...
)";

// While loading the symbols is deferred, HasDebugMap() and HasSourceFiles()
// answer with what the Bloom filter's cache file recorded, which must match the
// loaded symbols. SymbolFileDWARFDebugMap only looks for the .o files if
// HasDebugMap() says there is a debug map, so with a wrong answer, a binary
// without a dSYM would have no debug info.
TEST_F(SymtabTest, TestDeferredDebugMapAndSourceFiles) {
  struct Case {
    const char *what;
    std::string yaml;
    bool has_debug_map;
    bool has_source_files;
  };
  const Case cases[] = {
      {"Mach-O with a debug map", kMachODebugMapYAML.str(), true, true},
      {"ELF without either", MakeSharedLibraryYaml(/*num_functions=*/3), false,
       false},
  };
  for (const Case &c : cases) {
    for (bool cache_symbol_tables : {false, true}) {
      SCOPED_TRACE(llvm::formatv("{0}, {1}", c.what,
                                 cache_symbol_tables ? "symbol table cache"
                                                     : "no symbol table cache")
                       .str());
      DeferredSymbolsFile file(cache_symbol_tables);
      ASSERT_THAT_ERROR(file.CreateFromYaml(c.yaml), llvm::Succeeded());
      ModuleSP module_sp = file.MakeModule();
      ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
      Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
      EXPECT_EQ(symtab->HasDebugMap(), c.has_debug_map);
      EXPECT_EQ(symtab->HasSourceFiles(), c.has_source_files);
      EXPECT_FALSE(symtab->AreSymbolsLoaded());
      symtab->LoadSymbolsIfDeferred();
      EXPECT_EQ(symtab->HasDebugMap(), c.has_debug_map);
      EXPECT_EQ(symtab->HasSourceFiles(), c.has_source_files);
      EXPECT_EQ(symtab->GetNumSymbols(), file.GetNumSymbols());
    }
  }
}

// Test that a Mach-O dylib's re-exported libraries are known when its symbols
// come from the symbol table cache, where ParseSymtab() doesn't run.
// Symbol::ResolveReExportedSymbol() needs them.
TEST_F(SymtabTest, TestMachOReExportedLibrariesDontNeedTheSymbols) {
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "parsed");
    CachedSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kMachODylibYAML.str()),
                      llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    ASSERT_NE(objfile, nullptr);
    Symtab *symtab = objfile->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_EQ((symtab->GetState() & eSymtabStateLoadedFromCache) != 0,
              cache_symbol_tables);
    FileSpecList reexported = objfile->GetReExportedLibraries();
    ASSERT_EQ(reexported.GetSize(), 2u);
    // A Mach-O path has forward slashes, also on Windows.
    EXPECT_EQ(reexported.GetFileSpecAtIndex(0).GetPath(/*denormalize=*/false),
              "/usr/lib/libreexported.dylib");
    // Like the other dependent libraries, without an @rpath directory.
    EXPECT_EQ(reexported.GetFileSpecAtIndex(1).GetPath(), "libother.dylib");
  }
}

// ObjectFileMachO reads the re-exported libraries from the load commands, as
// the symbols aren't parsed while loading them is deferred, or when they come
// from the symbol table cache. Symbol::ResolveReExportedSymbol() needs them
// after a name lookup that the Bloom filter rules out without loading anything.
TEST_F(SymtabTest, TestMachOReExportedLibrariesDontNeedTheSymbolsWhenDeferred) {
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "deferred");
    DeferredSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kMachODylibYAML.str()),
                      llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    ObjectFile *objfile = module_sp->GetObjectFile();
    Symtab *symtab = objfile->GetSymtab();
    if (cache_symbol_tables) {
      symtab->LoadSymbolsIfDeferred();
      EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
    }
    FileSpecList reexported = objfile->GetReExportedLibraries();
    ASSERT_EQ(reexported.GetSize(), 2u);
    EXPECT_EQ(reexported.GetFileSpecAtIndex(0).GetPath(/*denormalize=*/false),
              "/usr/lib/libreexported.dylib");
    // Like the other dependent libraries, without an @rpath directory.
    EXPECT_EQ(reexported.GetFileSpecAtIndex(1).GetPath(), "libother.dylib");
    EXPECT_EQ(symtab->AreSymbolsLoaded(), cache_symbol_tables);
  }
}

// Test that a Mach-O binary without function starts, which lldb takes to be
// stripped, gets no assembly emulation unwind plans when its symbols come from
// the symbol table cache, as when they are parsed.  False is also what
// HasFunctionStarts() would give if the cache lost the flag, so this binary
// can't show that a true flag is kept.
TEST_F(SymtabTest, TestMachOHasFunctionStartsIsSavedWithTheSymbols) {
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "parsed");
    CachedSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kMachODylibYAML.str()),
                      llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    ASSERT_NE(objfile, nullptr);
    Symtab *symtab = objfile->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_EQ((symtab->GetState() & eSymtabStateLoadedFromCache) != 0,
              cache_symbol_tables);
    EXPECT_FALSE(symtab->HasFunctionStarts());
    EXPECT_FALSE(objfile->AllowAssemblyEmulationUnwindPlans());
  }
}

// ObjectFileMachO doesn't allow assembly emulation unwind plans for a stripped
// binary without function starts. That is found when the symbols are parsed,
// and saved with them, so it is known while loading them is deferred and when
// they come from the symbol table cache.
TEST_F(SymtabTest,
       TestMachOHasFunctionStartsIsSavedWithTheSymbolsWhenDeferred) {
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "deferred");
    DeferredSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kMachODylibYAML.str()),
                      llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    ObjectFile *objfile = module_sp->GetObjectFile();
    Symtab *symtab = objfile->GetSymtab();
    // The Bloom filter's cache file knows, without loading the symbols.
    EXPECT_FALSE(objfile->AllowAssemblyEmulationUnwindPlans());
    EXPECT_FALSE(symtab->AreSymbolsLoaded());
    // And so do the symbols, wherever they come from.
    symtab->LoadSymbolsIfDeferred();
    EXPECT_EQ((symtab->GetState() & eSymtabStateLoadedFromCache) != 0,
              cache_symbol_tables);
    EXPECT_FALSE(symtab->HasFunctionStarts());
    EXPECT_FALSE(objfile->AllowAssemblyEmulationUnwindPlans());
  }
}

// A Mach-O binary has function starts if it has LC_FUNCTION_STARTS or eh_frame,
// whether the symbols are parsed, come from the symbol table cache, or are
// deferred.  Without them, ObjectFileMachO assumes that a user process binary
// was stripped, and doesn't allow assembly emulation unwind plans.  It doesn't
// assume that for other kinds of binaries, like raw images: kernels, kexts and
// bare board binaries may not have function starts.
TEST_F(SymtabTest, TestMachOFunctionStartsAndAssemblyEmulation) {
  auto replace_once = [](std::string &yaml, llvm::StringRef from,
                         llvm::StringRef to) {
    size_t pos = yaml.find(from.str());
    ASSERT_NE(pos, std::string::npos) << from.str();
    yaml.replace(pos, from.size(), to.str());
  };
  // The dylib with an LC_FUNCTION_STARTS for its first two functions, before
  // the symbol table in __LINKEDIT.
  std::string with_function_starts = kMachODylibYAML.str();
  replace_once(with_function_starts, "ncmds:           7",
               "ncmds:           8");
  replace_once(with_function_starts, "sizeofcmds:      456",
               "sizeofcmds:      472");
  replace_once(with_function_starts, "filesize:        104",
               "filesize:        112");
  replace_once(with_function_starts, "symoff:          16384",
               "symoff:          16392");
  replace_once(with_function_starts, "stroff:          16448",
               "stroff:          16456");
  replace_once(with_function_starts, "    strsize:         40\n",
               "    strsize:         40\n"
               "  - cmd:             LC_FUNCTION_STARTS\n"
               "    cmdsize:         16\n"
               "    dataoff:         16384\n"
               "    datasize:        8\n");
  replace_once(with_function_starts, "LinkEditData:\n",
               "LinkEditData:\n  FunctionStarts:  [ 0x3F00, 0x3F08 ]\n");
  // The dylib without them as a raw image (MH_PRELOAD).
  std::string raw_image = kMachODylibYAML.str();
  replace_once(raw_image, "filetype:        0x6", "filetype:        0x5");

  struct TestCase {
    const char *name;
    std::string yaml;
    bool has_function_starts;
    bool allow_assembly_emulation;
  };
  const TestCase test_cases[] = {
      {"user binary without function starts", kMachODylibYAML.str(), false,
       false},
      {"user binary with function starts", with_function_starts, true, true},
      {"raw image without function starts", raw_image, false, true},
  };
  for (const TestCase &test_case : test_cases) {
    for (bool cache_symbol_tables : {false, true}) {
      SCOPED_TRACE(std::string(test_case.name) + (cache_symbol_tables
                                                      ? ", symbol table cache"
                                                      : ", deferred"));
      DeferredSymbolsFile file(cache_symbol_tables);
      ASSERT_THAT_ERROR(file.CreateFromYaml(test_case.yaml), llvm::Succeeded());
      ModuleSP module_sp = file.MakeModule();
      ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
      ObjectFile *objfile = module_sp->GetObjectFile();
      Symtab *symtab = objfile->GetSymtab();
      ASSERT_NE(symtab, nullptr);
      // The Bloom filter's cache file knows, without loading the symbols.
      EXPECT_FALSE(symtab->AreSymbolsLoaded());
      EXPECT_EQ(symtab->HasFunctionStarts(), test_case.has_function_starts);
      EXPECT_EQ(objfile->AllowAssemblyEmulationUnwindPlans(),
                test_case.allow_assembly_emulation);
      symtab->LoadSymbolsIfDeferred();
      EXPECT_EQ((symtab->GetState() & eSymtabStateLoadedFromCache) != 0,
                cache_symbol_tables);
      EXPECT_EQ(symtab->HasFunctionStarts(), test_case.has_function_starts);
      EXPECT_EQ(objfile->AllowAssemblyEmulationUnwindPlans(),
                test_case.allow_assembly_emulation);
    }
  }
}

// Test that a Mach-O binary without LC_SYMTAB, which has no symbols to parse,
// has function starts if it has a nonzero size LC_FUNCTION_STARTS.
TEST_F(SymtabTest, TestMachOFunctionStartsWithoutASymbolTable) {
  // The dylib without LC_SYMTAB, and with an LC_FUNCTION_STARTS of the given
  // size, if any.
  auto make_yaml = [](std::optional<unsigned> function_starts_size) {
    std::string yaml = kMachODylibYAML.str();
    auto replace_once = [&yaml](llvm::StringRef from, llvm::StringRef to) {
      size_t pos = yaml.find(from.str());
      ASSERT_NE(pos, std::string::npos) << from.str();
      yaml.replace(pos, from.size(), to.str());
    };
    replace_once("  - cmd:             LC_SYMTAB\n"
                 "    cmdsize:         24\n"
                 "    symoff:          16384\n"
                 "    nsyms:           4\n"
                 "    stroff:          16448\n"
                 "    strsize:         40\n",
                 function_starts_size
                     ? "  - cmd:             LC_FUNCTION_STARTS\n"
                       "    cmdsize:         16\n"
                       "    dataoff:         16384\n"
                       "    datasize:        " +
                           std::to_string(*function_starts_size) + "\n"
                     : "");
    // LC_SYMTAB is 24 bytes and LC_FUNCTION_STARTS 16.
    if (function_starts_size) {
      replace_once("sizeofcmds:      456", "sizeofcmds:      448");
    } else {
      replace_once("sizeofcmds:      456", "sizeofcmds:      432");
      replace_once("ncmds:           7", "ncmds:           6");
    }
    return yaml;
  };
  struct TestCase {
    const char *name;
    std::string yaml;
    bool has_function_starts;
    bool allow_assembly_emulation;
  };
  const TestCase test_cases[] = {
      {"no LC_FUNCTION_STARTS", make_yaml(std::nullopt), false, false},
      {"an empty LC_FUNCTION_STARTS", make_yaml(0), false, false},
      {"LC_FUNCTION_STARTS", make_yaml(8), true, true},
  };
  for (const TestCase &test_case : test_cases) {
    SCOPED_TRACE(test_case.name);
    CachedSymbolsFile file(/*cache_symbol_tables=*/false);
    ASSERT_THAT_ERROR(file.CreateFromYaml(test_case.yaml), llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    ASSERT_NE(objfile, nullptr);
    Symtab *symtab = objfile->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_EQ(symtab->GetNumSymbols(), 0u);
    EXPECT_EQ(symtab->HasFunctionStarts(), test_case.has_function_starts);
    EXPECT_EQ(objfile->AllowAssemblyEmulationUnwindPlans(),
              test_case.allow_assembly_emulation);
  }
}

// Test that ObjectFileMachO::GetUUID() doesn't wait for the module's mutex.
// Creating the symbol table calls it, for the cache signature, with the symbol
// table's mutex locked, and threads that hold the module's mutex wait for the
// symbol table's.
TEST_F(SymtabTest, TestMachOGetUUIDDoesntLockTheModule) {
  llvm::Expected<TestFile> file = TestFile::fromYaml(kMachODylibYAML);
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  const UUID expected = objfile->GetUUID();
  ASSERT_TRUE(expected.IsValid());

  std::mutex mutex;
  std::condition_variable cv;
  bool locked = false;
  bool release = false;
  std::thread holder([&] {
    std::lock_guard<std::recursive_mutex> module_guard(module_sp->GetMutex());
    std::unique_lock<std::mutex> lock(mutex);
    locked = true;
    cv.notify_all();
    cv.wait(lock, [&] { return release; });
  });
  {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait(lock, [&] { return locked; });
  }
  std::future<UUID> uuid =
      std::async(std::launch::async, [&] { return objfile->GetUUID(); });
  // GetUUID() returns right away unless it waits for the module's mutex, which
  // the holder keeps until after this.  The wait only bounds that deadlock, so
  // make it long enough that a slow, loaded machine can't fail.
  const bool finished =
      uuid.wait_for(std::chrono::minutes(5)) == std::future_status::ready;
  {
    std::lock_guard<std::mutex> lock(mutex);
    release = true;
  }
  cv.notify_all();
  holder.join();
  EXPECT_TRUE(finished)
      << "GetUUID() waited for the mutex that another thread holds";
  if (finished)
    EXPECT_EQ(uuid.get(), expected);
}

// A 32-bit Arm ELF shared library with an Arm function, then a Thumb function
// with a literal pool. The mapping symbols, $a, $t and $d, give the address
// classes. LLDB doesn't keep them as symbols.
constexpr llvm::StringLiteral kArmELFYAML = R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_DYN
  Machine:         EM_ARM
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x4
    Size:            0x30
Symbols:
  - Name:            '$a'
    Section:         .text
    Value:           0x1000
  - Name:            '$t'
    Section:         .text
    Value:           0x1010
  - Name:            '$d'
    Section:         .text
    Value:           0x1020
  - Name:            arm_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1000
    Size:            0x10
  - Name:            thumb_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1011
    Size:            0x20
...
)";

// Test that ObjectFileELF's address classes are right when the symbols come
// from the symbol table cache, where ParseSymtab() doesn't collect them.
// Without those address classes all of the code would be eCode, and Thumb code
// would get Arm breakpoints.
TEST_F(SymtabTest, TestELFAddressClassesDontNeedParsedSymbols) {
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "parsed");
    CachedSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kArmELFYAML.str()),
                      llvm::Succeeded());
    ModuleSP module_sp = file.MakeModule();
    ObjectFile *objfile = module_sp->GetObjectFile();
    ASSERT_NE(objfile, nullptr);
    Symtab *symtab = objfile->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_EQ((symtab->GetState() & eSymtabStateLoadedFromCache) != 0,
              cache_symbol_tables);
    EXPECT_EQ(objfile->GetAddressClass(0x1004), AddressClass::eCode);
    EXPECT_EQ(objfile->GetAddressClass(0x1014),
              AddressClass::eCodeAlternateISA);
    EXPECT_EQ(objfile->GetAddressClass(0x1024), AddressClass::eData);
  }
}

// The same for a module that deferred loading its symbols, which address
// lookups then load.
TEST_F(SymtabTest, TestELFAddressClassesDontNeedParsedSymbolsWhenDeferred) {
  auto check = [](Module &module) {
    ObjectFile *objfile = module.GetObjectFile();
    EXPECT_EQ(objfile->GetAddressClass(0x1004), AddressClass::eCode);
    EXPECT_EQ(objfile->GetAddressClass(0x1014),
              AddressClass::eCodeAlternateISA);
    EXPECT_EQ(objfile->GetAddressClass(0x1024), AddressClass::eData);
  };
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "deferred");
    DeferredSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kArmELFYAML.str()),
                      llvm::Succeeded());
    // Deferred, then loaded by the address lookups in check(), from the
    // symbol table cache if it is enabled.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    check(*module_sp);
    EXPECT_EQ((module_sp->GetObjectFile()->GetSymtab()->GetState() &
               eSymtabStateLoadedFromCache) != 0,
              cache_symbol_tables);
  }
}

/// A 32-bit Arm ELF executable whose Thumb entry point, 0x1011, is in a
/// function of its own only if \a has_entry_symbol. other_function is there so
/// that the symbol table has a name to put in a Bloom filter.
static std::string MakeThumbExecutableYaml(bool has_entry_symbol) {
  return std::string(R"(--- !ELF
FileHeader:
  Class:           ELFCLASS32
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_ARM
  Entry:           0x1011
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x4
    Size:            0x30
Symbols:
  - Name:            other_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1020
    Size:            0x10
)") +
         (has_entry_symbol ? R"(  - Name:            thumb_start
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1011
    Size:            0x10
)"
                           : "") +
         "...\n";
}

namespace {
/// A symbol file that adds a symbol, which isn't synthetic, over the entry
/// point of MakeThumbExecutableYaml()'s executable.
class SymbolFileAddingEntryPointSymbol : public SymbolFileSymtab {
public:
  using SymbolFileSymtab::SymbolFileSymtab;
  bool AddOrModifySymbols(Symtab &symtab) override {
    SectionSP text_sp =
        m_objfile_sp->GetModule()->GetSectionList()->FindSectionByName(
            ConstString(".text"));
    symtab.AddSymbol(Symbol(
        /*symID=*/1000, "symbol_file_function", eSymbolTypeCode,
        /*external=*/true, /*is_debug=*/false, /*is_trampoline=*/false,
        /*is_artificial=*/false, text_sp, /*offset=*/0x10, /*size=*/0x20,
        /*size_is_valid=*/true, /*contains_linker_annotations=*/false,
        /*flags=*/0));
    return true;
  }
};
} // namespace

// An executable's entry point gets its address class, here the Thumb one, only
// if none of the object file's own symbols contains it, which is decided when
// the symbols are parsed and saved with them. Symbols that a symbol file adds
// later, like Breakpad's PUBLIC records, don't count, whether it adds them
// before or after the address classes are built.
TEST_F(SymtabTest, TestEntryPointAddressClassIgnoresSymbolFileSymbols) {
  enum Mode { eParsed, eDeferred, eDeferredWithSymtabCache };
  for (bool has_entry_symbol : {false, true}) {
    for (Mode mode : {eParsed, eDeferred, eDeferredWithSymtabCache}) {
      for (bool symbol_file_first : {false, true}) {
        SCOPED_TRACE(llvm::formatv("entry symbol: {0}, mode: {1}, symbol file "
                                   "first: {2}",
                                   has_entry_symbol, int(mode),
                                   symbol_file_first)
                         .str());
        DeferredSymbolsFile file(mode == eDeferredWithSymtabCache);
        ASSERT_THAT_ERROR(
            file.CreateFromYaml(MakeThumbExecutableYaml(has_entry_symbol)),
            llvm::Succeeded());
        ModuleSP module_sp;
        if (mode == eParsed) {
          // The file has a Bloom filter by now, which would defer the symbols.
          ModuleListProperties &properties =
              ModuleList::GetGlobalModuleListProperties();
          properties.SetLLDBIndexCacheTypeBloomFilter(false);
          module_sp =
              std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
          module_sp->GetObjectFile()->GetSymtab();
          properties.SetLLDBIndexCacheTypeBloomFilter(true);
        } else {
          module_sp = file.MakeModule();
          ASSERT_TRUE(module_sp)
              << "loading the symbols should have been deferred";
        }
        ObjectFile *objfile = module_sp->GetObjectFile();
        Symtab *symtab = objfile->GetSymtab();
        ASSERT_NE(symtab, nullptr);
        // While deferred, the Bloom filter's cache file has the answer.
        EXPECT_EQ(symtab->EntryPointHasNonSyntheticSymbol(), has_entry_symbol);
        EXPECT_EQ(symtab->AreSymbolsLoaded(), mode == eParsed);

        auto check_address_class = [&] {
          EXPECT_EQ(objfile->GetAddressClass(0x1014),
                    AddressClass::eCodeAlternateISA);
          EXPECT_EQ(symtab->EntryPointHasNonSyntheticSymbol(),
                    has_entry_symbol);
        };
        auto add_symbol_file_symbols = [&] {
          SymbolFileAddingEntryPointSymbol symbol_file(
              objfile->shared_from_this());
          ASSERT_NE(symbol_file.GetSymtab(), nullptr);
          EXPECT_TRUE(symtab->GetState() & eSymtabStateSymbolFileAddedSymbols);
        };
        if (symbol_file_first) {
          add_symbol_file_symbols();
          check_address_class();
        } else {
          check_address_class();
          add_symbol_file_symbols();
          check_address_class();
        }
      }
    }
  }
}

constexpr llvm::StringLiteral kBigEndianELFYAML = R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2MSB
  Type:            ET_DYN
  Machine:         EM_PPC64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x4
    Size:            0x20
Symbols:
  - Name:            big_endian_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1000
    Size:            0x20
...
)";

// The symbol table cache file is lldb's own data, in the host's byte order
// whatever the object file's is.  Decoded in the object file's byte order, a
// big-endian object file's cache file couldn't be decoded on a little-endian
// host, and every session would remove it and save it again.  On a big-endian
// host this test can't catch that.
TEST_F(SymtabTest, TestSymbolTableCacheUsesTheHostsByteOrder) {
  CachedSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kBigEndianELFYAML.str()),
                    llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  ASSERT_EQ(objfile->GetByteOrder(), eByteOrderBig);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("big_endian_function"), eSymbolTypeCode,
                Symtab::eDebugAny, Symtab::eVisibilityAny),
            nullptr);
}

// The same for a module that deferred loading its symbols.
TEST_F(SymtabTest, TestSymbolTableCacheUsesTheHostsByteOrderWhenDeferred) {
  DeferredSymbolsFile file(/*cache_symbol_tables=*/true);
  ASSERT_THAT_ERROR(file.CreateFromYaml(kBigEndianELFYAML.str()),
                    llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_EQ(objfile->GetByteOrder(), eByteOrderBig);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  symtab->LoadSymbolsIfDeferred();
  EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("big_endian_function"), eSymbolTypeCode,
                Symtab::eDebugAny, Symtab::eVisibilityAny),
            nullptr);
}

// The Bloom filters are built from the name indexes, which loading the symbols
// doesn't build when the symbol table cache is off, as here, so the filters
// aren't saved until something, like a name lookup, builds the indexes.
TEST_F(SymtabTest, TestBloomFilterIsSavedWhenTheNameIndexesAreBuilt) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                    llvm::Succeeded());
  EXPECT_FALSE(file.HasBloomFilterFile());
  {
    // Without a filter, the next module loads its symbols straight away too.
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    EXPECT_FALSE(file.HasBloomFilterFile());
    // A name lookup builds the name indexes, and that saves the filter.
    EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                  ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                  Symtab::eVisibilityAny),
              nullptr);
    EXPECT_TRUE(file.HasBloomFilterFile());
  }
  // The next module defers its symbols with that filter.
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  EXPECT_EQ(symtab->GetNumSymbols(), file.GetNumSymbols());
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("function_7"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
}

// The filter is saved to the cache that the settings name when the name indexes
// are built, which can differ from the one they named when the symbols were
// loaded: a new path gets it, and nothing is saved if Bloom filters were turned
// off.
TEST_F(SymtabTest, TestBloomFilterIsSavedToTheCacheSetWhenItIsSaved) {
  for (bool turn_off_bloom_filters : {false, true}) {
    SCOPED_TRACE(turn_off_bloom_filters ? "Bloom filters turned off"
                                        : "another cache path");
    DeferredSymbolsFile file;
    ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                      llvm::Succeeded());
    // Without a filter, this module loads its symbols straight away, and its
    // filter waits for the name indexes.
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_TRUE(symtab->AreSymbolsLoaded());

    ModuleListProperties &properties =
        ModuleList::GetGlobalModuleListProperties();
    llvm::SmallString<128> other_dir;
    ASSERT_FALSE(llvm::sys::fs::createUniqueDirectory("lldb-other-index-cache",
                                                      other_dir));
    llvm::scope_exit remove_other_dir(
        [&] { llvm::sys::fs::remove_directories(other_dir); });
    if (turn_off_bloom_filters)
      properties.SetLLDBIndexCacheTypeBloomFilter(false);
    else
      properties.SetLLDBIndexCachePath(FileSpec(other_dir));
    // The settings are restored when file is destroyed.

    // A name lookup builds the name indexes, and that saves the filter.
    EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                  ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                  Symtab::eVisibilityAny),
              nullptr);
    EXPECT_FALSE(file.HasBloomFilterFile())
        << "the filter shouldn't go to the cache that the settings named when "
           "the symbols were loaded";
    bool other_dir_has_filter = false;
    std::error_code error;
    for (llvm::sys::fs::directory_iterator it(other_dir, error), end;
         !error && it != end; it.increment(error))
      if (llvm::sys::path::filename(it->path()).contains("-bloomfilter-"))
        other_dir_has_filter = true;
    EXPECT_EQ(other_dir_has_filter, !turn_off_bloom_filters);
  }
}

// The symbol table's state says whether a Bloom filter of its names is in the
// index cache: after this session saves it, and when a later one loads it, even
// once loading the symbols has dropped the filter from memory.
TEST_F(SymtabTest, TestHasCachedBloomFilterState) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                    llvm::Succeeded());
  EXPECT_FALSE(file.HasBloomFilterFile());
  {
    // There is no filter yet, so the module loads its symbols straight away.
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    EXPECT_FALSE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
    // A name lookup builds the name indexes, and that saves the filter.
    EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                  ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                  Symtab::eVisibilityAny),
              nullptr);
    EXPECT_TRUE(file.HasBloomFilterFile());
    EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  }
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  // The filter is still in the cache after loading the symbols.
  symtab->LoadSymbolsIfDeferred();
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  EXPECT_TRUE(file.HasBloomFilterFile());
}

// A session that finds the filter in the cache when it would save one, because
// another lldb saved it first, reports it too.  Here the other session is a
// second module for the same file, which saves its filter while this one's is
// pending, so this goes through SavePendingBloomFilter().
TEST_F(SymtabTest, TestHasCachedBloomFilterStateWhenAnotherSessionSavedIt) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                    llvm::Succeeded());
  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_FALSE(file.HasBloomFilterFile());
  {
    // The other session saves the filter while this one hasn't built its name
    // indexes yet.
    auto other_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *other = other_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(other, nullptr);
    other->PreloadSymbols();
    EXPECT_TRUE(file.HasBloomFilterFile());
  }
  EXPECT_FALSE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  symtab->PreloadSymbols();
  EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
}

// A filter that is out of date is removed from the cache, and the state stops
// saying that there is one until the new one is saved.
TEST_F(SymtabTest, TestHasCachedBloomFilterStateWhenTheFilterIsRemoved) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  const size_t num_symbols = file.GetNumSymbols();
  ASSERT_THAT_ERROR(file.SetRecordedNumSymbols(num_symbols - 1),
                    llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  ObjectFile *objfile = module_sp->GetObjectFile();
  Symtab *symtab = objfile->GetSymtab();
  EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  // Loading finds one more symbol than the filter recorded.
  SymbolFileLoadingSymbols symbol_file(objfile->shared_from_this());
  symtab = symbol_file.GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_FALSE(file.HasBloomFilterFile());
  EXPECT_FALSE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  // The new filter is saved once the name indexes are built.
  symtab->PreloadSymbols();
  EXPECT_TRUE(file.HasBloomFilterFile());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
}

// Without Bloom filters, the state never says that there is one.  The fixture
// turns them off, and CachedSymbolsFile, unlike DeferredSymbolsFile, leaves
// them off.
TEST_F(SymtabTest, TestNoCachedBloomFilterStateWithoutBloomFilters) {
  CachedSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(MakeSharedLibraryYaml(10)),
                    llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("function_3"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_FALSE(file.HasCacheFile("-bloomfilter-"));
  EXPECT_FALSE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
}

// Bloom filters without names would rule out every name, even in a later
// session that can read symbols that this one couldn't, so they aren't saved.
// That includes a symbol table with only undefined symbols that aren't weak,
// whose names aren't in the filters. A symbol table without any names, which
// costs little to parse again, isn't cached either.
TEST_F(SymtabTest, TestCacheFilesForSymbolTablesWithoutNames) {
  const std::string header = R"(--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_DYN
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Size:            0x10
)";
  const struct {
    const char *description;
    std::string yaml;
    size_t num_symbols;
    bool has_names;
  } cases[] = {
      {"no symbols", header + "...\n", 0, false},
      {"only an undefined symbol", header + R"(Symbols:
  - Name:            undefined_function
    Type:            STT_FUNC
    Binding:         STB_GLOBAL
...
)",
       1, true},
  };
  for (const auto &c : cases) {
    for (bool cache_symbol_tables : {false, true}) {
      SCOPED_TRACE(c.description);
      SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "no cache");
      DeferredSymbolsFile file(cache_symbol_tables);
      ASSERT_THAT_ERROR(file.CreateFromYaml(c.yaml), llvm::Succeeded());
      EXPECT_EQ(file.GetNumSymbols(), c.num_symbols);
      EXPECT_FALSE(file.HasBloomFilterFile());
      EXPECT_EQ(file.HasSymtabFile(), cache_symbol_tables && c.has_names);
      EXPECT_FALSE(file.MakeModule())
          << "there should be no filter to defer with";
    }
  }
}

// A symbol file adds its symbols and then calls Finalize(), see
// SymbolFileBreakpad::AddOrModifySymbols().  An object file whose symbols have
// no names saves no cache file when they are parsed, so a save in that
// Finalize() would write the symbol file's symbols under the object file's
// cache key, and every later session would have them twice.
TEST_F(SymtabTest, TestSymbolFileSymbolsArentSavedToTheSymtabCache) {
  CachedSymbolsFile file;
  ASSERT_THAT_ERROR(
      file.CreateFromYaml(MakeSharedLibraryYaml(/*num_functions=*/0)),
      llvm::Succeeded());
  ASSERT_FALSE(file.HasSymtabFile());

  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  {
    // As SymbolFileCommon::GetSymtab() does it.
    std::lock_guard<std::recursive_mutex> module_guard(module_sp->GetMutex());
    std::lock_guard<std::recursive_mutex> symtab_guard(symtab->GetMutex());
    symtab->AddSymbol(Symbol(
        /*symID=*/0, "symbol_file_function", eSymbolTypeCode,
        /*external=*/true, /*is_debug=*/false, /*is_trampoline=*/false,
        /*is_artificial=*/false, /*section_sp=*/SectionSP(),
        /*value=*/0x1000, /*size=*/16, /*size_is_valid=*/true,
        /*contains_linker_annotations=*/false, /*flags=*/0));
    symtab->Finalize();
  }
  EXPECT_FALSE(file.HasSymtabFile());
}

// A truncated or corrupt symbol table cache file must fail to decode, so that
// LoadFromCache() removes it, without crashing on the null that
// DataExtractor::GetData() returns for data that ends early, or turning counts
// that the rest of the data can't hold into huge allocations.
TEST_F(SymtabTest, TestTruncatedSymtabCacheFileFailsToDecode) {
  llvm::Expected<TestFile> file =
      TestFile::fromYaml(MakeSharedLibraryYaml(/*num_functions=*/3));
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  // Encode() saves the name indexes, which this builds.
  symtab->PreloadSymbols();
  DataEncoder encoder(endian::InlHostByteOrder(), /*addr_size=*/8);
  ASSERT_TRUE(symtab->Encode(encoder));
  const llvm::ArrayRef<uint8_t> bytes = encoder.GetData();

  auto decode = [&](llvm::ArrayRef<uint8_t> data_bytes) {
    DataExtractor data(data_bytes.data(), data_bytes.size(),
                       endian::InlHostByteOrder(), /*addr_size=*/8);
    Symtab decoded(objfile);
    offset_t offset = 0;
    return decoded.Decode(data, &offset);
  };
  ASSERT_TRUE(decode(bytes));

  for (size_t size = 0; size < bytes.size(); ++size)
    EXPECT_FALSE(decode(bytes.take_front(size))) << "truncated to " << size;

  // The number of symbols follows "SYMB", the version and the flags. The number
  // of entries in a name index follows its "CMAP".
  auto decode_with_huge_count = [&](llvm::StringRef identifier,
                                    size_t count_offset) {
    std::string copy(bytes.begin(), bytes.end());
    const size_t pos = copy.find(identifier.str());
    if (pos == std::string::npos)
      return true;
    const uint32_t huge = UINT32_MAX;
    std::memcpy(copy.data() + pos + count_offset, &huge, sizeof(huge));
    return decode(llvm::ArrayRef<uint8_t>(
        reinterpret_cast<const uint8_t *>(copy.data()), copy.size()));
  };
  EXPECT_FALSE(decode_with_huge_count("SYMB", 4 + 4 + 4));
  EXPECT_FALSE(decode_with_huge_count("CMAP", 4));
}

// A relocatable ELF file's sections are relocated using its symbol table, see
// ObjectFileELF::RelocateSection(), so loading its symbols isn't deferred and
// it gets no Bloom filter, see GetBloomFilterCacheForObjectFile(). That
// includes one that SymbolVendorELF made eTypeDebugInfo with SetType(), as an
// ET_REL debug file's debug info is relocated too.
TEST_F(SymtabTest, TestRelocatableFilesDontGetBloomFilters) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(R"(--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_REL
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    AddressAlign:    0x10
    Size:            0x10
Symbols:
  - Name:            relocatable_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Size:            0x10
...
)"),
                    llvm::Succeeded());
  // The first module, an eTypeObjectFile, built its name indexes, which saves
  // the filter of a file that can have one.
  EXPECT_FALSE(file.HasBloomFilterFile());

  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  ASSERT_TRUE(objfile->GetUUID().IsValid())
      << "without a UUID, no file would get a Bloom filter";
  objfile->SetType(ObjectFile::eTypeDebugInfo);
  EXPECT_TRUE(objfile->RelocatesSectionsUsingSymbols());
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  // Building the name indexes would save a Bloom filter.
  symtab->PreloadSymbols();
  EXPECT_FALSE(file.HasBloomFilterFile());
}

// The Bloom filters describe the symbols that loading them produces, so they
// aren't saved if a symbol is added before the name indexes are built, as a
// symbol file's AddOrModifySymbols() does.
TEST_F(SymtabTest, TestBloomFilterIsNotSavedAfterSymbolsAreAdded) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                    llvm::Succeeded());
  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  symtab->AddSymbol(MakeCodeSymbol(1000, "added_function"));
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(
                ConstString("added_function"), eSymbolTypeAny,
                Symtab::eDebugAny, Symtab::eVisibilityAny),
            nullptr);
  EXPECT_FALSE(file.HasBloomFilterFile());
  EXPECT_FALSE(file.MakeModule()) << "there should be no filter to defer with";
}

// The same goes for a symbol file that changes symbols in place: the filters
// would have the new names, and could lack the ones that the next session's
// LoadSymbols() produces.
TEST_F(SymtabTest, TestBloomFilterIsNotSavedAfterSymbolsAreChanged) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                    llvm::Succeeded());
  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  const ConstString mangled("_Z10function_3v");
  SymbolFileRenamingSymbol symbol_file(objfile->shared_from_this());
  symbol_file.m_name = ConstString("function_3");
  symbol_file.m_mangled_name = mangled;
  Symtab *symtab = symbol_file.GetSymtab();
  ASSERT_NE(symtab, nullptr);
  ASSERT_TRUE(symtab->AreSymbolsLoaded());
  ASSERT_TRUE(symtab->GetState() & eSymtabStateSymbolFileAddedSymbols);
  // The lookup builds the name indexes, which would save a pending filter.
  EXPECT_NE(symtab->FindFirstSymbolWithNameAndType(mangled, eSymbolTypeAny,
                                                   Symtab::eDebugAny,
                                                   Symtab::eVisibilityAny),
            nullptr);
  EXPECT_FALSE(file.HasBloomFilterFile());
  EXPECT_FALSE(file.MakeModule()) << "there should be no filter to defer with";
}

// A deferred symbol table can outlive its module, through a reference to its
// object file. A name lookup then loads no symbols, as the module is gone, and
// finds nothing.
TEST_F(SymtabTest, TestNameLookupAfterTheModuleIsGone) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  ObjectFileSP objfile_sp = module_sp->GetObjectFile()->shared_from_this();
  Symtab *symtab = objfile_sp->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  module_sp.reset();
  ASSERT_FALSE(objfile_sp->GetModule());

  // The Bloom filter has function_0, so this tries to load the symbols, and
  // leaves the symbol table empty.
  EXPECT_EQ(symtab->FindFirstSymbolWithNameAndType(
                ConstString("function_0"), eSymbolTypeAny, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(symtab->GetNumSymbols(), 0u);
}

// A pending filter is for the symbols and the flags that the symbol table had
// when the symbols were loaded, so anything that changes them cancels it, or
// the saved header and filters would be wrong.
TEST_F(SymtabTest, TestBloomFilterIsNotSavedAfterTheSymbolsOrFlagsChange) {
  using Mutation = std::function<void(Symtab &)>;
  const std::pair<const char *, Mutation> mutations[] = {
      {"Resize", [](Symtab &s) { s.Resize(s.GetNumSymbols()); }},
      {"SetHasDebugMap", [](Symtab &s) { s.SetHasDebugMap(true); }},
      {"SetHasSourceFiles", [](Symtab &s) { s.SetHasSourceFiles(true); }},
      {"SetHasFunctionStarts", [](Symtab &s) { s.SetHasFunctionStarts(true); }},
      {"SetEntryPointHasNonSyntheticSymbol",
       [](Symtab &s) { s.SetEntryPointHasNonSyntheticSymbol(true); }},
  };
  for (const auto &[name, mutate] : mutations) {
    SCOPED_TRACE(name);
    DeferredSymbolsFile file;
    ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                      llvm::Succeeded());
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_TRUE(symtab->AreSymbolsLoaded());
    mutate(*symtab);
    // Building the name indexes would save a pending filter.
    symtab->PreloadSymbols();
    EXPECT_FALSE(file.HasBloomFilterFile());
  }
}

constexpr llvm::StringLiteral kStrippedLibraryYAML = R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_DYN
  Machine:         EM_X86_64
Sections:
  - Name:            .note.gnu.build-id
    Type:            SHT_NOTE
    Flags:           [ SHF_ALLOC ]
    AddressAlign:    4
    Notes:
      - Name:        GNU
        Desc:        0123456789abcdef0123456789abcdef01234567
        Type:        NT_GNU_BUILD_ID
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Size:            0x20
DynamicSymbols:
  - Name:            exported_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1000
    Size:            0x10
...
)";

/// kStrippedLibraryYAML's separate debug file, whose .symtab has a local
/// function too.
constexpr llvm::StringLiteral kStrippedLibraryDebugFileYAML = R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_DYN
  Machine:         EM_X86_64
Sections:
  - Name:            .note.gnu.build-id
    Type:            SHT_NOTE
    Flags:           [ SHF_ALLOC ]
    AddressAlign:    4
    Notes:
      - Name:        GNU
        Desc:        0123456789abcdef0123456789abcdef01234567
        Type:        NT_GNU_BUILD_ID
  - Name:            .text
    Type:            SHT_NOBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x1000
    AddressAlign:    0x10
    Size:            0x20
Symbols:
  - Name:            internal_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_LOCAL
    Value:           0x1010
    Size:            0x10
  - Name:            exported_function
    Type:            STT_FUNC
    Section:         .text
    Binding:         STB_GLOBAL
    Value:           0x1000
    Size:            0x10
...
)";

/// Keep \a temp_file, which closes it, and return its path; the caller
/// removes the file.  On Windows a TempFile that isn't kept is
/// delete-pending and no one else can open it, so lldb couldn't open it as
/// a separate debug file.
static llvm::Expected<std::string>
KeepTempFile(llvm::sys::fs::TempFile &temp_file) {
  std::string path = temp_file.TmpName;
  if (llvm::Error error = temp_file.keep())
    return std::move(error);
  return path;
}

// SymbolVendorELF adds a separate debug file's .symtab to the module's
// sections, in place of the module's own if it has one, and ObjectFileELF
// does the same with the .symtab inside .gnu_debugdata.  Test that the symbol
// table's cache key says which file the symbols come from, so that a module
// with the debug file doesn't load the stripped library's cached symbol
// table, which lacks the names only the debug file has.
TEST_F(SymtabTest, TestSeparateDebugFileHasItsOwnCacheKeys) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF> plugins;
  // A stripped library, whose symbol table is cached without a debug file.
  // It must load from the cache, or the module with the debug file below
  // would parse its symbols even if it had the stripped library's key.
  CachedSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str()),
                    llvm::Succeeded());
  ModuleSP stripped_sp = file.MakeModule();
  ASSERT_NE(stripped_sp->GetObjectFile(), nullptr);
  Symtab *stripped_symtab = stripped_sp->GetObjectFile()->GetSymtab();
  ASSERT_NE(stripped_symtab, nullptr);
  EXPECT_TRUE(stripped_symtab->GetState() & eSymtabStateLoadedFromCache);

  // Its debug file, whose .symtab has a local function too.
  llvm::Expected<TestFile> debug_file =
      TestFile::fromYaml(kStrippedLibraryDebugFileYAML);
  ASSERT_THAT_EXPECTED(debug_file, llvm::Succeeded());
  llvm::Expected<llvm::sys::fs::TempFile> debug_temp_file =
      debug_file->writeToTemporaryFile();
  ASSERT_THAT_EXPECTED(debug_temp_file, llvm::Succeeded());
  llvm::Expected<std::string> debug_path = KeepTempFile(*debug_temp_file);
  ASSERT_THAT_EXPECTED(debug_path, llvm::Succeeded());
  llvm::scope_exit remove_debug_file(
      [&] { llvm::sys::fs::remove(*debug_path); });
  auto make_module_with_debug_file = [&] {
    ModuleSpec spec{FileSpec(file.GetPath())};
    spec.GetSymbolFileSpec() = FileSpec(*debug_path);
    return std::make_shared<Module>(spec);
  };
  auto find_internal_function = [](Symtab &symtab) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString("internal_function"), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };

  // Module::GetSymtab() runs SymbolVendorELF, which adds the debug file's
  // .symtab to the module's sections, before the symbols are parsed or
  // loaded from the cache.
  ModuleSP module_sp = make_module_with_debug_file();
  Symtab *symtab = module_sp->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_NE(symtab->GetCacheKey(), stripped_symtab->GetCacheKey());
  // So the stripped library's symbol table isn't loaded from the cache, and
  // the local function is found.
  EXPECT_FALSE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_NE(find_internal_function(*symtab), nullptr);

  // The next module with the debug file loads the symbol table that was
  // cached with it.
  module_sp = make_module_with_debug_file();
  symtab = module_sp->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_TRUE(symtab->GetState() & eSymtabStateLoadedFromCache);
  EXPECT_NE(find_internal_function(*symtab), nullptr);
}

// On ELF, a separate debug file's .symtab replaces the module's, see
// SymbolVendorELF, as does the .symtab in a .gnu_debugdata section if LLDB can
// decompress it. So the cache keys of the symbol table and of its Bloom filter
// say which file the symbols come from, or a Bloom filter built before the
// debug file was found would rule out the names that only the debug file has.
TEST_F(SymtabTest, TestSeparateDebugFileHasItsOwnCacheKeysWhenDeferred) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF> plugins;
  // A stripped library, whose Bloom filter is cached without a debug file.
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str()),
                    llvm::Succeeded());
  ModuleSP stripped_sp = file.MakeModule();
  ASSERT_TRUE(stripped_sp) << "loading the symbols should have been deferred";
  Symtab *stripped_symtab = stripped_sp->GetObjectFile()->GetSymtab();

  llvm::Expected<TestFile> debug_file =
      TestFile::fromYaml(kStrippedLibraryDebugFileYAML);
  ASSERT_THAT_EXPECTED(debug_file, llvm::Succeeded());
  llvm::Expected<llvm::sys::fs::TempFile> debug_temp_file =
      debug_file->writeToTemporaryFile();
  ASSERT_THAT_EXPECTED(debug_temp_file, llvm::Succeeded());
  llvm::Expected<std::string> debug_path = KeepTempFile(*debug_temp_file);
  ASSERT_THAT_EXPECTED(debug_path, llvm::Succeeded());
  llvm::scope_exit remove_debug_file(
      [&] { llvm::sys::fs::remove(*debug_path); });
  auto make_module_with_debug_file = [&] {
    ModuleSpec spec{FileSpec(file.GetPath())};
    spec.GetSymbolFileSpec() = FileSpec(*debug_path);
    return std::make_shared<Module>(spec);
  };
  auto find_internal_function = [](Symtab &symtab) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString("internal_function"), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };

  // Module::GetSymtab() finds the debug file before the symbols are parsed.
  ModuleSP module_sp = make_module_with_debug_file();
  Symtab *symtab = module_sp->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_NE(symtab->GetCacheKey(), stripped_symtab->GetCacheKey());
  EXPECT_NE(symtab->GetBloomFilterCacheKey(),
            stripped_symtab->GetBloomFilterCacheKey());
  // So the stripped library's Bloom filter doesn't defer loading the symbols,
  // and the local function is found.
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_NE(find_internal_function(*symtab), nullptr);

  // The next module with the debug file uses the Bloom filter built with it.
  module_sp = make_module_with_debug_file();
  symtab = module_sp->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_NE(find_internal_function(*symtab), nullptr);
}

// Something can call ObjectFile::GetSymtab() before Module::GetSymbolFile()
// finds the debug file, so loading is deferred with the stripped library's
// Bloom filter, which lacks the debug file's names. When SymbolVendorELF adds
// the debug file's .symtab, the symbol table switches to the filter built with
// the debug file, or loads the symbols from it if there isn't one yet.
TEST_F(SymtabTest, TestFindingTheDebugFileWhileDeferredChangesTheFilter) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF> plugins;
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str()),
                    llvm::Succeeded());
  llvm::Expected<TestFile> debug_file =
      TestFile::fromYaml(kStrippedLibraryDebugFileYAML);
  ASSERT_THAT_EXPECTED(debug_file, llvm::Succeeded());
  llvm::Expected<llvm::sys::fs::TempFile> debug_temp_file =
      debug_file->writeToTemporaryFile();
  ASSERT_THAT_EXPECTED(debug_temp_file, llvm::Succeeded());
  llvm::Expected<std::string> debug_path = KeepTempFile(*debug_temp_file);
  ASSERT_THAT_EXPECTED(debug_path, llvm::Succeeded());
  llvm::scope_exit remove_debug_file(
      [&] { llvm::sys::fs::remove(*debug_path); });
  auto find_internal_function = [](Symtab &symtab) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString("internal_function"), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };
  // Makes a module that finds the debug file only after its object file's
  // symbol table was made, and so deferred with the stripped library's filter.
  auto make_module = [&](ModuleSP &module_sp) -> Symtab * {
    ModuleSpec spec{FileSpec(file.GetPath())};
    spec.GetSymbolFileSpec() = FileSpec(*debug_path);
    module_sp = std::make_shared<Module>(spec);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    EXPECT_TRUE(symtab && !symtab->AreSymbolsLoaded())
        << "the stripped library's filter should defer loading the symbols";
    if (!symtab)
      return nullptr;
    const std::string stripped_key = symtab->GetBloomFilterCacheKey();
    EXPECT_NE(module_sp->GetSymbolFile(), nullptr);
    EXPECT_NE(symtab->GetBloomFilterCacheKey(), stripped_key);
    EXPECT_EQ(module_sp->GetObjectFile()->GetSymtab(), symtab);
    return symtab;
  };

  size_t num_symbols = 0;
  {
    // There is no filter for the debug file yet, so finding it loads the
    // symbols from it.
    ModuleSP module_sp;
    Symtab *symtab = make_module(module_sp);
    ASSERT_NE(symtab, nullptr);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    // The stripped library's filter was dropped, and there is no filter for the
    // debug file until the name indexes are built.
    EXPECT_FALSE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
    EXPECT_NE(find_internal_function(*symtab), nullptr);
    EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
    num_symbols = symtab->GetNumSymbols();
  }
  // The name lookup saved the debug file's filter, which finding the debug file
  // now switches to.
  ModuleSP module_sp;
  Symtab *symtab = make_module(module_sp);
  ASSERT_NE(symtab, nullptr);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_TRUE(symtab->GetState() & eSymtabStateHasCachedBloomFilter);
  EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
  EXPECT_NE(find_internal_function(*symtab), nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
}

// SymbolVendorELF can add the debug file's .symtab on one thread while another
// is in ObjectFile::GetSymtab(), after the stripped library's Bloom filter was
// chosen and before the symbol table is set. Then SymtabSourcesChanged() finds
// no symbol table to tell, so GetSymtab() must notice itself. To make that
// happen on one thread, what SymbolVendorELF does runs from the log message
// that LoadBloomFilterFromCache() writes once it has chosen the filter.
TEST_F(SymtabTest, TestDebugFileFoundWhileTheSymbolTableIsCreated) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF, LLDBLogChannel> plugins;
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str()),
                    llvm::Succeeded());
  llvm::Expected<TestFile> debug_file =
      TestFile::fromYaml(kStrippedLibraryDebugFileYAML);
  ASSERT_THAT_EXPECTED(debug_file, llvm::Succeeded());
  llvm::Expected<llvm::sys::fs::TempFile> debug_temp_file =
      debug_file->writeToTemporaryFile();
  ASSERT_THAT_EXPECTED(debug_temp_file, llvm::Succeeded());
  llvm::Expected<std::string> debug_path = KeepTempFile(*debug_temp_file);
  ASSERT_THAT_EXPECTED(debug_path, llvm::Succeeded());
  llvm::scope_exit remove_debug_file(
      [&] { llvm::sys::fs::remove(*debug_path); });
  const FileSpec debug_spec(*debug_path);

  struct Hook {
    ModuleSP module_sp;
    ObjectFileSP debug_objfile_sp;
    bool armed = false;
    int num_runs = 0;
  } hook;
  // Adds the debug file's .symtab to the module's sections, or replaces the
  // module's with it, as SymbolVendorELF does, the first time that the filter
  // is chosen after the hook is armed.
  auto run_hook = [](const char *message, void *baton) {
    Hook &hook = *static_cast<Hook *>(baton);
    if (!hook.armed ||
        !llvm::StringRef(message).contains("loaded the Bloom filter for"))
      return;
    hook.armed = false;
    ++hook.num_runs;
    // On a thread of its own, like SymbolVendorELF: this thread holds the new
    // symbol table's mutex, and the module's mutex isn't locked inside it.
    std::thread([&hook] {
      std::lock_guard<std::recursive_mutex> guard(hook.module_sp->GetMutex());
      SectionSP symtab_section_sp =
          hook.debug_objfile_sp->GetSectionList()->FindSectionByType(
              eSectionTypeELFSymbolTable, true);
      ASSERT_TRUE(symtab_section_sp);
      SectionList *module_sections = hook.module_sp->GetSectionList();
      if (SectionSP module_symtab_section_sp =
              module_sections->FindSectionByType(eSectionTypeELFSymbolTable,
                                                 true))
        module_sections->ReplaceSection(module_symtab_section_sp,
                                        symtab_section_sp);
      else
        module_sections->AddSection(symtab_section_sp);
      hook.module_sp->GetObjectFile()->SymtabSourcesChanged();
    }).join();
  };
  ASSERT_THAT_ERROR(Log::EnableLogChannel(
                        std::make_shared<CallbackLogHandler>(run_hook, &hook),
                        LLDB_LOG_OPTION_VERBOSE, "lldb", {"symbol"}),
                    llvm::Succeeded());
  llvm::scope_exit disable_log(
      [] { llvm::consumeError(Log::DisableLogChannel("lldb", {"symbol"})); });

  auto find_internal_function = [](Symtab &symtab) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString("internal_function"), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };
  // Makes a module and its debug file's object file, and creates the module's
  // symbol table with the hook armed.
  auto make_symtab = [&]() -> Symtab * {
    hook.module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    ObjectFile *objfile = hook.module_sp->GetObjectFile();
    if (!objfile)
      return nullptr;
    DataExtractorSP data_sp;
    lldb::offset_t data_offset = 0;
    hook.debug_objfile_sp = ObjectFile::FindPlugin(
        hook.module_sp, &debug_spec, 0,
        FileSystem::Instance().GetByteSize(debug_spec), data_sp, data_offset);
    if (!hook.debug_objfile_sp)
      return nullptr;
    hook.debug_objfile_sp->SetType(ObjectFile::eTypeDebugInfo);
    hook.armed = true;
    hook.num_runs = 0;
    Symtab *symtab = objfile->GetSymtab();
    EXPECT_EQ(hook.num_runs, 1)
        << "the stripped library's filter should have been chosen";
    return symtab;
  };

  size_t num_symbols = 0;
  {
    // There is no filter for the debug file yet, so the symbols are loaded
    // from it.
    Symtab *symtab = make_symtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    EXPECT_NE(find_internal_function(*symtab), nullptr);
    num_symbols = symtab->GetNumSymbols();
  }
  // Now there is, and the symbol table switches to it.
  Symtab *symtab = make_symtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_FALSE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
  EXPECT_NE(find_internal_function(*symtab), nullptr);
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
}

namespace {
/// Makes a module's sections have a separate debug file's .symtab, and tells
/// the object file, as SymbolVendorELF does when it finds the debug file.
class DebugFileSwapper {
public:
  DebugFileSwapper() = default;
  DebugFileSwapper(const DebugFileSwapper &) = delete;
  DebugFileSwapper &operator=(const DebugFileSwapper &) = delete;
  ~DebugFileSwapper() {
    if (!m_path.empty())
      llvm::sys::fs::remove(m_path);
  }

  /// Writes kStrippedLibraryDebugFileYAML's file.
  llvm::Error Init() {
    llvm::Expected<TestFile> file =
        TestFile::fromYaml(kStrippedLibraryDebugFileYAML);
    if (!file)
      return file.takeError();
    llvm::Expected<llvm::sys::fs::TempFile> temp_file =
        file->writeToTemporaryFile();
    if (!temp_file)
      return temp_file.takeError();
    llvm::Expected<std::string> path = KeepTempFile(*temp_file);
    if (!path)
      return path.takeError();
    m_path = std::move(*path);
    return llvm::Error::success();
  }

  /// Returns the debug file's object file for \a module_sp.
  ObjectFileSP MakeObjectFile(const ModuleSP &module_sp) const {
    const FileSpec debug_spec(m_path);
    DataExtractorSP data_sp;
    lldb::offset_t data_offset = 0;
    ObjectFileSP objfile_sp = ObjectFile::FindPlugin(
        module_sp, &debug_spec, 0,
        FileSystem::Instance().GetByteSize(debug_spec), data_sp, data_offset);
    if (objfile_sp)
      objfile_sp->SetType(ObjectFile::eTypeDebugInfo);
    return objfile_sp;
  }

  /// Adds the debug file's .symtab to the module's sections, or replaces the
  /// module's, without telling the object file. Locks the module's mutex.
  static void SwapSections(Module &module, ObjectFile &debug_objfile) {
    std::lock_guard<std::recursive_mutex> guard(module.GetMutex());
    SectionSP symtab_section_sp =
        debug_objfile.GetSectionList()->FindSectionByType(
            eSectionTypeELFSymbolTable, true);
    ASSERT_TRUE(symtab_section_sp);
    SectionList *module_sections = module.GetSectionList();
    if (SectionSP module_symtab_section_sp = module_sections->FindSectionByType(
            eSectionTypeELFSymbolTable, true))
      module_sections->ReplaceSection(module_symtab_section_sp,
                                      symtab_section_sp);
    else
      module_sections->AddSection(symtab_section_sp);
  }

  /// SwapSections(), then ObjectFile::SymtabSourcesChanged(), on a thread of
  /// its own like SymbolVendorELF's, so that a thread that holds a symbol
  /// table's mutex doesn't lock the module's inside it.
  static void Swap(const ModuleSP &module_sp, ObjectFileSP debug_objfile_sp) {
    std::thread([module_sp, debug_objfile_sp] {
      SwapSections(*module_sp, *debug_objfile_sp);
      module_sp->GetObjectFile()->SymtabSourcesChanged();
    }).join();
  }

private:
  std::string m_path;
};

/// Calls \a action once, on the thread that writes it, for the first message
/// logged to the symbol channel that contains \a needle.
class LogTrigger {
public:
  LogTrigger(llvm::StringRef needle, std::function<void()> action)
      : m_needle(needle), m_action(std::move(action)) {}
  LogTrigger(const LogTrigger &) = delete;
  LogTrigger &operator=(const LogTrigger &) = delete;
  ~LogTrigger() {
    if (m_enabled)
      llvm::consumeError(Log::DisableLogChannel("lldb", {"symbol"}));
  }

  llvm::Error Enable() {
    llvm::Error error = Log::EnableLogChannel(
        std::make_shared<CallbackLogHandler>(&LogTrigger::Callback, this), 0,
        "lldb", {"symbol"});
    m_enabled = !error;
    return error;
  }

  int GetNumRuns() const { return m_num_runs; }

private:
  static void Callback(const char *message, void *baton) {
    LogTrigger &trigger = *static_cast<LogTrigger *>(baton);
    if (trigger.m_num_runs ||
        !llvm::StringRef(message).contains(trigger.m_needle))
      return;
    ++trigger.m_num_runs;
    trigger.m_action();
  }

  std::string m_needle;
  std::function<void()> m_action;
  int m_num_runs = 0;
  bool m_enabled = false;
};
} // namespace

// SymbolVendorELF can add a separate debug file's .symtab while another thread
// is parsing the stripped library's symbols, which then might be from either.
// Neither the symbols nor their Bloom filter may be saved: their cache keys,
// which are made after the parse, would be those of the debug file.
TEST_F(SymtabTest, TestFilesChangingWhileLoadingTheSymbolsSavesNothing) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF, LLDBLogChannel> plugins;
  for (bool cache_symbol_tables : {false, true}) {
    SCOPED_TRACE(cache_symbol_tables ? "symbol table cache" : "no cache");
    DeferredSymbolsFile file(cache_symbol_tables);
    ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str(),
                                          /*build_name_indexes=*/false,
                                          /*load_first_module=*/false),
                      llvm::Succeeded());
    DebugFileSwapper swapper;
    ASSERT_THAT_ERROR(swapper.Init(), llvm::Succeeded());
    {
      auto module_sp =
          std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
      ObjectFileSP debug_objfile_sp = swapper.MakeObjectFile(module_sp);
      ASSERT_TRUE(debug_objfile_sp);
      LogTrigger trigger("parsing the full symbol table", [&] {
        DebugFileSwapper::Swap(module_sp, debug_objfile_sp);
      });
      ASSERT_THAT_ERROR(trigger.Enable(), llvm::Succeeded());
      Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
      ASSERT_NE(symtab, nullptr);
      EXPECT_EQ(trigger.GetNumRuns(), 1);
      EXPECT_TRUE(symtab->AreSymbolsLoaded());
      // Building the name indexes would save the filter.
      symtab->PreloadSymbols();
    }
    EXPECT_FALSE(file.HasSymtabFile());
    EXPECT_FALSE(file.HasBloomFilterFile());

    // Without a change, they are saved.
    {
      auto module_sp =
          std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
      Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
      ASSERT_NE(symtab, nullptr);
      symtab->PreloadSymbols();
    }
    EXPECT_EQ(file.HasSymtabFile(), cache_symbol_tables);
    EXPECT_TRUE(file.HasBloomFilterFile());
  }
}

// The same, when the files change after the parse, while the name indexes that
// the cache files need are built: their keys are made after that.
TEST_F(SymtabTest, TestFilesChangingWhileSavingTheSymbolTableSavesNothing) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF, LLDBLogChannel> plugins;
  DeferredSymbolsFile file(/*cache_symbol_tables=*/true);
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str(),
                                        /*build_name_indexes=*/false,
                                        /*load_first_module=*/false),
                    llvm::Succeeded());
  DebugFileSwapper swapper;
  ASSERT_THAT_ERROR(swapper.Init(), llvm::Succeeded());
  {
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    ObjectFileSP debug_objfile_sp = swapper.MakeObjectFile(module_sp);
    ASSERT_TRUE(debug_objfile_sp);
    LogTrigger trigger("Symtab: saving the symbol table", [&] {
      DebugFileSwapper::Swap(module_sp, debug_objfile_sp);
    });
    ASSERT_THAT_ERROR(trigger.Enable(), llvm::Succeeded());
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_EQ(trigger.GetNumRuns(), 1);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    symtab->PreloadSymbols();
  }
  EXPECT_FALSE(file.HasSymtabFile());
  EXPECT_FALSE(file.HasBloomFilterFile());
}

// If the files that a deferred symbol table's symbols come from change, but
// ObjectFile::SymtabSourcesChanged() is still waiting for a mutex that the
// calling thread holds, the symbol table's Bloom filter might be for the other
// files, so a name lookup on the calling thread must load the symbols rather
// than trust the filter.
TEST_F(SymtabTest, TestNameLookupWhileSourcesChangedIsWaitingLoadsTheSymbols) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF> plugins;
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str()),
                    llvm::Succeeded());
  DebugFileSwapper swapper;
  ASSERT_THAT_ERROR(swapper.Init(), llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  ObjectFile *objfile = module_sp->GetObjectFile();
  Symtab *symtab = objfile->GetSymtab();
  ObjectFileSP debug_objfile_sp = swapper.MakeObjectFile(module_sp);
  ASSERT_TRUE(debug_objfile_sp);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());

  const Symbol *found = nullptr;
  bool generation_changed = false;
  std::thread changer;
  {
    // The caller's thread holds the module's mutex, so the other thread's
    // SymtabSourcesChanged() can raise the generation but not do more.
    std::unique_lock<std::recursive_mutex> module_guard(module_sp->GetMutex());
    DebugFileSwapper::SwapSections(*module_sp, *debug_objfile_sp);
    const uint32_t generation = objfile->GetSymtabSourcesGeneration();
    changer = std::thread([&] { objfile->SymtabSourcesChanged(); });
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (objfile->GetSymtabSourcesGeneration() == generation &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    generation_changed = objfile->GetSymtabSourcesGeneration() != generation;
    // Only the debug file's .symtab has this name.
    found = symtab->FindFirstSymbolWithNameAndType(
        ConstString("internal_function"), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
  }
  changer.join();
  EXPECT_TRUE(generation_changed);
  EXPECT_NE(found, nullptr);
}

// If the files that the symbols come from change without
// ObjectFile::SymtabSourcesChanged(), a deferred load loads symbols that don't
// match what its Bloom filter recorded. That filter is right for the files that
// it was built from, so it is kept, as is any filter for the files that the
// symbols come from now: their cache keys say which files they are for.
TEST_F(SymtabTest, TestFiltersForOtherSourcesAreKept) {
  SubsystemRAII<SymbolLocatorDefault, SymbolVendorELF> plugins;
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.CreateFromYaml(kStrippedLibraryYAML.str()),
                    llvm::Succeeded());
  llvm::Expected<TestFile> debug_file =
      TestFile::fromYaml(kStrippedLibraryDebugFileYAML);
  ASSERT_THAT_EXPECTED(debug_file, llvm::Succeeded());
  llvm::Expected<llvm::sys::fs::TempFile> debug_temp_file =
      debug_file->writeToTemporaryFile();
  ASSERT_THAT_EXPECTED(debug_temp_file, llvm::Succeeded());
  llvm::Expected<std::string> debug_path = KeepTempFile(*debug_temp_file);
  ASSERT_THAT_EXPECTED(debug_path, llvm::Succeeded());
  llvm::scope_exit remove_debug_file(
      [&] { llvm::sys::fs::remove(*debug_path); });
  const FileSpec debug_spec(*debug_path);
  // Adds the debug file's symbol table section to the module's sections, as
  // SymbolVendorELF would, but without telling the symbol table. Returns the
  // debug file's object file, which must outlive the module's use of it.
  auto add_debug_symtab = [&](ModuleSP module_sp) -> ObjectFileSP {
    DataExtractorSP data_sp;
    lldb::offset_t data_offset = 0;
    ObjectFileSP debug_objfile_sp = ObjectFile::FindPlugin(
        module_sp, &debug_spec, 0,
        FileSystem::Instance().GetByteSize(debug_spec), data_sp, data_offset);
    if (!debug_objfile_sp)
      return nullptr;
    debug_objfile_sp->SetType(ObjectFile::eTypeDebugInfo);
    SectionSP symtab_section_sp =
        debug_objfile_sp->GetSectionList()->FindSectionByType(
            eSectionTypeELFSymbolTable, true);
    if (!symtab_section_sp)
      return nullptr;
    SectionList *sections = module_sp->GetSectionList();
    if (SectionSP old_section_sp =
            sections->FindSectionByType(eSectionTypeELFSymbolTable, true))
      sections->ReplaceSection(old_section_sp, symtab_section_sp);
    else
      sections->AddSection(symtab_section_sp);
    return debug_objfile_sp;
  };
  auto find_internal_function = [](Symtab &symtab) {
    return symtab.FindFirstSymbolWithNameAndType(
        ConstString("internal_function"), eSymbolTypeAny, Symtab::eDebugAny,
        Symtab::eVisibilityAny);
  };

  // A filter for the library with its debug file, next to the stripped
  // library's: this module has the debug file's symbol table before its
  // symbol table is made.
  {
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    ObjectFileSP debug_objfile_sp = add_debug_symtab(module_sp);
    ASSERT_TRUE(debug_objfile_sp);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    EXPECT_TRUE(symtab->AreSymbolsLoaded())
        << "there should be no filter for the debug file yet";
    EXPECT_NE(find_internal_function(*symtab), nullptr);
  }
  const std::vector<std::string> paths =
      file.GetCacheFilePaths("-bloomfilter-");
  ASSERT_EQ(paths.size(), 2u);
  auto get_ids = [](const std::vector<std::string> &paths) {
    std::vector<llvm::sys::fs::UniqueID> ids;
    for (const std::string &path : paths) {
      llvm::sys::fs::UniqueID id;
      EXPECT_FALSE(llvm::sys::fs::getUniqueID(path, id)) << path;
      ids.push_back(id);
    }
    return ids;
  };
  const std::vector<llvm::sys::fs::UniqueID> ids = get_ids(paths);

  // A module whose symbols are deferred with the stripped library's filter,
  // and that gets the debug file's symbol table afterwards.
  auto module_sp =
      std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  ASSERT_FALSE(symtab->AreSymbolsLoaded());
  const size_t recorded_num_symbols = symtab->GetNumSymbols();
  ObjectFileSP debug_objfile_sp = add_debug_symtab(module_sp);
  ASSERT_TRUE(debug_objfile_sp);

  // Loading the symbols parses the debug file's symbol table, which doesn't
  // match what the stripped library's filter recorded.
  symtab->LoadSymbolsIfDeferred();
  EXPECT_NE(symtab->GetNumSymbols(), recorded_num_symbols);
  EXPECT_NE(find_internal_function(*symtab), nullptr);
  // A replaced filter would be saved when the name indexes are built.
  symtab->PreloadSymbols();
  EXPECT_EQ(file.GetCacheFilePaths("-bloomfilter-"), paths);
  EXPECT_EQ(get_ids(file.GetCacheFilePaths("-bloomfilter-")), ids)
      << "neither filter should have been removed and saved again";
}

// Symtab::LoadSymbols() times the parse.  An object file plug-in that timed
// its ParseSymtab() too would count it twice, more than GetSymtab() took.  With
// 20000 functions the parse is most of that time, so a second count of it
// can't fit in the rest.
TEST_F(SymtabTest, TestSymtabParseTimeIsCountedOnce) {
  llvm::Expected<TestFile> file =
      TestFile::fromYaml(MakeSharedLibraryYaml(/*num_functions=*/20000));
  ASSERT_THAT_EXPECTED(file, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(file->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  // ElapsedTime measures with StatsClock, which isn't always steady_clock, so
  // measure with it too.
  const auto start = StatsClock::now();
  Symtab *symtab = objfile->GetSymtab();
  const std::chrono::duration<double> elapsed = StatsClock::now() - start;
  ASSERT_NE(symtab, nullptr);
  ASSERT_GE(symtab->GetNumSymbols(), 20000u);
  EXPECT_GT(module_sp->GetSymtabParseTime().get().count(), 0.0);
  EXPECT_LE(module_sp->GetSymtabParseTime().get().count(), elapsed.count());
}

// Many threads use a deferred symbol table at once, in each of the ways that
// load the symbols. Exactly one of them must load the symbols, the others must
// wait for it and then see all of them, and nothing may deadlock.
TEST_F(SymtabTest, TestConcurrentDeferredLoad) {
  constexpr uint32_t kNumFunctions = 5000;
  constexpr int kNumThreads = 8;
  constexpr int kNumRounds = 10;

  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(kNumFunctions), llvm::Succeeded());
  const size_t num_symbols = file.GetNumSymbols();
  ASSERT_GE(num_symbols, kNumFunctions);

  // The threads keep this and the module alive, so that if they deadlock, the
  // test can fail rather than hang.
  struct Shared {
    std::mutex mutex;
    std::condition_variable cv;
    bool start = false;
    int finished = 0;
    std::vector<std::string> errors;
  };

  for (int round = 0; round < kNumRounds; ++round) {
    SCOPED_TRACE("round " + std::to_string(round));
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();

    auto shared = std::make_shared<Shared>();
    shared->errors.resize(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      const uint32_t i = (t * 613 + round * 97) % kNumFunctions;
      std::thread([shared, module_sp, symtab, t, i, num_symbols]() mutable {
        {
          std::unique_lock<std::mutex> lock(shared->mutex);
          shared->cv.wait(lock, [&] { return shared->start; });
        }
        std::string error =
            UseSymtab(*module_sp, *symtab, t % 6, i, num_symbols);
        // Let go of the module before saying that this thread is finished, so
        // that the module is gone once the round is over.
        module_sp.reset();
        std::lock_guard<std::mutex> lock(shared->mutex);
        shared->errors[t] = std::move(error);
        ++shared->finished;
        shared->cv.notify_all();
      }).detach();
    }

    std::unique_lock<std::mutex> lock(shared->mutex);
    shared->start = true;
    shared->cv.notify_all();
    ASSERT_TRUE(shared->cv.wait_for(lock, std::chrono::seconds(60), [&] {
      return shared->finished == kNumThreads;
    })) << "threads using the deferred symbol table deadlocked";
    for (int t = 0; t < kNumThreads; ++t)
      EXPECT_EQ(shared->errors[t], "") << "thread " << t;
    lock.unlock();

    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    EXPECT_EQ(symtab->GetNumSymbols(), num_symbols);
  }
}

// IsThreadPoolWorkerThread() is true only on a thread pool worker.  In builds
// without threads, the thread pool runs tasks on the thread that waits for
// them, and its isWorkerThread() is a fatal error, so
// IsThreadPoolWorkerThread() is always false.
TEST_F(SymtabTest, TestIsThreadPoolWorkerThread) {
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 [] { Debugger::Initialize(nullptr); });
  EXPECT_FALSE(Debugger::IsThreadPoolWorkerThread());
  bool in_task = false;
  llvm::ThreadPoolTaskGroup group(Debugger::GetThreadPool());
  group.async([&] { in_task = Debugger::IsThreadPoolWorkerThread(); });
  group.wait();
#if LLVM_ENABLE_THREADS
  EXPECT_TRUE(in_task);
#else
  EXPECT_FALSE(in_task);
#endif
}

// A thread that holds a module's mutex while it waits for a thread pool task
// that loads the module's deferred symbols deadlocks with that task, see
// Module::GetMutex().  A watchdog thread reports it while the worker waits,
// rather than let it hang without a trace.  The test's handler stands in for
// the log, the warning and, in builds with assertions, the fatal error, so
// those aren't tested here.
TEST_F(SymtabTest, TestDeferredLoadDeadlockIsReported) {
#if !LLVM_ENABLE_THREADS
  GTEST_SKIP() << "the thread pool has no workers without threads";
#endif
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 [] { Debugger::Initialize(nullptr); });
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(100), llvm::Succeeded());
  ModuleSP module_sp = file.MakeModule();
  ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
  Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();

  auto reported = std::make_shared<std::promise<std::string>>();
  std::future<std::string> report = reported->get_future();
  Symtab::SetDeferredLoadDeadlockCheckForTesting(
      std::chrono::milliseconds(100), [reported](llvm::StringRef message) {
        reported->set_value(message.str());
      });
  llvm::scope_exit reset_check(
      [] { Symtab::ResetDeferredLoadDeadlockCheckForTesting(); });

  // The task group is declared before the lock, so that if an assertion below
  // returns early, the mutex is unlocked before the group waits for the task.
  llvm::ThreadPoolTaskGroup group(Debugger::GetThreadPool());
  std::unique_lock<std::recursive_mutex> module_lock(module_sp->GetMutex());
  group.async([symtab] { symtab->SymbolAtIndex(0); });
  ASSERT_EQ(report.wait_for(std::chrono::seconds(60)),
            std::future_status::ready)
      << "the deadlock wasn't reported";
  const std::string message = report.get();
  EXPECT_NE(message.find(module_sp->GetFileSpec().GetPath()), std::string::npos)
      << message;
  EXPECT_NE(message.find("Module::GetMutex()"), std::string::npos) << message;

  // With a handler, the worker goes on waiting after the report.  Let it have
  // the mutex.
  module_lock.unlock();
  group.wait();
  EXPECT_TRUE(symtab->AreSymbolsLoaded());
  EXPECT_EQ(symtab->GetNumSymbols(), file.GetNumSymbols());
}

// No deadlock is reported for a task that locks its own module's mutex first,
// as Module::PreloadSymbols() does on a ModuleList::PreloadSymbols() worker, or
// for a worker that waits briefly for a mutex that another thread holds without
// waiting for the worker.
TEST_F(SymtabTest, TestDeferredLoadOnWorkerWithoutDeadlock) {
#if !LLVM_ENABLE_THREADS
  GTEST_SKIP() << "the thread pool has no workers without threads";
#endif
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 [] { Debugger::Initialize(nullptr); });
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(100), llvm::Succeeded());
  auto num_reports = std::make_shared<std::atomic<int>>(0);
  auto count_reports = [num_reports](llvm::StringRef) { ++*num_reports; };
  llvm::scope_exit reset_check(
      [] { Symtab::ResetDeferredLoadDeadlockCheckForTesting(); });

  {
    SCOPED_TRACE("a task that locks its own module's mutex");
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    // Locking the mutex again to load the symbols never waits, so even no
    // time at all is long enough.
    Symtab::SetDeferredLoadDeadlockCheckForTesting(std::chrono::milliseconds(0),
                                                   count_reports);
    llvm::ThreadPoolTaskGroup group(Debugger::GetThreadPool());
    group.async([module_sp, symtab] {
      std::lock_guard<std::recursive_mutex> guard(module_sp->GetMutex());
      symtab->SymbolAtIndex(0);
    });
    group.wait();
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
  }

  {
    SCOPED_TRACE("a worker that waits briefly");
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp) << "loading the symbols should have been deferred";
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    Symtab::SetDeferredLoadDeadlockCheckForTesting(std::chrono::seconds(60),
                                                   count_reports);
    auto started = std::make_shared<std::promise<void>>();
    std::future<void> worker_started = started->get_future();
    llvm::ThreadPoolTaskGroup group(Debugger::GetThreadPool());
    std::unique_lock<std::recursive_mutex> module_lock(module_sp->GetMutex());
    group.async([started, symtab] {
      started->set_value();
      symtab->SymbolAtIndex(0);
    });
    // Hold the mutex for a while after the worker starts, so that it has to
    // wait for it, but not while waiting for the worker.  A watchdog that
    // didn't stop once the worker got the mutex would report at the 60 second
    // timeout.
    ASSERT_EQ(worker_started.wait_for(std::chrono::seconds(60)),
              std::future_status::ready);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    module_lock.unlock();
    group.wait();
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
  }

  EXPECT_EQ(num_reports->load(), 0);
}

TEST_F(SymtabTest, TestDecodeCStringMaps) {
  // Symbol tables save out the symbols, but they also save out the symbol table
  // name indexes. These name indexes are a map of sorted ConstString + T pairs
  // and when they are decoded from a file, they are no longer sorted since
  // ConstString objects can be sorted by "const char *" and the order in which
  // these strings are created won't be the same in a new process. We need to
  // ensure these name lookups happen correctly when we load the name indexes,
  // so this test loads a symbol table from a cache file from
  // "lldb/unittests/Symbol/Inputs/indexnames-symtab-cache" and make sure we
  // can correctly lookup each of the names in the symbol table.
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x2
  ncmds:           16
  sizeofcmds:      744
  flags:           0x200085
  reserved:        0x0
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __PAGEZERO
    vmaddr:          0
    vmsize:          4294967296
    fileoff:         0
    filesize:        0
    maxprot:         0
    initprot:        0
    nsects:          0
    flags:           0
  - cmd:             LC_SEGMENT_64
    cmdsize:         232
    segname:         __TEXT
    vmaddr:          4294967296
    vmsize:          16384
    fileoff:         0
    filesize:        16384
    maxprot:         5
    initprot:        5
    nsects:          2
    flags:           0
    Sections:
      - sectname:        __text
        segname:         __TEXT
        addr:            0x100003F64
        size:            76
        offset:          0x3F64
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x80000400
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         80018052C0035FD6E0028052C0035FD640048052C0035FD6FF8300D1FD7B01A9FD43009108008052E80B00B9BFC31FB8F4FFFF97F5FFFF97F6FFFF97E00B40B9FD7B41A9FF830091C0035FD6
      - sectname:        __unwind_info
        segname:         __TEXT
        addr:            0x100003FB0
        size:            80
        offset:          0x3FB0
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         010000001C000000000000001C000000000000001C00000002000000643F00003400000034000000B13F00000000000034000000030000000C0002001400020000000001180000000000000400000002
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __LINKEDIT
    vmaddr:          4294983680
    vmsize:          16384
    fileoff:         16384
    filesize:        994
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_DYLD_CHAINED_FIXUPS
    cmdsize:         16
    dataoff:         16384
    datasize:        56
  - cmd:             LC_DYLD_EXPORTS_TRIE
    cmdsize:         16
    dataoff:         16440
    datasize:        80
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          16528
    nsyms:           25
    stroff:          16928
    strsize:         176
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       20
    iextdefsym:      20
    nextdefsym:      5
    iundefsym:       25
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
  - cmd:             LC_LOAD_DYLINKER
    cmdsize:         32
    name:            12
    Content:         '/usr/lib/dyld'
    ZeroPadBytes:    7
  - cmd:             LC_UUID
    cmdsize:         24
    uuid:            3E94866E-0D1A-39BD-975B-64E8F1FDBAAE
  - cmd:             LC_BUILD_VERSION
    cmdsize:         32
    platform:        1
    minos:           786432
    sdk:             787200
    ntools:          1
    Tools:
      - tool:            3
        version:         49938432
  - cmd:             LC_SOURCE_VERSION
    cmdsize:         16
    version:         0
  - cmd:             LC_MAIN
    cmdsize:         24
    entryoff:        16252
    stacksize:       0
  - cmd:             LC_LOAD_DYLIB
    cmdsize:         56
    dylib:
      name:            24
      timestamp:       2
      current_version: 85943299
      compatibility_version: 65536
    Content:         '/usr/lib/libSystem.B.dylib'
    ZeroPadBytes:    6
  - cmd:             LC_FUNCTION_STARTS
    cmdsize:         16
    dataoff:         16520
    datasize:        8
  - cmd:             LC_DATA_IN_CODE
    cmdsize:         16
    dataoff:         16528
    datasize:        0
  - cmd:             LC_CODE_SIGNATURE
    cmdsize:         16
    dataoff:         17104
    datasize:        274
LinkEditData:
  NameList:
    - n_strx:          43
      n_type:          0x64
      n_sect:          0
      n_desc:          0
      n_value:         0
    - n_strx:          91
      n_type:          0x64
      n_sect:          0
      n_desc:          0
      n_value:         0
    - n_strx:          98
      n_type:          0x66
      n_sect:          0
      n_desc:          1
      n_value:         1651098491
    - n_strx:          1
      n_type:          0x2E
      n_sect:          1
      n_desc:          0
      n_value:         4294983524
    - n_strx:          152
      n_type:          0x24
      n_sect:          1
      n_desc:          0
      n_value:         4294983524
    - n_strx:          1
      n_type:          0x24
      n_sect:          0
      n_desc:          0
      n_value:         8
    - n_strx:          1
      n_type:          0x4E
      n_sect:          1
      n_desc:          0
      n_value:         8
    - n_strx:          1
      n_type:          0x2E
      n_sect:          1
      n_desc:          0
      n_value:         4294983532
    - n_strx:          157
      n_type:          0x24
      n_sect:          1
      n_desc:          0
      n_value:         4294983532
    - n_strx:          1
      n_type:          0x24
      n_sect:          0
      n_desc:          0
      n_value:         8
    - n_strx:          1
      n_type:          0x4E
      n_sect:          1
      n_desc:          0
      n_value:         8
    - n_strx:          1
      n_type:          0x2E
      n_sect:          1
      n_desc:          0
      n_value:         4294983540
    - n_strx:          162
      n_type:          0x24
      n_sect:          1
      n_desc:          0
      n_value:         4294983540
    - n_strx:          1
      n_type:          0x24
      n_sect:          0
      n_desc:          0
      n_value:         8
    - n_strx:          1
      n_type:          0x4E
      n_sect:          1
      n_desc:          0
      n_value:         8
    - n_strx:          1
      n_type:          0x2E
      n_sect:          1
      n_desc:          0
      n_value:         4294983548
    - n_strx:          167
      n_type:          0x24
      n_sect:          1
      n_desc:          0
      n_value:         4294983548
    - n_strx:          1
      n_type:          0x24
      n_sect:          0
      n_desc:          0
      n_value:         52
    - n_strx:          1
      n_type:          0x4E
      n_sect:          1
      n_desc:          0
      n_value:         52
    - n_strx:          1
      n_type:          0x64
      n_sect:          1
      n_desc:          0
      n_value:         0
    - n_strx:          2
      n_type:          0xF
      n_sect:          1
      n_desc:          16
      n_value:         4294967296
    - n_strx:          22
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         4294983532
    - n_strx:          27
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         4294983540
    - n_strx:          32
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         4294983524
    - n_strx:          37
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         4294983548
  StringTable:
    - ' '
    - __mh_execute_header
    - _bar
    - _baz
    - _foo
    - _main
    - '/Users/gclayton/Documents/objfiles/index-names/'
    - main.c
    - '/Users/gclayton/Documents/objfiles/index-names/main.o'
    - _foo
    - _bar
    - _baz
    - _main
    - ''
    - ''
    - ''
  FunctionStarts:  [ 0x3F64, 0x3F6C, 0x3F74, 0x3F7C ]
...
)");
  // This data was taken from a hex dump of the object file from the above yaml
  // and hexdumped so we can load the cache data in this test.
  const uint8_t symtab_cache_bytes[] = {
      0x01, 0x10, 0x3e, 0x94, 0x86, 0x6e, 0x0d, 0x1a, 0x39, 0xbd, 0x97, 0x5b,
      0x64, 0xe8, 0xf1, 0xfd, 0xba, 0xae, 0xff, 0x53, 0x54, 0x41, 0x42, 0x91,
      0x00, 0x00, 0x00, 0x00, 0x2f, 0x55, 0x73, 0x65, 0x72, 0x73, 0x2f, 0x67,
      0x63, 0x6c, 0x61, 0x79, 0x74, 0x6f, 0x6e, 0x2f, 0x44, 0x6f, 0x63, 0x75,
      0x6d, 0x65, 0x6e, 0x74, 0x73, 0x2f, 0x6f, 0x62, 0x6a, 0x66, 0x69, 0x6c,
      0x65, 0x73, 0x2f, 0x69, 0x6e, 0x64, 0x65, 0x78, 0x2d, 0x6e, 0x61, 0x6d,
      0x65, 0x73, 0x2f, 0x6d, 0x61, 0x69, 0x6e, 0x2e, 0x63, 0x00, 0x2f, 0x55,
      0x73, 0x65, 0x72, 0x73, 0x2f, 0x67, 0x63, 0x6c, 0x61, 0x79, 0x74, 0x6f,
      0x6e, 0x2f, 0x44, 0x6f, 0x63, 0x75, 0x6d, 0x65, 0x6e, 0x74, 0x73, 0x2f,
      0x6f, 0x62, 0x6a, 0x66, 0x69, 0x6c, 0x65, 0x73, 0x2f, 0x69, 0x6e, 0x64,
      0x65, 0x78, 0x2d, 0x6e, 0x61, 0x6d, 0x65, 0x73, 0x2f, 0x6d, 0x61, 0x69,
      0x6e, 0x2e, 0x6f, 0x00, 0x66, 0x6f, 0x6f, 0x00, 0x62, 0x61, 0x72, 0x00,
      0x62, 0x61, 0x7a, 0x00, 0x6d, 0x61, 0x69, 0x6e, 0x00, 0x5f, 0x6d, 0x68,
      0x5f, 0x65, 0x78, 0x65, 0x63, 0x75, 0x74, 0x65, 0x5f, 0x68, 0x65, 0x61,
      0x64, 0x65, 0x72, 0x00, 0x53, 0x59, 0x4d, 0x42,
      // clang-format off
      0x06, 0x00, 0x00, 0x00, // Symtab.cpp's CURRENT_CACHE_VERSION
      0x03, 0x00, 0x00, 0x00, // Has a debug map and source files
      // clang-format on
      0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x2a,
      0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x64, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0x20, 0x01, 0x37,
      0x00, 0x00, 0x00, 0x00, 0x7b, 0xc3, 0x69, 0x62, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x66, 0x00,
      0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x32, 0x01, 0x6d, 0x00, 0x00,
      0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x02, 0x32, 0x01, 0x71, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x00,
      0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x32, 0x01, 0x75, 0x00, 0x00,
      0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x02, 0x32, 0x01, 0x79, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x34, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x00,
      0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x12, 0x01, 0x7e, 0x00, 0x00,
      0x00, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x64, 0x3f, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x10, 0x00, 0x0f, 0x00, 0x01, 0x00, 0x43, 0x4d, 0x41, 0x50,
      0x07, 0x00, 0x00, 0x00, 0x79, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00,
      0x7e, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x37, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
      0x6d, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x71, 0x00, 0x00, 0x00,
      0x03, 0x00, 0x00, 0x00, 0x75, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00};

  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);

  // Test encoding and decoding an empty symbol table.
  DataExtractor data(symtab_cache_bytes, sizeof(symtab_cache_bytes),
                     eByteOrderLittle, 8);
  Symtab symtab(objfile);
  offset_t data_offset = 0;
  const bool success = symtab.Decode(data, &data_offset);
  ASSERT_EQ(success, true);
  // The yaml contains N_SO and N_OSO debug map symbols.
  EXPECT_TRUE(symtab.HasDebugMap());
  EXPECT_TRUE(symtab.HasSourceFiles());

  // Now make sure that name lookup works for all symbols. This indicates that
  // the Symtab::NameToIndexMap was decoded correctly and works as expected.
  const Symbol *symbol = nullptr;
  symbol = symtab.FindFirstSymbolWithNameAndType(ConstString("main"),
                                                 eSymbolTypeCode,
                                                 Symtab::eDebugAny,
                                                 Symtab::eVisibilityAny);
  ASSERT_NE(symbol, nullptr);
  symbol = symtab.FindFirstSymbolWithNameAndType(ConstString("foo"),
                                                 eSymbolTypeCode,
                                                 Symtab::eDebugAny,
                                                 Symtab::eVisibilityAny);
  ASSERT_NE(symbol, nullptr);
  symbol = symtab.FindFirstSymbolWithNameAndType(ConstString("bar"),
                                                 eSymbolTypeCode,
                                                 Symtab::eDebugAny,
                                                 Symtab::eVisibilityAny);
  ASSERT_NE(symbol, nullptr);
  symbol = symtab.FindFirstSymbolWithNameAndType(ConstString("baz"),
                                                 eSymbolTypeCode,
                                                 Symtab::eDebugAny,
                                                 Symtab::eVisibilityAny);
  ASSERT_NE(symbol, nullptr);

  // Lookups and building the Bloom filters use name index entries as symbol
  // indexes without checking them, so a file with an out-of-range one can't be
  // used.
  std::vector<uint8_t> bad_bytes(std::begin(symtab_cache_bytes),
                                 std::end(symtab_cache_bytes));
  llvm::StringRef bad_str(reinterpret_cast<const char *>(bad_bytes.data()),
                          bad_bytes.size());
  const size_t cmap_offset = bad_str.find("CMAP");
  ASSERT_NE(cmap_offset, llvm::StringRef::npos);
  // After the identifier and the number of entries, the first entry's string
  // table offset and then its value.
  const size_t value_offset = cmap_offset + 4 + 4 + 4;
  ASSERT_LE(value_offset + 4, bad_bytes.size());
  llvm::support::endian::write32le(&bad_bytes[value_offset],
                                   symtab.GetNumSymbols());
  DataExtractor bad_data(bad_bytes.data(), bad_bytes.size(), eByteOrderLittle,
                         8);
  Symtab bad_symtab(objfile);
  data_offset = 0;
  EXPECT_FALSE(bad_symtab.Decode(bad_data, &data_offset));
  // Nothing is left behind for the caller to parse the symbol table on top of.
  EXPECT_EQ(bad_symtab.GetNumSymbols(), 0u);
}

TEST_F(SymtabTest, TestSymbolFileCreatedOnDemand) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
  Entry:           0x0000000000400180
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
  - Name:            .data
    Type:            SHT_PROGBITS
    Flags:           [ SHF_WRITE, SHF_ALLOC ]
    Address:         0x0000000000601000
    AddressAlign:    0x0000000000000004
    Content:         2F000000
Symbols:
  - Name:            _start
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
  - Name:            global_data
    Type:            STT_OBJECT
    Section:         .data
    Value:           0x0000000000601000
    Size:            0x0000000000000004
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  // The symbol file should not be created by default.
  Symtab *module_symtab = module_sp->GetSymtab(/*can_create=*/false);
  ASSERT_EQ(module_symtab, nullptr);

  // But it should be created on demand.
  module_symtab = module_sp->GetSymtab(/*can_create=*/true);
  ASSERT_NE(module_symtab, nullptr);
  ASSERT_NE(module_symtab->FindFirstSymbolWithNameAndType(
                ConstString("_start"), eSymbolTypeCode, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);
  ASSERT_NE(module_symtab->FindFirstSymbolWithNameAndType(
                ConstString("global_data"), eSymbolTypeData, Symtab::eDebugAny,
                Symtab::eVisibilityAny),
            nullptr);

  // And we should be able to get it again once it has been created.
  Symtab *cached_module_symtab = module_sp->GetSymtab(/*can_create=*/false);
  ASSERT_EQ(module_symtab, cached_module_symtab);

  SymbolFile *symbol_file = module_sp->GetSymbolFile();
  ASSERT_NE(symbol_file, nullptr);
  EXPECT_EQ(symbol_file->GetPluginName(),
            SymbolFileSymtab::GetPluginNameStatic());
  EXPECT_EQ(symbol_file->GetAbilities(),
            static_cast<uint32_t>(SymbolFile::Symbols));

  // There are no source file symbols, so there are no compile units, and
  // finding that out doesn't require building the symbol indexes.
  EXPECT_EQ(symbol_file->GetNumCompileUnits(), 0u);
  SymbolFileSymtabTester tester(module_sp->GetObjectFile()->shared_from_this());
  EXPECT_EQ(tester.GetNumCompileUnits(), 0u);
  EXPECT_FALSE(tester.SymbolIndexesInitialized());
}

TEST_F(SymtabTest, TestSymbolTableCreatedOnDemand) {
  const char *yamldata = R"(
--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_EXEC
  Machine: EM_386
DWARF:
  debug_abbrev:
    - Table:
        - Code:            0x00000001
          Tag:             DW_TAG_compile_unit
          Children:        DW_CHILDREN_no
          Attributes:
            - Attribute:       DW_AT_addr_base
              Form:            DW_FORM_sec_offset
  debug_info:
    - Version:         5
      AddrSize:        4
      UnitType:        DW_UT_compile
      Entries:
        - AbbrCode:        0x00000001
          Values:
            - Value:           0x8 # Offset of the first Address past the header
        - AbbrCode:        0x0
  debug_addr:
    - Version: 5
      AddressSize: 4
      Entries:
        - Address: 0x1234
        - Address: 0x5678
  debug_line:
    - Length:          42
      Version:         2
      PrologueLength:  36
      MinInstLength:   1
      DefaultIsStmt:   1
      LineBase:        251
      LineRange:       14
      OpcodeBase:      13
      StandardOpcodeLengths: [ 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1 ]
      IncludeDirs:
        - '/tmp'
      Files:
        - Name:            main.cpp
          DirIdx:          1
          ModTime:         0
          Length:          0
)";
  llvm::Expected<TestFile> file = TestFile::fromYaml(yamldata);
  EXPECT_THAT_EXPECTED(file, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(file->moduleSpec());

  SymbolFile *symbol_file = module_sp->GetSymbolFile();
  // At this point, the symbol table is not created. This is because the above
  // yaml data contains the necessary sections in order for
  // SymbolFileDWARF::CalculateAbilities() to identify all abilities, saving it
  // from calling SymbolFileDWARFDebugMap::CalculateAbilities(), which
  // eventually loads the symbol table, which we don't want.

  // The symbol table should not be created if asked not to.
  Symtab *symtab = symbol_file->GetSymtab(/*can_create=*/false);
  ASSERT_EQ(symtab, nullptr);

  // But it should be created on demand.
  symtab = symbol_file->GetSymtab(/*can_create=*/true);
  ASSERT_NE(symtab, nullptr);

  // And we should be able to get it again once it has been created.
  Symtab *cached_symtab = symbol_file->GetSymtab(/*can_create=*/false);
  ASSERT_EQ(symtab, cached_symtab);
}

TEST_F(SymtabTest, TestSymbolTableRelativeFileAddresses) {
  // Section-relative addresses in a serialized symbol table are expressed
  // as a section ID and an offset within that section.  It is possible
  // for a binary to be zero-address offset initially, but then included
  // in a Darwin shared cache with its segments slid to non-zero file
  // addresses, not all by the same amount -- with the same filename and
  // UUID.  The serialized symtab must work for all of them.
  //
  // static int c = 10;
  // int d = 20;
  // int foo() { return c; }
  // int bar() { return foo() + d; }
  // int main() { int var = bar() + c; return var; }
  //
  // clang -dynamiclib -mmacosx-version-min=11 -o liba.dylib a.c
  // obj2yaml liba.dylib > zero.yaml
  // clang -image_base 0x3c000 -dynamiclib -mmacosx-version-min=11 -o liba.dylib
  // a.c obj2yaml liba.dylib > nonzero.yaml
  //
  // hand-edit the UUID from one of them to match the other.
  // Any macOS version higher than 11 results in chained fixups in the binary,
  // and you can't compile the dylib to a non-zero offset with chained fixups.
  //
  // A third YAML is the non-zero one with __DATA and __LINKEDIT moved
  // to 0x100000 and 0x104000, sliding them by a different amount than
  // __TEXT, as the shared cache builder does.
  //
  // All three YAMLs are serialized into a buffer, and we compare the
  // buffers -- they must be byte-by-byte identical.  Then buffers are
  // decoded with a different binary's ObjectFile, and must produce that
  // binary's symbols.

  auto ExpectedFileZeroOffset = TestFile::fromYaml(R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x6
  ncmds:           14
  sizeofcmds:      824
  flags:           0x100085
  reserved:        0x0
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         232
    segname:         __TEXT
    vmaddr:          0
    vmsize:          16384
    fileoff:         0
    filesize:        16384
    maxprot:         5
    initprot:        5
    nsects:          2
    flags:           0
    Sections:
      - sectname:        __text
        segname:         __TEXT
        addr:            0x388
        size:            96
        offset:          0x388
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x80000400
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         28000090000540B9C0035FD6FD7BBFA9FD030091FBFFFF9728000090080140B90000080BFD7BC1A8C0035FD6FF8300D1FD7B01A9FD430091BFC31FB8F4FFFF9728000090080540B90800080BE80B00B9E00B40B9FD7B41A9FF830091C0035FD6
      - sectname:        __unwind_info
        segname:         __TEXT
        addr:            0x3E8
        size:            96
        offset:          0x3E8
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         010000001C000000000000001C000000000000001C00000002000000880300004000000040000000E90300000000000040000000000000000000000000000000030000000C00020014000200000000000C000001000000020000000400000000
  - cmd:             LC_SEGMENT_64
    cmdsize:         152
    segname:         __DATA
    vmaddr:          16384
    vmsize:          16384
    fileoff:         16384
    filesize:        16384
    maxprot:         3
    initprot:        3
    nsects:          1
    flags:           0
    Sections:
      - sectname:        __data
        segname:         __DATA
        addr:            0x4000
        size:            8
        offset:          0x4000
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         140000000A000000
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __LINKEDIT
    vmaddr:          32768
    vmsize:          16384
    fileoff:         32768
    filesize:        584
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_ID_DYLIB
    cmdsize:         40
    dylib:
      name:            24
      timestamp:       1
      current_version: 0
      compatibility_version: 0
    Content:         liba.dylib
    ZeroPadBytes:    6
  - cmd:             LC_DYLD_INFO_ONLY
    cmdsize:         48
    rebase_off:      0
    rebase_size:     0
    bind_off:        0
    bind_size:       0
    weak_bind_off:   0
    weak_bind_size:  0
    lazy_bind_off:   0
    lazy_bind_size:  0
    export_off:      32768
    export_size:     56
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          32832
    nsyms:           5
    stroff:          32912
    strsize:         24
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       1
    iextdefsym:      1
    nextdefsym:      4
    iundefsym:       5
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
    uuid:            9927BB37-87F9-3AAA-B3C2-98C5C531CBD5
  - cmd:             LC_BUILD_VERSION
    cmdsize:         32
    platform:        1
    minos:           720896
    sdk:             1769472
    ntools:          1
    Tools:
      - tool:            3
        version:         1771897088
  - cmd:             LC_SOURCE_VERSION
    cmdsize:         16
    version:         0
  - cmd:             LC_LOAD_DYLIB
    cmdsize:         56
    dylib:
      name:            24
      timestamp:       2
      current_version: 89063424
      compatibility_version: 65536
    Content:         '/usr/lib/libSystem.B.dylib'
    ZeroPadBytes:    6
  - cmd:             LC_FUNCTION_STARTS
    cmdsize:         16
    dataoff:         32824
    datasize:        8
  - cmd:             LC_DATA_IN_CODE
    cmdsize:         16
    dataoff:         32832
    datasize:        0
  - cmd:             LC_CODE_SIGNATURE
    cmdsize:         16
    dataoff:         32944
    datasize:        408
LinkEditData:
  ExportTrie:
    TerminalSize:    0
    NodeOffset:      0
    Name:            ''
    Flags:           0x0
    Address:         0x0
    Other:           0x0
    ImportName:      ''
    Children:
      - TerminalSize:    0
        NodeOffset:      30
        Name:            _
        Flags:           0x0
        Address:         0x0
        Other:           0x0
        ImportName:      ''
        Children:
          - TerminalSize:    3
            NodeOffset:      9
            Name:            bar
            Flags:           0x0
            Address:         0x394
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    4
            NodeOffset:      14
            Name:            d
            Flags:           0x0
            Address:         0x4000
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    3
            NodeOffset:      20
            Name:            foo
            Flags:           0x0
            Address:         0x388
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    3
            NodeOffset:      25
            Name:            main
            Flags:           0x0
            Address:         0x3B4
            Other:           0x0
            ImportName:      ''
  NameList:
    - n_strx:          21
      n_type:          0xE
      n_sect:          3
      n_desc:          0
      n_value:         16388
    - n_strx:          2
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         916
    - n_strx:          7
      n_type:          0xF
      n_sect:          3
      n_desc:          0
      n_value:         16384
    - n_strx:          10
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         904
    - n_strx:          15
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         948
  StringTable:
    - ' '
    - _bar
    - _d
    - _foo
    - _main
    - _c
  FunctionStarts:  [ 0x388, 0x394, 0x3B4 ]
...
)");

  auto ExpectedFileNonZeroOffset = TestFile::fromYaml(R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x6
  ncmds:           14
  sizeofcmds:      824
  flags:           0x100085
  reserved:        0x0
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         232
    segname:         __TEXT
    vmaddr:          245760
    vmsize:          16384
    fileoff:         0
    filesize:        16384
    maxprot:         5
    initprot:        5
    nsects:          2
    flags:           0
    Sections:
      - sectname:        __text
        segname:         __TEXT
        addr:            0x3C388
        size:            96
        offset:          0x388
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x80000400
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         28000090000540B9C0035FD6FD7BBFA9FD030091FBFFFF9728000090080140B90000080BFD7BC1A8C0035FD6FF8300D1FD7B01A9FD430091BFC31FB8F4FFFF9728000090080540B90800080BE80B00B9E00B40B9FD7B41A9FF830091C0035FD6
      - sectname:        __unwind_info
        segname:         __TEXT
        addr:            0x3C3E8
        size:            96
        offset:          0x3E8
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         010000001C000000000000001C000000000000001C00000002000000880300004000000040000000E90300000000000040000000000000000000000000000000030000000C00020014000200000000000C000001000000020000000400000000
  - cmd:             LC_SEGMENT_64
    cmdsize:         152
    segname:         __DATA
    vmaddr:          262144
    vmsize:          16384
    fileoff:         16384
    filesize:        16384
    maxprot:         3
    initprot:        3
    nsects:          1
    flags:           0
    Sections:
      - sectname:        __data
        segname:         __DATA
        addr:            0x40000
        size:            8
        offset:          0x4000
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         140000000A000000
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __LINKEDIT
    vmaddr:          278528
    vmsize:          16384
    fileoff:         32768
    filesize:        584
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_ID_DYLIB
    cmdsize:         40
    dylib:
      name:            24
      timestamp:       1
      current_version: 0
      compatibility_version: 0
    Content:         liba.dylib
    ZeroPadBytes:    6
  - cmd:             LC_DYLD_INFO_ONLY
    cmdsize:         48
    rebase_off:      0
    rebase_size:     0
    bind_off:        0
    bind_size:       0
    weak_bind_off:   0
    weak_bind_size:  0
    lazy_bind_off:   0
    lazy_bind_size:  0
    export_off:      32768
    export_size:     56
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          32832
    nsyms:           5
    stroff:          32912
    strsize:         24
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       1
    iextdefsym:      1
    nextdefsym:      4
    iundefsym:       5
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
    uuid:            9927BB37-87F9-3AAA-B3C2-98C5C531CBD5
  - cmd:             LC_BUILD_VERSION
    cmdsize:         32
    platform:        1
    minos:           720896
    sdk:             1769472
    ntools:          1
    Tools:
      - tool:            3
        version:         1771897088
  - cmd:             LC_SOURCE_VERSION
    cmdsize:         16
    version:         0
  - cmd:             LC_LOAD_DYLIB
    cmdsize:         56
    dylib:
      name:            24
      timestamp:       2
      current_version: 89063424
      compatibility_version: 65536
    Content:         '/usr/lib/libSystem.B.dylib'
    ZeroPadBytes:    6
  - cmd:             LC_FUNCTION_STARTS
    cmdsize:         16
    dataoff:         32824
    datasize:        8
  - cmd:             LC_DATA_IN_CODE
    cmdsize:         16
    dataoff:         32832
    datasize:        0
  - cmd:             LC_CODE_SIGNATURE
    cmdsize:         16
    dataoff:         32944
    datasize:        408
LinkEditData:
  ExportTrie:
    TerminalSize:    0
    NodeOffset:      0
    Name:            ''
    Flags:           0x0
    Address:         0x0
    Other:           0x0
    ImportName:      ''
    Children:
      - TerminalSize:    0
        NodeOffset:      30
        Name:            _
        Flags:           0x0
        Address:         0x0
        Other:           0x0
        ImportName:      ''
        Children:
          - TerminalSize:    3
            NodeOffset:      9
            Name:            bar
            Flags:           0x0
            Address:         0x394
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    4
            NodeOffset:      14
            Name:            d
            Flags:           0x0
            Address:         0x4000
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    3
            NodeOffset:      20
            Name:            foo
            Flags:           0x0
            Address:         0x388
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    3
            NodeOffset:      25
            Name:            main
            Flags:           0x0
            Address:         0x3B4
            Other:           0x0
            ImportName:      ''
  NameList:
    - n_strx:          21
      n_type:          0xE
      n_sect:          3
      n_desc:          0
      n_value:         262148
    - n_strx:          2
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         246676
    - n_strx:          7
      n_type:          0xF
      n_sect:          3
      n_desc:          0
      n_value:         262144
    - n_strx:          10
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         246664
    - n_strx:          15
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         246708
  StringTable:
    - ' '
    - _bar
    - _d
    - _foo
    - _main
    - _c
  FunctionStarts:  [ 0x388, 0x394, 0x3B4 ]
...
)");

  auto ExpectedFileSplitOffset = TestFile::fromYaml(R"(
--- !mach-o
IsLittleEndian:  true
FileHeader:
  magic:           0xFEEDFACF
  cputype:         0x100000C
  cpusubtype:      0x0
  filetype:        0x6
  ncmds:           14
  sizeofcmds:      824
  flags:           0x100085
  reserved:        0x0
LoadCommands:
  - cmd:             LC_SEGMENT_64
    cmdsize:         232
    segname:         __TEXT
    vmaddr:          245760
    vmsize:          16384
    fileoff:         0
    filesize:        16384
    maxprot:         5
    initprot:        5
    nsects:          2
    flags:           0
    Sections:
      - sectname:        __text
        segname:         __TEXT
        addr:            0x3C388
        size:            96
        offset:          0x388
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x80000400
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         28000090000540B9C0035FD6FD7BBFA9FD030091FBFFFF9728000090080140B90000080BFD7BC1A8C0035FD6FF8300D1FD7B01A9FD430091BFC31FB8F4FFFF9728000090080540B90800080BE80B00B9E00B40B9FD7B41A9FF830091C0035FD6
      - sectname:        __unwind_info
        segname:         __TEXT
        addr:            0x3C3E8
        size:            96
        offset:          0x3E8
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         010000001C000000000000001C000000000000001C00000002000000880300004000000040000000E90300000000000040000000000000000000000000000000030000000C00020014000200000000000C000001000000020000000400000000
  - cmd:             LC_SEGMENT_64
    cmdsize:         152
    segname:         __DATA
    vmaddr:          1048576
    vmsize:          16384
    fileoff:         16384
    filesize:        16384
    maxprot:         3
    initprot:        3
    nsects:          1
    flags:           0
    Sections:
      - sectname:        __data
        segname:         __DATA
        addr:            0x100000
        size:            8
        offset:          0x4000
        align:           2
        reloff:          0x0
        nreloc:          0
        flags:           0x0
        reserved1:       0x0
        reserved2:       0x0
        reserved3:       0x0
        content:         140000000A000000
  - cmd:             LC_SEGMENT_64
    cmdsize:         72
    segname:         __LINKEDIT
    vmaddr:          1064960
    vmsize:          16384
    fileoff:         32768
    filesize:        584
    maxprot:         1
    initprot:        1
    nsects:          0
    flags:           0
  - cmd:             LC_ID_DYLIB
    cmdsize:         40
    dylib:
      name:            24
      timestamp:       1
      current_version: 0
      compatibility_version: 0
    Content:         liba.dylib
    ZeroPadBytes:    6
  - cmd:             LC_DYLD_INFO_ONLY
    cmdsize:         48
    rebase_off:      0
    rebase_size:     0
    bind_off:        0
    bind_size:       0
    weak_bind_off:   0
    weak_bind_size:  0
    lazy_bind_off:   0
    lazy_bind_size:  0
    export_off:      32768
    export_size:     56
  - cmd:             LC_SYMTAB
    cmdsize:         24
    symoff:          32832
    nsyms:           5
    stroff:          32912
    strsize:         24
  - cmd:             LC_DYSYMTAB
    cmdsize:         80
    ilocalsym:       0
    nlocalsym:       1
    iextdefsym:      1
    nextdefsym:      4
    iundefsym:       5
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
    uuid:            9927BB37-87F9-3AAA-B3C2-98C5C531CBD5
  - cmd:             LC_BUILD_VERSION
    cmdsize:         32
    platform:        1
    minos:           720896
    sdk:             1769472
    ntools:          1
    Tools:
      - tool:            3
        version:         1771897088
  - cmd:             LC_SOURCE_VERSION
    cmdsize:         16
    version:         0
  - cmd:             LC_LOAD_DYLIB
    cmdsize:         56
    dylib:
      name:            24
      timestamp:       2
      current_version: 89063424
      compatibility_version: 65536
    Content:         '/usr/lib/libSystem.B.dylib'
    ZeroPadBytes:    6
  - cmd:             LC_FUNCTION_STARTS
    cmdsize:         16
    dataoff:         32824
    datasize:        8
  - cmd:             LC_DATA_IN_CODE
    cmdsize:         16
    dataoff:         32832
    datasize:        0
  - cmd:             LC_CODE_SIGNATURE
    cmdsize:         16
    dataoff:         32944
    datasize:        408
LinkEditData:
  ExportTrie:
    TerminalSize:    0
    NodeOffset:      0
    Name:            ''
    Flags:           0x0
    Address:         0x0
    Other:           0x0
    ImportName:      ''
    Children:
      - TerminalSize:    0
        NodeOffset:      30
        Name:            _
        Flags:           0x0
        Address:         0x0
        Other:           0x0
        ImportName:      ''
        Children:
          - TerminalSize:    3
            NodeOffset:      9
            Name:            bar
            Flags:           0x0
            Address:         0x394
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    4
            NodeOffset:      14
            Name:            d
            Flags:           0x0
            Address:         0xC4000
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    3
            NodeOffset:      20
            Name:            foo
            Flags:           0x0
            Address:         0x388
            Other:           0x0
            ImportName:      ''
          - TerminalSize:    3
            NodeOffset:      25
            Name:            main
            Flags:           0x0
            Address:         0x3B4
            Other:           0x0
            ImportName:      ''
  NameList:
    - n_strx:          21
      n_type:          0xE
      n_sect:          3
      n_desc:          0
      n_value:         1048580
    - n_strx:          2
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         246676
    - n_strx:          7
      n_type:          0xF
      n_sect:          3
      n_desc:          0
      n_value:         1048576
    - n_strx:          10
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         246664
    - n_strx:          15
      n_type:          0xF
      n_sect:          1
      n_desc:          0
      n_value:         246708
  StringTable:
    - ' '
    - _bar
    - _d
    - _foo
    - _main
    - _c
  FunctionStarts:  [ 0x388, 0x394, 0x3B4 ]
...
)");

  //
  // Create a binary for the 0-address YAML, serialize it
  // to a buffer.
  //
  ASSERT_THAT_EXPECTED(ExpectedFileZeroOffset, llvm::Succeeded());
  auto zero_module_sp =
      std::make_shared<Module>(ExpectedFileZeroOffset->moduleSpec());
  ObjectFile *zero_objfile = zero_module_sp->GetObjectFile();
  ASSERT_NE(zero_objfile, nullptr);
  // This dylib has no N_SO or N_OSO symbols.
  CheckParsedHasSourceFilesAndDebugMap(zero_objfile, /*has_source_files=*/false,
                                       /*has_debug_map=*/false);

  Symtab *zero_module_symtab = zero_module_sp->GetSymtab();
  zero_module_symtab->PreloadSymbols();
  const uint8_t addr_size = 8;

  DataEncoder zero_file(eByteOrderLittle, addr_size);
  zero_module_symtab->Encode(zero_file);
  llvm::ArrayRef<uint8_t> zero_filebytes = zero_file.GetData();

  //
  // Create a binary for the non-0-address YAML, serialize it
  // to a buffer.
  //
  ASSERT_THAT_EXPECTED(ExpectedFileNonZeroOffset, llvm::Succeeded());
  auto nonzero_module_sp =
      std::make_shared<Module>(ExpectedFileNonZeroOffset->moduleSpec());
  ObjectFile *nonzero_objfile = nonzero_module_sp->GetObjectFile();
  ASSERT_NE(nonzero_objfile, nullptr);

  Symtab *nonzero_module_symtab = nonzero_module_sp->GetSymtab();
  ASSERT_NE(nonzero_module_symtab, nullptr);
  nonzero_module_symtab->PreloadSymbols();

  DataEncoder nonzero_file(eByteOrderLittle, addr_size);
  nonzero_module_symtab->Encode(nonzero_file);
  llvm::ArrayRef<uint8_t> nonzero_filebytes = nonzero_file.GetData();

  //
  // Create a binary for the split-slide YAML, serialize it
  // to a buffer.
  //
  ASSERT_THAT_EXPECTED(ExpectedFileSplitOffset, llvm::Succeeded());
  auto split_module_sp =
      std::make_shared<Module>(ExpectedFileSplitOffset->moduleSpec());
  ObjectFile *split_objfile = split_module_sp->GetObjectFile();
  ASSERT_NE(split_objfile, nullptr);

  Symtab *split_module_symtab = split_module_sp->GetSymtab();
  ASSERT_NE(split_module_symtab, nullptr);
  split_module_symtab->PreloadSymbols();

  DataEncoder split_file(eByteOrderLittle, addr_size);
  split_module_symtab->Encode(split_file);
  llvm::ArrayRef<uint8_t> split_filebytes = split_file.GetData();

  //
  // Compare the serialized buffers, they must be identical.
  //
  ASSERT_EQ(zero_filebytes, nonzero_filebytes);
  ASSERT_EQ(zero_filebytes, split_filebytes);

  //
  // Decoding one binary's serialized symtab with another binary's
  // ObjectFile must yield that binary's own symbols.
  //
  DecodeAndCompare(zero_filebytes, *nonzero_module_symtab);
  DecodeAndCompare(zero_filebytes, *split_module_symtab);
  DecodeAndCompare(split_filebytes, *zero_module_symtab);

  //
  // Test that the symtabs round-trip through serialization and yield
  // the same Symtab as the original binary.
  //
  EncodeDecode(*zero_module_symtab);
  EncodeDecode(*nonzero_module_symtab);
  EncodeDecode(*split_module_symtab);
}

TEST_F(SymtabTest, TestGetSymtabState) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
Symbols:
  - Name:            _start
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  // Getting the state doesn't create the symbol table.
  EXPECT_EQ(module_sp->GetSymtabState(), eSymtabStateNone);
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  EXPECT_EQ(objfile->GetSymtab(/*can_create=*/false), nullptr);
  EXPECT_EQ(module_sp->GetSymtabState(), eSymtabStateNone);

  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);
  EXPECT_EQ(module_sp->GetSymtabState(), eSymtabStateParsedFromObjectFile);

  // Getting the state doesn't wait for the symbol table's mutex, which is held
  // while the symbol table is being parsed.
  std::unique_lock<std::recursive_mutex> lock(symtab->GetMutex());
  std::future<uint32_t> state = std::async(
      std::launch::async, [&] { return module_sp->GetSymtabState(); });
  std::future_status status = state.wait_for(std::chrono::seconds(30));
  lock.unlock();
  ASSERT_EQ(status, std::future_status::ready);
  EXPECT_EQ(state.get(), eSymtabStateParsedFromObjectFile);
}

namespace {
/// A SymbolFile whose AddOrModifySymbols only changes a symbol that is already
/// in the symbol table, as SymbolFileWasm does with mangled names.
class SymbolFileResizingSymbol : public SymbolFileSymtab {
public:
  SymbolFileResizingSymbol(ObjectFileSP objfile_sp, bool resize)
      : SymbolFileSymtab(std::move(objfile_sp)), m_resize(resize) {}

  bool AddOrModifySymbols(Symtab &symtab) override {
    if (!m_resize)
      return false;
    symtab.SymbolAtIndex(0)->SetByteSize(1);
    return true;
  }

private:
  bool m_resize;
};
} // namespace

TEST_F(SymtabTest, TestSymbolFileChangedSymbols) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
Symbols:
  - Name:            _start
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  for (bool resize : {false, true}) {
    SCOPED_TRACE(resize ? "resize" : "no change");
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    ObjectFile *objfile = module_sp->GetObjectFile();
    ASSERT_NE(objfile, nullptr);
    SymbolFileResizingSymbol symbol_file(objfile->shared_from_this(), resize);
    Symtab *symtab = symbol_file.GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_GT(symtab->GetNumSymbols(), 0U);
    EXPECT_EQ(static_cast<bool>(symtab->GetState() &
                                eSymtabStateSymbolFileAddedSymbols),
              resize);
  }
}

static Language *CreateNoLanguageA(lldb::LanguageType) { return nullptr; }
static Language *CreateNoLanguageB(lldb::LanguageType) { return nullptr; }

TEST_F(SymtabTest, TestCacheKeyDependsOnLanguagePlugins) {
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
FileHeader:
  Class:           ELFCLASS64
  Data:            ELFDATA2LSB
  Type:            ET_EXEC
  Machine:         EM_X86_64
Sections:
  - Name:            .text
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_EXECINSTR ]
    Address:         0x0000000000400180
    AddressAlign:    0x0000000000000010
    Content:         554889E58B042500106000890425041060005DC3
Symbols:
  - Name:            _start
    Type:            STT_FUNC
    Section:         .text
    Value:           0x0000000000400180
    Size:            0x0000000000000014
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
  ObjectFile *objfile = module_sp->GetObjectFile();
  ASSERT_NE(objfile, nullptr);
  Symtab *symtab = objfile->GetSymtab();
  ASSERT_NE(symtab, nullptr);

  // The symbol table and its Bloom filter both hold names that depend on the
  // enabled language plugins, so both cache keys must depend on them.
  const std::pair<const char *, std::function<std::string()>> kinds[] = {
      {"symtab", [&] { return symtab->GetCacheKey(); }},
      {"bloomfilter", [&] { return symtab->GetBloomFilterCacheKey(); }},
  };
  // The file has no separate debug file, so the key ends with the hash of the
  // enabled language plugins' names.  It is in cache file names, so it must
  // stay the djbHash of the sorted names joined with commas.
  auto expected_suffix = [] {
    std::vector<std::string> names;
    for (const RegisteredPluginInfo &info :
         PluginManager::GetLanguagePluginInfo())
      if (info.enabled)
        names.push_back(info.name.str());
    llvm::sort(names);
    std::string suffix;
    llvm::raw_string_ostream(suffix)
        << "-" << llvm::format_hex(llvm::djbHash(llvm::join(names, ",")), 10);
    return suffix;
  };
  for (const auto &[kind, get_key] : kinds) {
    SCOPED_TRACE(kind);
    const std::string key = get_key();
    EXPECT_TRUE(llvm::StringRef(key).ends_with(expected_suffix())) << key;
    EXPECT_TRUE(llvm::StringRef(key).starts_with(module_sp->GetCacheKey() +
                                                 "-" + kind + "-"));
    // The cache file format version is in the key, so lldb builds with
    // different versions don't remove each other's files.
    const std::string version_prefix =
        module_sp->GetCacheKey() + "-" + kind + "-v";
    ASSERT_TRUE(llvm::StringRef(key).starts_with(version_prefix)) << key;
    llvm::StringRef version =
        llvm::StringRef(key).drop_front(version_prefix.size());
    EXPECT_TRUE(!version.empty() && llvm::isDigit(version.front())) << key;
    // The key doesn't change from one call to the next.
    EXPECT_EQ(get_key(), key);

    // An LLDB with another language plugin gets a different key.
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-a", "",
                                              CreateNoLanguageA));
    const std::string key_a = get_key();
    EXPECT_NE(key_a, key);

    // Disabled language plugins don't change the key.
    ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(
        "symtab-test-language-a", false));
    EXPECT_EQ(get_key(), key);
    ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(
        "symtab-test-language-a", true));
    EXPECT_EQ(get_key(), key_a);

    // The order the plugins were registered in doesn't change the key.
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-b", "",
                                              CreateNoLanguageB));
    const std::string key_a_b = get_key();
    EXPECT_TRUE(llvm::StringRef(key_a_b).ends_with(expected_suffix()))
        << key_a_b;
    EXPECT_NE(key_a_b, key);
    EXPECT_NE(key_a_b, key_a);
    ASSERT_TRUE(PluginManager::UnregisterPlugin(CreateNoLanguageA));
    ASSERT_TRUE(PluginManager::UnregisterPlugin(CreateNoLanguageB));
    EXPECT_EQ(get_key(), key);
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-b", "",
                                              CreateNoLanguageB));
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-a", "",
                                              CreateNoLanguageA));
    EXPECT_EQ(get_key(), key_a_b);

    ASSERT_TRUE(PluginManager::UnregisterPlugin(CreateNoLanguageA));
    ASSERT_TRUE(PluginManager::UnregisterPlugin(CreateNoLanguageB));
    EXPECT_EQ(get_key(), key);
  }

  // The Bloom filter's key has the version of its cache file's format and of
  // the filters' own encoding, so that lldb versions that differ in either
  // don't remove each other's files.
  const std::string bloom_key = symtab->GetBloomFilterCacheKey();
  const std::string bloom_prefix = module_sp->GetCacheKey() + "-bloomfilter-v";
  ASSERT_TRUE(llvm::StringRef(bloom_key).starts_with(bloom_prefix))
      << bloom_key;
  const auto [cache_version, filter_version] = llvm::StringRef(bloom_key)
                                                   .substr(bloom_prefix.size())
                                                   .split('-')
                                                   .first.split('.');
  EXPECT_FALSE(cache_version.empty()) << bloom_key;
  EXPECT_EQ(filter_version, std::to_string(BloomFilter::kFormatVersion))
      << bloom_key;
}

// The Bloom filter is built from the name indexes, which can be built after
// the symbols are loaded, with the language plug-ins enabled by then. A filter
// made with other plug-ins than the ones in its cache key would be used by
// every later session that has the key's plug-ins, so it isn't saved.
TEST_F(SymtabTest, TestBloomFilterIsNotSavedIfLanguagePluginsChangeBeforeIt) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10, /*build_name_indexes=*/false),
                    llvm::Succeeded());
  ASSERT_FALSE(file.HasBloomFilterFile());
  {
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_TRUE(symtab->AreSymbolsLoaded());
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-a", "",
                                              CreateNoLanguageA));
    llvm::scope_exit unregister(
        [] { PluginManager::UnregisterPlugin(CreateNoLanguageA); });
    // The name indexes are built with the new plug-in.
    symtab->PreloadSymbols();
    EXPECT_FALSE(file.HasBloomFilterFile());
  }
  // With the plug-ins that it was loaded with, the filter is saved.
  {
    auto module_sp =
        std::make_shared<Module>(ModuleSpec(FileSpec(file.GetPath())));
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    symtab->PreloadSymbols();
    EXPECT_TRUE(file.HasBloomFilterFile());
  }
}

// A deferred symbol table's Bloom filter was made for the language plug-ins
// that were enabled when it was chosen. If they change before the symbols are
// loaded, the name indexes would have other names than the filter, so name
// lookups load the symbols instead of trusting it. Plug-ins that are the same
// again don't.
TEST_F(SymtabTest, TestLanguagePluginsChangingWhileDeferredLoadsTheSymbols) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  auto lookup_unknown_name = [](Symtab &symtab) {
    SymbolContextList sc_list;
    symtab.FindFunctionSymbols(ConstString("no_such_function"),
                               eFunctionNameTypeFull, sc_list);
    EXPECT_EQ(sc_list.GetSize(), 0u);
  };

  {
    // Registered and unregistered: the same plug-ins as the filter's.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_FALSE(symtab->AreSymbolsLoaded());
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-a", "",
                                              CreateNoLanguageA));
    ASSERT_TRUE(PluginManager::UnregisterPlugin(CreateNoLanguageA));
    lookup_unknown_name(*symtab);
    EXPECT_FALSE(symtab->AreSymbolsLoaded());
  }
  {
    // A plug-in that stays registered.
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_FALSE(symtab->AreSymbolsLoaded());
    ASSERT_TRUE(PluginManager::RegisterPlugin("symtab-test-language-a", "",
                                              CreateNoLanguageA));
    llvm::scope_exit unregister(
        [] { PluginManager::UnregisterPlugin(CreateNoLanguageA); });
    lookup_unknown_name(*symtab);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
  }
}

// The same for what users can do: `plugin enable` and `plugin disable` change
// the enabled language plug-ins without registering any.
TEST_F(SymtabTest, TestEnablingLanguagePluginsWhileDeferredLoadsTheSymbols) {
  DeferredSymbolsFile file;
  ASSERT_THAT_ERROR(file.Create(10), llvm::Succeeded());
  auto lookup_unknown_name = [](Symtab &symtab) {
    SymbolContextList sc_list;
    symtab.FindFunctionSymbols(ConstString("no_such_function"),
                               eFunctionNameTypeFull, sc_list);
    EXPECT_EQ(sc_list.GetSize(), 0u);
  };
  // A disabled plug-in is not in the set that the filter was made for.
  constexpr llvm::StringLiteral kName = "symtab-test-language-a";
  ASSERT_TRUE(PluginManager::RegisterPlugin(kName, "", CreateNoLanguageA));
  llvm::scope_exit unregister(
      [] { PluginManager::UnregisterPlugin(CreateNoLanguageA); });
  ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(kName, false));

  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_FALSE(symtab->AreSymbolsLoaded());
    // Enabled and disabled again: the same plug-ins as the filter's.
    ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(kName, true));
    ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(kName, false));
    lookup_unknown_name(*symtab);
    EXPECT_FALSE(symtab->AreSymbolsLoaded());
  }
  {
    ModuleSP module_sp = file.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_FALSE(symtab->AreSymbolsLoaded());
    ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(kName, true));
    ASSERT_EQ(file.GetCacheFilePaths("-bloomfilter-").size(), 1u);
    lookup_unknown_name(*symtab);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    // The load saves a filter for the plug-ins that are enabled now.
    EXPECT_EQ(file.GetCacheFilePaths("-bloomfilter-").size(), 2u);
  }
  // Disabling a plug-in that the filter was made with changes the set too.
  ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(kName, true));
  DeferredSymbolsFile file_with_plugin;
  ASSERT_THAT_ERROR(file_with_plugin.Create(10), llvm::Succeeded());
  {
    ModuleSP module_sp = file_with_plugin.MakeModule();
    ASSERT_TRUE(module_sp);
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_FALSE(symtab->AreSymbolsLoaded());
    ASSERT_TRUE(PluginManager::SetLanguagePluginEnabled(kName, false));
    lookup_unknown_name(*symtab);
    EXPECT_TRUE(symtab->AreSymbolsLoaded());
    EXPECT_EQ(file_with_plugin.GetCacheFilePaths("-bloomfilter-").size(), 2u);
  }
}
