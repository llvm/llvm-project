//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/Module.h"
#include "Plugins/Language/CPlusPlus/CPlusPlusLanguage.h"
#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Core/Section.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Target/Language.h"
#include "lldb/Utility/ConstString.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "gtest/gtest.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace lldb;
using namespace lldb_private;

// Test that Module::FindFunctions correctly finds C++ mangled symbols
// even when multiple language plugins are registered.
TEST(ModuleTest, FindFunctionsCppMangledName) {
  // Create a mock language. The point of this language is to return something
  // in GetFunctionNameInfo that would interfere with the C++ language plugin,
  // were they sharing the same LookupInfo.
  class MockLanguageWithBogusLookupInfo : public Language {
  public:
    MockLanguageWithBogusLookupInfo() = default;
    ~MockLanguageWithBogusLookupInfo() override = default;

    lldb::LanguageType GetLanguageType() const override {
      // The language here doesn't really matter, it just has to be something
      // that is not C/C++/ObjC.
      return lldb::eLanguageTypeSwift;
    }

    llvm::StringRef GetPluginName() override { return "mock-bogus-language"; }

    bool IsSourceFile(llvm::StringRef file_path) const override {
      return file_path.ends_with(".swift");
    }

    std::pair<lldb::FunctionNameType, std::optional<std::string>>
    GetFunctionNameInfo(llvm::StringRef name) const override {
      // Say that every function is a selector.
      return {lldb::eFunctionNameTypeSelector, "BOGUS_BASENAME"};
    }

    static void Initialize() {
      PluginManager::RegisterPlugin(GetPluginNameStatic(), "Mock Language",
                                    CreateInstance);
    }

    static void Terminate() { PluginManager::UnregisterPlugin(CreateInstance); }

    static lldb_private::Language *CreateInstance(lldb::LanguageType language) {
      if (language == lldb::eLanguageTypeSwift)
        return new MockLanguageWithBogusLookupInfo();
      return nullptr;
    }

    static llvm::StringRef GetPluginNameStatic() {
      return "mock-bogus-language";
    }
  };
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab,
                CPlusPlusLanguage, MockLanguageWithBogusLookupInfo>
      subsystems;

  // Create a simple ELF module with std::vector::size() as the only symbol.
  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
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
    Size:            0x100
Symbols:
  - Name:            _ZNSt6vectorIiE4sizeEv
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1030
    Size:            0x20
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  // Verify both C++ and our mock language are registered.
  Language *cpp_lang = Language::FindPlugin(lldb::eLanguageTypeC_plus_plus);
  Language *mock_lang = Language::FindPlugin(lldb::eLanguageTypeSwift);
  ASSERT_NE(cpp_lang, nullptr) << "C++ language plugin should be registered";
  ASSERT_NE(mock_lang, nullptr)
      << "Mock Swift language plugin should be registered";

  ModuleFunctionSearchOptions function_options;
  function_options.include_symbols = true;

  static constexpr llvm::StringLiteral symbol_name("_ZNSt6vectorIiE4sizeEv");
  SymbolContextList results;
  module_sp->FindFunctions(symbol_name, CompilerDeclContext(),
                           eFunctionNameTypeAuto, function_options, results);

  // Assert that we found one symbol.
  ASSERT_EQ(results.GetSize(), 1u);

  auto result = results[0];
  auto name = result.GetFunctionName();
  // Assert that the symbol we found is what we expected.
  ASSERT_EQ(name, "std::vector<int>::size()");
  ASSERT_EQ(result.GetLanguage(), eLanguageTypeC_plus_plus);
}

// A caller that supplies a lookup name override is dictating the exact string
// to search the symbol/object files for, so the basename a language plugin
// derives from the user-typed name must not replace it. Language plugins rely
// on this to look up names that are only reachable under their full spelling.
TEST(ModuleTest, MakeLookupInfosHonorsLookupNameOverride) {
  SubsystemRAII<FileSystem, HostInfo, CPlusPlusLanguage> subsystems;

  // "A::count" has the basename "count", which is what an override-less lookup
  // searches for.
  llvm::StringRef name = "A::count";
  std::vector<Module::LookupInfo> infos = Module::LookupInfo::MakeLookupInfos(
      name, eFunctionNameTypeFull, eLanguageTypeC_plus_plus);
  ASSERT_EQ(infos.size(), 1u);
  EXPECT_EQ(infos[0].GetLookupName(), "count");

  // With an override, that exact name must be looked up instead. An override
  // that is textually equal to the user-typed name is still an override.
  for (llvm::StringRef override_name :
       {llvm::StringRef("A::count::special"), name}) {
    std::vector<Module::LookupInfo> override_infos =
        Module::LookupInfo::MakeLookupInfos(name, eFunctionNameTypeFull,
                                            eLanguageTypeC_plus_plus,
                                            override_name);
    ASSERT_EQ(override_infos.size(), 1u);
    EXPECT_EQ(override_infos[0].GetLookupName(), override_name);
    // The user-typed name is still what results get filtered against.
    EXPECT_EQ(override_infos[0].GetName(), name);
  }
}

namespace {
/// A language that, like most, doesn't parse function names.
template <LanguageType Type> class MockLanguage : public Language {
public:
  LanguageType GetLanguageType() const override { return Type; }
  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }
  bool IsSourceFile(llvm::StringRef file_path) const override { return false; }

  static llvm::StringRef GetPluginNameStatic() {
    return Language::GetNameForLanguageType(Type);
  }
  static void Initialize() {
    PluginManager::RegisterPlugin(GetPluginNameStatic(), "Mock Language",
                                  CreateInstance);
  }
  static void Terminate() { PluginManager::UnregisterPlugin(CreateInstance); }
  static Language *CreateInstance(LanguageType language) {
    return language == Type ? new MockLanguage() : nullptr;
  }
};
} // namespace

// Languages that don't parse function names all look up the full name the
// same way, so a lookup in all languages only needs one of them.
TEST(ModuleTest, MakeLookupInfosSkipsRepeatedFullNameLookups) {
  SubsystemRAII<FileSystem, HostInfo, MockLanguage<eLanguageTypePascal83>,
                MockLanguage<eLanguageTypeModula2>>
      subsystems;
  // Language::ForEach() only finds the plugins that were registered when it
  // first ran, or that were looked up since.
  ASSERT_NE(Language::FindPlugin(eLanguageTypePascal83), nullptr);
  ASSERT_NE(Language::FindPlugin(eLanguageTypeModula2), nullptr);

  auto count_mock_lookups = [](const std::vector<Module::LookupInfo> &infos) {
    return llvm::count_if(infos, [](const Module::LookupInfo &info) {
      return info.GetLanguageType() == eLanguageTypePascal83 ||
             info.GetLanguageType() == eLanguageTypeModula2;
    });
  };

  llvm::StringRef name = "foo";
  EXPECT_LE(count_mock_lookups(Module::LookupInfo::MakeLookupInfos(
                name, eFunctionNameTypeAuto, eLanguageTypeUnknown)),
            1);

  // Lookups that don't match full names use the language to match them.
  EXPECT_EQ(count_mock_lookups(Module::LookupInfo::MakeLookupInfos(
                name, eFunctionNameTypeBase, eLanguageTypeUnknown)),
            2);
}

TEST(ModuleTest, LookupInfoEqualsIgnoringLanguage) {
  auto make_lookup_info = [](llvm::StringRef name, LanguageType language) {
    return Module::LookupInfo::MakeLookupInfos(name, eFunctionNameTypeBase,
                                               language)
        .front();
  };
  Module::LookupInfo foo = make_lookup_info("foo", eLanguageTypePascal83);
  EXPECT_TRUE(foo.EqualsIgnoringLanguage(
      make_lookup_info("foo", eLanguageTypeModula2)));
  EXPECT_FALSE(foo.EqualsIgnoringLanguage(
      make_lookup_info("bar", eLanguageTypePascal83)));
  EXPECT_FALSE(foo.EqualsIgnoringLanguage(Module::LookupInfo(foo, "baz")));
}

TEST(ModuleTest, ResolveSymbolContextForAddressExactMatch) {
  // Test that ResolveSymbolContextForAddress prefers exact symbol matches
  // over symbols that merely contain the address.
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;

  auto ExpectedFile = TestFile::fromYaml(R"(
--- !ELF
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
    Size:            0x200
Symbols:
  - Name:            outer_function
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1000
    Size:            0x100
  - Name:            inner_function
    Type:            STT_FUNC
    Section:         .text
    Value:           0x1050
    Size:            0x10
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

  Address addr(module_sp->GetSectionList()->GetSectionAtIndex(0), 0x50);
  SymbolContext sc;
  uint32_t resolved =
      module_sp->ResolveSymbolContextForAddress(addr, eSymbolContextSymbol, sc);

  ASSERT_TRUE(resolved & eSymbolContextSymbol);
  ASSERT_NE(sc.symbol, nullptr);
  EXPECT_STREQ(sc.symbol->GetName().GetCString(), "inner_function");
}

// Module::GetSectionList builds the module's section list lazily. Concurrent
// first-time callers (e.g. AppleObjCRuntime::GetObjCVersion during parallel
// SBTarget module loading) must not race on m_sections_up. This hammers
// GetSectionList from several threads on a fresh module so a sanitizer flags an
// unsynchronized build.
TEST(ModuleTest, GetSectionListConcurrent) {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;

  // Several sections widen the window during which CreateSections is appending
  // to the SectionList vector while another thread iterates it.
  const char *yaml = R"(
--- !ELF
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
    Size:            0x100
  - Name:            .data
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC, SHF_WRITE ]
    Address:         0x2000
    AddressAlign:    0x10
    Size:            0x100
  - Name:            .rodata
    Type:            SHT_PROGBITS
    Flags:           [ SHF_ALLOC ]
    Address:         0x3000
    AddressAlign:    0x10
    Size:            0x100
  - Name:            .bss
    Type:            SHT_NOBITS
    Flags:           [ SHF_ALLOC, SHF_WRITE ]
    Address:         0x4000
    AddressAlign:    0x10
    Size:            0x100
...
)";

  llvm::StringRef text_name(".text");
  constexpr int kThreads = 8;
  // Each iteration uses a fresh module so the lazy build (and its race) is
  // re-triggered every time.
  for (int iter = 0; iter < 100; ++iter) {
    auto ExpectedFile = TestFile::fromYaml(yaml);
    ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());

    // Release the threads together with a blocking gate. A busy-wait would peg
    // every core and starve the workers when many test binaries run at once.
    std::mutex mutex;
    std::condition_variable cv;
    bool go = false;
    std::atomic<int> found = 0;
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&] {
        {
          std::unique_lock<std::mutex> lock(mutex);
          cv.wait(lock, [&] { return go; });
        }
        if (SectionList *sections = module_sp->GetSectionList())
          if (sections->FindSectionByName(text_name))
            ++found;
      });
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      go = true;
    }
    cv.notify_all();
    for (auto &th : threads)
      th.join();

    // A thread that loses the race to build the list must wait for it.
    EXPECT_EQ(found.load(), kThreads);

    // The concurrently-built list must be intact and complete.
    SectionList *sections = module_sp->GetSectionList();
    ASSERT_NE(sections, nullptr);
    EXPECT_TRUE(sections->FindSectionByName(text_name));
  }
}

namespace {
/// Restore the global index cache path setting, and remove the directories
/// that MakeDirectory() made, when this goes out of scope.
class IndexCachePathRestorer {
public:
  IndexCachePathRestorer()
      : m_properties(ModuleList::GetGlobalModuleListProperties()),
        m_path(m_properties.GetLLDBIndexCachePath()) {}

  ~IndexCachePathRestorer() {
    m_properties.SetLLDBIndexCachePath(m_path);
    for (const std::string &dir : m_dirs)
      llvm::sys::fs::remove_directories(dir);
  }

  FileSpec MakeDirectory() {
    llvm::SmallString<128> dir;
    EXPECT_FALSE(llvm::sys::fs::createUniqueDirectory("lldb-index-cache", dir));
    m_dirs.push_back(std::string(dir));
    return FileSpec(dir);
  }

  ModuleListProperties &m_properties;

private:
  FileSpec m_path;
  std::vector<std::string> m_dirs;
};
} // namespace

// Test that each index cache path gets a cache of its own, and that going back
// to a path reuses its cache.  This relies on the memory module symbol table
// type being on by default.
TEST(ModuleTest, IndexCacheIsReusedForAPath) {
  SubsystemRAII<FileSystem, HostInfo> subsystems;
  IndexCachePathRestorer settings;
  const FileSpec path_a = settings.MakeDirectory();
  const FileSpec path_b = settings.MakeDirectory();
  constexpr Module::LLDBIndexType type =
      Module::LLDBIndexType::eLLDBIndexTypeMemoryModuleSymtab;

  settings.m_properties.SetLLDBIndexCachePath(path_a);
  DataFileCache *cache_a = Module::GetIndexCache(type);
  ASSERT_NE(cache_a, nullptr);
  EXPECT_EQ(Module::GetIndexCache(type), cache_a);

  settings.m_properties.SetLLDBIndexCachePath(path_b);
  DataFileCache *cache_b = Module::GetIndexCache(type);
  ASSERT_NE(cache_b, nullptr);
  EXPECT_NE(cache_b, cache_a);

  settings.m_properties.SetLLDBIndexCachePath(path_a);
  EXPECT_EQ(Module::GetIndexCache(type), cache_a);
}

// Test that an empty index cache path turns the cache off, rather than having
// llvm::localCache() look for the files in the current working directory.
TEST(ModuleTest, EmptyIndexCachePathDisablesIndexCache) {
  SubsystemRAII<FileSystem, HostInfo> subsystems;
  IndexCachePathRestorer settings;
  constexpr Module::LLDBIndexType type =
      Module::LLDBIndexType::eLLDBIndexTypeMemoryModuleSymtab;

  settings.m_properties.SetLLDBIndexCachePath(FileSpec());
  ASSERT_FALSE(settings.m_properties.GetLLDBIndexCachePath());
  EXPECT_EQ(Module::GetIndexCache(type), nullptr);

  // The same type with a real path gives a cache, so the nullptr above came
  // from the empty path, not from the type being off.
  settings.m_properties.SetLLDBIndexCachePath(settings.MakeDirectory());
  EXPECT_NE(Module::GetIndexCache(type), nullptr);
}
