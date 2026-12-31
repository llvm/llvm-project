//===-- ModuleListTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/ModuleList.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Symbol/SymbolLocator.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/UUID.h"
#include "llvm/Support/ThreadPool.h"

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "gtest/gtest.h"

#include <cstdlib>
#include <optional>
#include <set>
#include <string>

using namespace lldb;
using namespace lldb_private;

// Test that when we already have a module in the shared_module_list with a
// specific UUID, the next call to GetSharedModule with a module_spec with the
// same UUID should return the existing module instead of creating a new one.
TEST(ModuleListTest, GetSharedModuleReusesExistingModuleWithSameUUID) {
  SubsystemRAII<FileSystem, ObjectFileELF> subsystems;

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
    AddressAlign:    0x0000000000000010
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  // First, let's verify that calling GetSharedModule twice with the same
  // module_spec returns the same module pointer

  ModuleSP first_module;
  bool first_did_create = false;
  Status error_first = ModuleList::GetSharedModule(
      ExpectedFile->moduleSpec(), first_module, nullptr, &first_did_create);

  // Second call with the same spec
  ModuleSP second_module;
  bool second_did_create = false;
  Status error_second = ModuleList::GetSharedModule(
      ExpectedFile->moduleSpec(), second_module, nullptr, &second_did_create);

  if (error_first.Success() && error_second.Success()) {
    // If both succeeded, verify they're the same module
    EXPECT_EQ(first_module.get(), second_module.get())
        << "GetSharedModule should return the same module for the same spec";
    EXPECT_TRUE(first_did_create) << "First call should create the module";
    EXPECT_FALSE(second_did_create)
        << "Second call should reuse the existing module";
  }
}

// Test that UUID-based lookup finds existing modules
TEST(ModuleListTest, FindSharedModuleByUUID) {
  SubsystemRAII<FileSystem, ObjectFileELF> subsystems;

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
    AddressAlign:    0x0000000000000010
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  // Create and add a module to the shared module list using the moduleSpec()
  ModuleSP created_module;
  bool did_create = false;
  Status error = ModuleList::GetSharedModule(
      ExpectedFile->moduleSpec(), created_module, nullptr, &did_create);

  if (error.Success() && created_module) {
    // Get the UUID of the created module
    UUID module_uuid = created_module->GetUUID();

    if (module_uuid.IsValid()) {
      // Now try to find the module by UUID
      ModuleSP found_module = ModuleList::FindSharedModule(module_uuid);

      ASSERT_NE(found_module.get(), nullptr)
          << "FindSharedModule should find the module by UUID";
      EXPECT_EQ(found_module.get(), created_module.get())
          << "FindSharedModule should return the same module instance";
      EXPECT_EQ(found_module->GetUUID(), module_uuid)
          << "Found module should have the same UUID";
    }
  }
}

// Test that GetSharedModule with UUID finds existing module even with different
// path
TEST(ModuleListTest, GetSharedModuleByUUIDIgnoresPath) {
  SubsystemRAII<FileSystem, ObjectFileELF> subsystems;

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
    AddressAlign:    0x0000000000000010
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  // Create and add a module to the shared module list
  ModuleSP first_module;
  bool first_did_create = false;
  Status first_error = ModuleList::GetSharedModule(
      ExpectedFile->moduleSpec(), first_module, nullptr, &first_did_create);

  if (first_error.Success() && first_module) {
    UUID module_uuid = first_module->GetUUID();

    if (module_uuid.IsValid()) {
      // Now try to get a module with the same UUID but different path
      ModuleSpec second_spec;
      second_spec.GetFileSpec() = FileSpec("/different/path/to/module.so");
      second_spec.GetArchitecture() = ArchSpec("x86_64-pc-linux");
      second_spec.GetUUID() = module_uuid;

      ModuleSP second_module;
      bool second_did_create = false;
      Status second_error = ModuleList::GetSharedModule(
          second_spec, second_module, nullptr, &second_did_create);

      if (second_error.Success() && second_module) {
        // If we got a module back, check if it's the same one
        bool is_same_module = (second_module.get() == first_module.get());

        // Document the behavior: ideally UUID should take precedence
        // and return the existing module
        EXPECT_TRUE(is_same_module)
            << "GetSharedModule with matching UUID should return existing "
               "module, "
            << "even with different path (per PR #160199)";

        if (is_same_module) {
          EXPECT_FALSE(second_did_create)
              << "Should not create a new module when UUID matches";
        }
      }
    }
  }
}

// A symbol locator that records whether it was asked to find anything. It never
// finds a binary, so it does not otherwise change what GetSharedModule does.
static bool g_locate_executable_object_file_called = false;

static std::optional<ModuleSpec>
LocateExecutableObjectFile(const ModuleSpec &) {
  g_locate_executable_object_file_called = true;
  return {};
}

static SymbolLocator *CreateSymbolLocator() { return nullptr; }

class SymbolLocatorGate : public testing::Test {
public:
  void SetUp() override {
    g_locate_executable_object_file_called = false;
    ASSERT_TRUE(PluginManager::RegisterPlugin("test", "test symbol locator",
                                              CreateSymbolLocator,
                                              LocateExecutableObjectFile));
  }

  void TearDown() override {
    PluginManager::UnregisterPlugin(CreateSymbolLocator);
  }

  // A spec that names no file on disk, so GetSharedModule has to fall through
  // to the symbol locators to have any chance of finding a binary.
  static ModuleSpec MissingModuleSpec() {
    ModuleSpec spec;
    spec.GetFileSpec() = FileSpec("/nonexistent/libtest.so");
    spec.GetArchitecture() = ArchSpec("x86_64-pc-linux");
    spec.GetUUID() = UUID("0123456789ABCDEF", 16);
    return spec;
  }
};

TEST_F(SymbolLocatorGate, GetSharedModuleInvokesSymbolLocatorsByDefault) {
  SubsystemRAII<FileSystem, ObjectFileELF> subsystems;

  ModuleSP module_sp;
  ModuleList::GetSharedModule(MissingModuleSpec(), module_sp, nullptr, nullptr);

  EXPECT_TRUE(g_locate_executable_object_file_called);
}

TEST_F(SymbolLocatorGate, GetSharedModuleCanSkipSymbolLocators) {
  SubsystemRAII<FileSystem, ObjectFileELF> subsystems;

  ModuleSP module_sp;
  Status error = ModuleList::GetSharedModule(
      MissingModuleSpec(), module_sp, nullptr, nullptr,
      /*invoke_locate_callback=*/true, /*invoke_symbol_locators=*/false);

  EXPECT_FALSE(g_locate_executable_object_file_called);
  // The caller still learns that nothing was found.
  EXPECT_FALSE(module_sp);
  EXPECT_TRUE(error.Fail());
}

// A Module whose object file could not be parsed is still appended, and does
// not prevent later modules from being appended after it.
TEST(ModuleListTest, AppendModuleWithoutObjectFile) {
  SubsystemRAII<FileSystem> subsystems;

  ModuleList list;
  list.Append(std::make_shared<Module>(ModuleSpec()));
  list.Append(std::make_shared<Module>(ModuleSpec()));

  EXPECT_EQ(list.GetSize(), 2U);
}

// Check that preloading reaches every module, serially and in parallel, with
// more modules than the debugger's thread pool has threads.
TEST(ModuleListTest, PreloadSymbols) {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 []() { Debugger::Initialize(nullptr); });
  // With Bloom filters, the first module would save one, and the others would
  // defer their symbols, which preloading leaves deferred.  This test is about
  // preloading symbols on the thread pool.
  ModuleListProperties &properties =
      ModuleList::GetGlobalModuleListProperties();
  const bool saved_bloom_filter = properties.GetLLDBIndexCacheTypeBloomFilter();
  properties.SetLLDBIndexCacheTypeBloomFilter(false);
  llvm::scope_exit restore_bloom_filter(
      [&] { properties.SetLLDBIndexCacheTypeBloomFilter(saved_bloom_filter); });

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
    AddressAlign:    0x0000000000000010
    Size:            0x10
Symbols:
  - Name:            main
    Type:            STT_FUNC
    Section:         .text
    Size:            0x10
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  const size_t num_modules =
      3 * Debugger::GetThreadPool().getMaxConcurrency() + 1;
  for (bool parallelize : {false, true}) {
    SCOPED_TRACE(parallelize ? "parallel" : "serial");
    ModuleList module_list;
    for (size_t i = 0; i < num_modules; ++i)
      module_list.Append(std::make_shared<Module>(ExpectedFile->moduleSpec()));

    // With Bloom filters off, a module's symbol table exists once its symbols
    // are loaded.
    auto count_loaded = [&module_list] {
      size_t count = 0;
      for (const ModuleSP &module_sp : module_list.Modules())
        if (module_sp->GetSymtab(/*can_create=*/false))
          ++count;
      return count;
    };
    ASSERT_EQ(count_loaded(), 0u);
    module_list.PreloadSymbols(parallelize);
    EXPECT_EQ(count_loaded(), num_modules);
  }
}

// A module whose Bloom filter is cached has its symbols loaded when something
// needs them, not by preloading: that is what makes attaching to a process
// with many modules fast.  Serially and in parallel, with more modules than
// the thread pool has threads, as in PreloadSymbols.
TEST(ModuleListTest, PreloadSymbolsLeavesDeferredSymbolsDeferred) {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 []() { Debugger::Initialize(nullptr); });

  // An index cache directory of its own, with Bloom filters on.
  llvm::SmallString<128> cache_dir;
  ASSERT_FALSE(
      llvm::sys::fs::createUniqueDirectory("lldb-preload-deferred", cache_dir));
  llvm::scope_exit remove_cache_dir(
      [&] { llvm::sys::fs::remove_directories(cache_dir); });
  ModuleListProperties &properties =
      ModuleList::GetGlobalModuleListProperties();
  const FileSpec saved_path = properties.GetLLDBIndexCachePath();
  const bool saved_bloom_filter = properties.GetLLDBIndexCacheTypeBloomFilter();
  properties.SetLLDBIndexCachePath(FileSpec(cache_dir));
  properties.SetLLDBIndexCacheTypeBloomFilter(true);
  llvm::scope_exit restore_settings([&] {
    properties.SetLLDBIndexCachePath(saved_path);
    properties.SetLLDBIndexCacheTypeBloomFilter(saved_bloom_filter);
  });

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
    AddressAlign:    0x0000000000000010
    Size:            0x10
Symbols:
  - Name:            main
    Type:            STT_FUNC
    Section:         .text
    Size:            0x10
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  // The first session loads the symbols, and saves the filter.
  {
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    module_sp->PreloadSymbols();
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_TRUE(symtab->AreSymbolsLoaded());
  }

  const size_t num_modules =
      3 * Debugger::GetThreadPool().getMaxConcurrency() + 1;
  for (bool parallelize : {false, true}) {
    SCOPED_TRACE(parallelize ? "parallel" : "serial");
    ModuleList module_list;
    for (size_t i = 0; i < num_modules; ++i)
      module_list.Append(std::make_shared<Module>(ExpectedFile->moduleSpec()));
    module_list.PreloadSymbols(parallelize);
    for (const ModuleSP &module_sp : module_list.Modules()) {
      Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
      ASSERT_NE(symtab, nullptr);
      EXPECT_FALSE(symtab->AreSymbolsLoaded());
    }
  }
}

// LoadDeferredSymbols() loads the deferred symbols of the modules that its
// filter picks, or of all of them, on the thread pool with more modules than
// the pool has threads, or on this thread, and passes its caller to each load
// as the reason.
TEST(ModuleListTest, LoadDeferredSymbols) {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 []() { Debugger::Initialize(nullptr); });

  // An index cache directory of its own, with Bloom filters on.
  llvm::SmallString<128> cache_dir;
  ASSERT_FALSE(
      llvm::sys::fs::createUniqueDirectory("lldb-load-deferred", cache_dir));
  llvm::scope_exit remove_cache_dir(
      [&] { llvm::sys::fs::remove_directories(cache_dir); });
  ModuleListProperties &properties =
      ModuleList::GetGlobalModuleListProperties();
  const FileSpec saved_path = properties.GetLLDBIndexCachePath();
  const bool saved_bloom_filter = properties.GetLLDBIndexCacheTypeBloomFilter();
  properties.SetLLDBIndexCachePath(FileSpec(cache_dir));
  properties.SetLLDBIndexCacheTypeBloomFilter(true);
  llvm::scope_exit restore_settings([&] {
    properties.SetLLDBIndexCachePath(saved_path);
    properties.SetLLDBIndexCacheTypeBloomFilter(saved_bloom_filter);
  });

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
    AddressAlign:    0x0000000000000010
    Size:            0x10
Symbols:
  - Name:            main
    Type:            STT_FUNC
    Section:         .text
    Size:            0x10
    Binding:         STB_GLOBAL
...
)");
  ASSERT_THAT_EXPECTED(ExpectedFile, llvm::Succeeded());

  // The first session loads the symbols, and saves the filter.
  {
    auto module_sp = std::make_shared<Module>(ExpectedFile->moduleSpec());
    module_sp->PreloadSymbols();
    Symtab *symtab = module_sp->GetObjectFile()->GetSymtab();
    ASSERT_NE(symtab, nullptr);
    ASSERT_TRUE(symtab->AreSymbolsLoaded());
  }

  for (bool parallelize : {true, false}) {
    SCOPED_TRACE(parallelize ? "in parallel" : "on this thread");
    // Preloading creates the deferred symbol tables, as it does when a target
    // adds modules.
    const size_t num_modules =
        3 * Debugger::GetThreadPool().getMaxConcurrency() + 1;
    ModuleList module_list;
    std::vector<ModuleSP> modules;
    for (size_t i = 0; i < num_modules; ++i) {
      modules.push_back(std::make_shared<Module>(ExpectedFile->moduleSpec()));
      module_list.Append(modules.back());
    }
    module_list.PreloadSymbols(/*parallelize=*/true);
    auto symtab = [&modules](size_t i) {
      return modules[i]->GetSymtab(/*can_create=*/false);
    };
    for (size_t i = 0; i < num_modules; ++i) {
      ASSERT_NE(symtab(i), nullptr);
      ASSERT_FALSE(symtab(i)->AreSymbolsLoaded());
    }

    std::set<Module *> even;
    for (size_t i = 0; i < num_modules; i += 2)
      even.insert(modules[i].get());
    module_list.LoadDeferredSymbols(parallelize,
                                    [&even](const ModuleSP &module_sp) {
                                      return even.count(module_sp.get()) > 0;
                                    });
    for (size_t i = 0; i < num_modules; ++i) {
      SCOPED_TRACE(i);
      EXPECT_EQ(symtab(i)->AreSymbolsLoaded(), i % 2 == 0);
    }

    module_list.LoadDeferredSymbols(parallelize);
    for (size_t i = 0; i < num_modules; ++i) {
      SCOPED_TRACE(i);
      EXPECT_TRUE(symtab(i)->AreSymbolsLoaded());
      std::optional<Symtab::DeferredLoadStats> stats =
          symtab(i)->GetDeferredLoadStats();
      ASSERT_TRUE(stats);
      EXPECT_EQ(stats->reason, "TestBody");
    }
  }
}

namespace {
/// Set an environment variable for the life of this object, or unset it if
/// \a value is null.
class ScopedEnvironmentVariable {
public:
  ScopedEnvironmentVariable(const char *name, const char *value)
      : m_name(name), m_saved(llvm::sys::Process::GetEnv(name)) {
    Set(value);
  }
  ~ScopedEnvironmentVariable() { Set(m_saved ? m_saved->c_str() : nullptr); }

private:
  void Set(const char *value) {
#ifdef _WIN32
    // _putenv_s() removes the variable when the value is empty, so on Windows
    // an empty value can't be tested.
    _putenv_s(m_name, value ? value : "");
#else
    if (value)
      setenv(m_name, value, 1);
    else
      unsetenv(m_name);
#endif
  }

  const char *m_name;
  std::optional<std::string> m_saved;
};
} // namespace

// Test that a non-empty LLDB_DEFAULT_INDEX_CACHE_DIR replaces the platform's
// cache directory as the default index cache path, which clearing the setting
// goes back to.  A ModuleListProperties reads the variable when it is created,
// so each case makes a new one rather than using the global one.
TEST(ModuleListTest, IndexCacheDirectoryEnvironmentVariable) {
  SubsystemRAII<FileSystem> subsystems;
  const char *name = "LLDB_DEFAULT_INDEX_CACHE_DIR";
  const FileSpec override_dir("/lldb-index-cache-override");
  {
    ScopedEnvironmentVariable env(name, override_dir.GetPath().c_str());
    ModuleListProperties properties;
    EXPECT_EQ(properties.GetLLDBIndexCachePath().GetPath(),
              override_dir.GetPath());

    const FileSpec set_dir("/lldb-index-cache-set");
    properties.SetLLDBIndexCachePath(set_dir);
    EXPECT_EQ(properties.GetLLDBIndexCachePath().GetPath(), set_dir.GetPath());

    EXPECT_TRUE(properties
                    .SetPropertyValue(nullptr, eVarSetOperationClear,
                                      "lldb-index-cache.path", "")
                    .Success());
    EXPECT_EQ(properties.GetLLDBIndexCachePath().GetPath(),
              override_dir.GetPath());
  }

  // Unset or empty, it leaves the platform's cache directory as the default.
  FileSpec platform_dir;
  llvm::SmallString<128> path;
  if (llvm::sys::path::cache_directory(path)) {
    llvm::sys::path::append(path, "lldb", "IndexCache");
    platform_dir = FileSpec(path);
  }
  for (const char *value : {static_cast<const char *>(nullptr), ""}) {
    SCOPED_TRACE(value ? "empty" : "unset");
    ScopedEnvironmentVariable env(name, value);
    ModuleListProperties properties;
    EXPECT_EQ(properties.GetLLDBIndexCachePath().GetPath(),
              platform_dir.GetPath());
  }
}
