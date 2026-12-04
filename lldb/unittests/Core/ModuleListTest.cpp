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
#include "lldb/Symbol/SymbolLocator.h"
#include "lldb/Utility/ArchSpec.h"
#include "lldb/Utility/UUID.h"
#include "llvm/Support/ThreadPool.h"

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "gtest/gtest.h"

#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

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

    // A module's symbol table exists once its symbols are loaded.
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

// Verify that ModuleList releases m_modules_mutex before invoking Notifier
// callbacks, so callbacks cannot deadlock with another thread trying to lock
// the same ModuleList.
TEST(ModuleListTest, NotifierCalledWithoutHoldingMutex) {
  SubsystemRAII<FileSystem> subsystems;

  class LockCheckingNotifier : public ModuleList::Notifier {
  public:
    const ModuleList *owner = nullptr;
    size_t added_count = 0;
    size_t removed_count = 0;
    size_t batch_removed_count = 0;

    void CheckUnlocked() {
      ASSERT_NE(owner, nullptr);
      bool locked_from_other_thread = false;
      std::thread worker([&]() {
        std::unique_lock<std::recursive_mutex> lock(owner->GetMutex(),
                                                    std::try_to_lock);
        locked_from_other_thread = lock.owns_lock();
      });
      worker.join();
      EXPECT_TRUE(locked_from_other_thread)
          << "ModuleList mutex was still held during Notifier callback";
    }

    void NotifyModuleAdded(const ModuleList &module_list,
                           const ModuleSP &module_sp) override {
      ++added_count;
      CheckUnlocked();
    }

    void NotifyModuleRemoved(const ModuleList &module_list,
                             const ModuleSP &module_sp) override {
      ++removed_count;
      CheckUnlocked();
    }

    void NotifyModuleUpdated(const ModuleList &module_list,
                             const ModuleSP &old_module_sp,
                             const ModuleSP &new_module_sp) override {
      CheckUnlocked();
    }

    void NotifyWillClearList(const ModuleList &module_list) override {}

    void NotifyModulesRemoved(ModuleList &module_list) override {
      ++batch_removed_count;
      CheckUnlocked();
    }
  };

  LockCheckingNotifier notifier;
  ModuleList list(&notifier);
  notifier.owner = &list;

  ModuleSpec spec_a;
  spec_a.GetFileSpec() = FileSpec("/test/a.so");
  spec_a.GetArchitecture() = ArchSpec("x86_64-pc-linux");
  auto mod_a1 = std::make_shared<Module>(spec_a);
  auto mod_a2 = std::make_shared<Module>(spec_a);

  ModuleSpec spec_b;
  spec_b.GetFileSpec() = FileSpec("/test/b.so");
  spec_b.GetArchitecture() = ArchSpec("x86_64-pc-linux");
  auto mod_b = std::make_shared<Module>(spec_b);

  EXPECT_TRUE(list.AppendIfNeeded(mod_a1));
  EXPECT_EQ(notifier.added_count, 1U);

  list.ReplaceEquivalent(mod_a2);
  EXPECT_EQ(notifier.removed_count, 1U);
  EXPECT_EQ(notifier.added_count, 2U);

  EXPECT_TRUE(list.AppendIfNeeded(mod_b));
  EXPECT_EQ(notifier.added_count, 3U);

  EXPECT_TRUE(list.Remove(mod_a2));
  EXPECT_EQ(notifier.removed_count, 2U);

  ModuleList to_remove;
  to_remove.Append(mod_b);
  EXPECT_EQ(list.Remove(to_remove), 1U);
  EXPECT_EQ(notifier.batch_removed_count, 1U);
}

// Verify that RemoveOrphans releases removed ModuleSPs between iterations when
// a Notifier is attached, so modules referenced only by an already-removed
// orphan become orphans themselves and are collected.
TEST(ModuleListTest, RemoveOrphansCascadingWithNotifier) {
  SubsystemRAII<FileSystem> subsystems;

  class CountingNotifier : public ModuleList::Notifier {
  public:
    const ModuleList *owner = nullptr;
    size_t removed_count = 0;

    void NotifyModuleAdded(const ModuleList &module_list,
                           const ModuleSP &module_sp) override {}

    void NotifyModuleRemoved(const ModuleList &module_list,
                             const ModuleSP &module_sp) override {
      ++removed_count;
      bool locked_from_other_thread = false;
      std::thread worker([&]() {
        std::unique_lock<std::recursive_mutex> lock(owner->GetMutex(),
                                                    std::try_to_lock);
        locked_from_other_thread = lock.owns_lock();
      });
      worker.join();
      EXPECT_TRUE(locked_from_other_thread)
          << "ModuleList mutex was still held during NotifyModuleRemoved";
    }

    void NotifyModuleUpdated(const ModuleList &module_list,
                             const ModuleSP &old_module_sp,
                             const ModuleSP &new_module_sp) override {}

    void NotifyWillClearList(const ModuleList &module_list) override {}

    void NotifyModulesRemoved(ModuleList &module_list) override {}
  };

  CountingNotifier notifier;
  ModuleList list(&notifier);
  notifier.owner = &list;

  ModuleSpec spec_d;
  spec_d.GetFileSpec() = FileSpec("/test/d.so");
  spec_d.GetArchitecture() = ArchSpec("x86_64-pc-linux");
  auto mod_d = std::make_shared<Module>(spec_d);

  // mod_c owns a reference to mod_d until mod_c is destroyed.
  ModuleSpec spec_c;
  spec_c.GetFileSpec() = FileSpec("/test/c.so");
  spec_c.GetArchitecture() = ArchSpec("x86_64-pc-linux");
  ModuleSP mod_c(new Module(spec_c), [held = mod_d](Module *m) mutable {
    delete m;
    held.reset();
  });

  // Append mod_d before mod_c so iteration 1 skips mod_d (use_count == 2),
  // removes mod_c, and only iteration 2 can collect mod_d once mod_c is
  // destroyed between iterations.
  EXPECT_TRUE(list.AppendIfNeeded(mod_d));
  EXPECT_TRUE(list.AppendIfNeeded(mod_c));
  mod_d.reset();
  mod_c.reset();

  EXPECT_EQ(list.RemoveOrphans(/*mandatory=*/true), 2U);
  EXPECT_EQ(list.GetSize(), 0U);
  EXPECT_EQ(notifier.removed_count, 2U);
}
