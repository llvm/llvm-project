//===-- SearchFilterTest.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Core/SearchFilter.h"
#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/Platform/MacOSX/PlatformMacOSX.h"
#include "Plugins/Platform/MacOSX/PlatformRemoteMacOSX.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleList.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/ObjectFile.h"
#include "lldb/Symbol/Symtab.h"
#include "lldb/Target/Platform.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/TargetList.h"
#include "lldb/Utility/ArchSpec.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Testing/Support/Error.h"
#include "gtest/gtest.h"

#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

using namespace lldb;
using namespace lldb_private;

namespace {
/// A module-depth searcher that counts the modules it is called for and
/// stops after \a stop_after of them.
class CountingSearcher : public Searcher {
public:
  explicit CountingSearcher(size_t stop_after) : m_stop_after(stop_after) {}

  CallbackReturn SearchCallback(SearchFilter &filter, SymbolContext &context,
                                Address *addr) override {
    ++m_count;
    return m_count >= m_stop_after ? eCallbackReturnStop
                                   : eCallbackReturnContinue;
  }

  lldb::SearchDepth GetDepth() override { return lldb::eSearchDepthModule; }

  void GetDescription(Stream *s) override {}

  size_t m_count = 0;

private:
  const size_t m_stop_after;
};
} // namespace

// SearchLoadingDeferredSymbols() loads a batch of modules' deferred symbols
// before it searches them, so a search that stops at the first module leaves
// the last one's symbols deferred, and one that doesn't stop loads them all.
// With target.parallel-module-load off, a batch is one module.
TEST(SearchFilterTest, SearchLoadingDeferredSymbols) {
  SubsystemRAII<FileSystem, HostInfo, PlatformMacOSX, ObjectFileELF,
                SymbolFileSymtab>
      subsystems;
  std::call_once(TestUtilities::g_debugger_initialize_flag,
                 []() { Debugger::Initialize(nullptr); });

  // An index cache directory of its own, with Bloom filters on.
  llvm::SmallString<128> cache_dir;
  ASSERT_FALSE(
      llvm::sys::fs::createUniqueDirectory("lldb-search-deferred", cache_dir));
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

  ArchSpec arch("arm64-apple-macosx");
  Platform::SetHostPlatform(PlatformRemoteMacOSX::CreateInstance(true, &arch));
  DebuggerSP debugger_sp = Debugger::CreateInstance();
  ASSERT_TRUE(debugger_sp);
  llvm::scope_exit destroy_debugger([&] { Debugger::Destroy(debugger_sp); });
  TargetSP target_sp;
  PlatformSP platform_sp;
  debugger_sp->GetTargetList().CreateTarget(
      *debugger_sp, "", arch, eLoadDependentsNo, platform_sp, target_sp);
  ASSERT_TRUE(target_sp);

  // More modules than one batch, which has four per thread pool thread.
  // Preloading creates their deferred symbol tables, as it does when a
  // target adds modules.
  const size_t num_modules =
      8 * Debugger::GetThreadPool().getMaxConcurrency() + 1;
  auto make_modules = [&] {
    ModuleList &images = target_sp->GetImages();
    images.Clear();
    std::vector<ModuleSP> modules;
    for (size_t i = 0; i < num_modules; ++i) {
      modules.push_back(std::make_shared<Module>(ExpectedFile->moduleSpec()));
      images.Append(modules.back(), /*notify=*/false);
    }
    images.PreloadSymbols(/*parallelize=*/true);
    return modules;
  };
  auto loaded = [](const ModuleSP &module_sp) {
    Symtab *symtab = module_sp->GetSymtab(/*can_create=*/false);
    return symtab && symtab->AreSymbolsLoaded();
  };
  SearchFilterForUnconstrainedSearches filter(target_sp);

  {
    SCOPED_TRACE("a search that stops at the first module");
    std::vector<ModuleSP> modules = make_modules();
    ASSERT_FALSE(loaded(modules.front()));
    ASSERT_FALSE(loaded(modules.back()));
    CountingSearcher searcher(1);
    filter.SearchLoadingDeferredSymbols(searcher);
    EXPECT_EQ(searcher.m_count, 1u);
    EXPECT_TRUE(loaded(modules.front()));
    // The second module is in the first batch.
    EXPECT_TRUE(loaded(modules[1]));
    EXPECT_FALSE(loaded(modules.back()));
  }

  {
    SCOPED_TRACE("a search that stops at the first module, without parallel "
                 "loading");
    auto set_parallel_module_load = [&](llvm::StringRef value) {
      return target_sp
          ->SetPropertyValue(nullptr, eVarSetOperationAssign,
                             "parallel-module-load", value)
          .ToError();
    };
    ASSERT_THAT_ERROR(set_parallel_module_load("false"), llvm::Succeeded());
    llvm::scope_exit restore_parallel_module_load(
        [&] { llvm::consumeError(set_parallel_module_load("true")); });
    ASSERT_FALSE(target_sp->GetParallelModuleLoad());
    std::vector<ModuleSP> modules = make_modules();
    CountingSearcher searcher(1);
    filter.SearchLoadingDeferredSymbols(searcher);
    EXPECT_EQ(searcher.m_count, 1u);
    EXPECT_TRUE(loaded(modules.front()));
    EXPECT_FALSE(loaded(modules[1]));
  }

  {
    SCOPED_TRACE("a search that doesn't stop");
    std::vector<ModuleSP> modules = make_modules();
    CountingSearcher searcher(std::numeric_limits<size_t>::max());
    filter.SearchLoadingDeferredSymbols(searcher);
    EXPECT_EQ(searcher.m_count, num_modules);
    for (const ModuleSP &module_sp : modules) {
      ASSERT_TRUE(loaded(module_sp));
      std::optional<Symtab::DeferredLoadStats> stats =
          module_sp->GetSymtab(/*can_create=*/false)->GetDeferredLoadStats();
      ASSERT_TRUE(stats);
      EXPECT_EQ(stats->reason, "TestBody");
    }
  }
  target_sp->GetImages().Clear();
}
