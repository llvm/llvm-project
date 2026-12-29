#include "gtest/gtest.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include "Plugins/ObjectFile/ELF/ObjectFileELF.h"
#include "Plugins/SymbolFile/Symtab/SymbolFileSymtab.h"
#include "TestingSupport/SubsystemRAII.h"
#include "TestingSupport/TestUtilities.h"
#include "lldb/Core/Module.h"
#include "lldb/Core/ModuleSpec.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "lldb/Symbol/SymbolContext.h"
#include "lldb/Target/ModuleCache.h"
#include "llvm/TargetParser/Triple.h"

using namespace lldb_private;
using namespace lldb;

namespace {

class ModuleCacheTest : public testing::Test {
  SubsystemRAII<FileSystem, HostInfo, ObjectFileELF, SymbolFileSymtab>
      subsystems;

public:
  void SetUp() override;

protected:
  FileSpec s_cache_dir;
  std::string s_test_executable;

  void TryGetAndPut(const FileSpec &cache_dir, const char *hostname,
                    bool expect_download);

  Status RunGetAndPut(const FileSpec &cache_dir, const char *hostname,
                      const FileSpec &remote_path, llvm::StringRef uuid,
                      ModuleSP &module_sp, bool *download_called = nullptr,
                      bool download_symfile = false);
};
}

static const char dummy_hostname[] = "dummy_hostname";
static const char dummy_remote_dir[] = "bin";
static const char module_name[] = "TestModule.so";
static const char module_uuid[] =
    "F4E7E991-9B61-6AD4-0073-561AC3D9FA10-C043A476";
static const size_t module_size = 5602;

static FileSpec GetDummyRemotePath() {
  FileSpec fs("/", FileSpec::Style::posix);
  fs.AppendPathComponent(dummy_remote_dir);
  fs.AppendPathComponent(module_name);
  return fs;
}

static FileSpec GetUuidView(FileSpec spec) {
  spec.AppendPathComponent(".cache");
  spec.AppendPathComponent(module_uuid);
  spec.AppendPathComponent(module_name);
  return spec;
}

static FileSpec GetSysrootView(FileSpec spec, const char *hostname) {
  spec.AppendPathComponent(hostname);
  spec.AppendPathComponent(dummy_remote_dir);
  spec.AppendPathComponent(module_name);
  return spec;
}

void ModuleCacheTest::SetUp() {
  s_cache_dir = HostInfo::GetProcessTempDir();
  s_test_executable = GetInputFilePath(module_name);
}

static void VerifyDiskState(const FileSpec &cache_dir, const char *hostname) {
  FileSpec uuid_view = GetUuidView(cache_dir);
  EXPECT_TRUE(FileSystem::Instance().Exists(uuid_view))
      << "uuid_view is: " << uuid_view.GetPath();
  EXPECT_EQ(module_size, FileSystem::Instance().GetByteSize(uuid_view));

  FileSpec sysroot_view = GetSysrootView(cache_dir, hostname);
  EXPECT_TRUE(FileSystem::Instance().Exists(sysroot_view))
      << "sysroot_view is: " << sysroot_view.GetPath();
  EXPECT_EQ(module_size, FileSystem::Instance().GetByteSize(sysroot_view));
}

void ModuleCacheTest::TryGetAndPut(const FileSpec &cache_dir,
                                   const char *hostname, bool expect_download) {
  ModuleCache mc;
  ModuleSpec module_spec;
  module_spec.GetFileSpec() = GetDummyRemotePath();
  module_spec.GetUUID().SetFromStringRef(module_uuid);
  module_spec.SetObjectSize(module_size);
  ModuleSP module_sp;
  bool did_create;
  bool download_called = false;

  Status error = mc.GetAndPut(
      cache_dir, hostname, module_spec,
      [&download_called, this](const ModuleSpec &module_spec,
                               const FileSpec &tmp_download_file_spec) {
        download_called = true;
        EXPECT_STREQ(GetDummyRemotePath().GetPath().c_str(),
                     module_spec.GetFileSpec().GetPath().c_str());
        std::error_code ec = llvm::sys::fs::copy_file(
            s_test_executable, tmp_download_file_spec.GetPath());
        EXPECT_FALSE(ec);
        return Status();
      },
      [](const ModuleSP &module_sp, const FileSpec &tmp_download_file_spec) {
        return Status::FromErrorString("Not supported.");
      },
      module_sp, &did_create);
  EXPECT_EQ(expect_download, download_called);

  EXPECT_TRUE(error.Success()) << "Error was: " << error.AsCString();
  EXPECT_TRUE(did_create);
  ASSERT_TRUE(bool(module_sp));

  SymbolContextList sc_list;
  module_sp->FindFunctionSymbols("boom", eFunctionNameTypeFull, sc_list);
  EXPECT_EQ(1u, sc_list.GetSize());
  EXPECT_STREQ(GetDummyRemotePath().GetPath().c_str(),
               module_sp->GetPlatformFileSpec().GetPath().c_str());
  EXPECT_STREQ(module_uuid, module_sp->GetUUID().GetAsString().c_str());
}

Status ModuleCacheTest::RunGetAndPut(const FileSpec &cache_dir,
                                     const char *hostname,
                                     const FileSpec &remote_path,
                                     llvm::StringRef uuid, ModuleSP &module_sp,
                                     bool *download_called,
                                     bool download_symfile) {
  ModuleCache mc;
  ModuleSpec module_spec;
  module_spec.GetFileSpec() = remote_path;
  module_spec.GetUUID().SetFromStringRef(uuid);
  module_spec.SetObjectSize(module_size);
  bool did_create = false;

  return mc.GetAndPut(
      cache_dir, hostname, module_spec,
      [download_called, this](const ModuleSpec &,
                              const FileSpec &tmp_download_file_spec) {
        if (download_called)
          *download_called = true;
        std::error_code ec = llvm::sys::fs::copy_file(
            s_test_executable, tmp_download_file_spec.GetPath());
        EXPECT_FALSE(ec);
        return Status();
      },
      [download_symfile, this](const ModuleSP &,
                               const FileSpec &tmp_sym_file_spec) {
        if (!download_symfile)
          return Status::FromErrorString("Not supported.");
        std::error_code ec = llvm::sys::fs::copy_file(
            s_test_executable, tmp_sym_file_spec.GetPath());
        EXPECT_FALSE(ec);
        return Status();
      },
      module_sp, &did_create);
}

TEST_F(ModuleCacheTest, GetAndPut) {
  FileSpec test_cache_dir = s_cache_dir;
  test_cache_dir.AppendPathComponent("GetAndPut");

  const bool expect_download = true;
  TryGetAndPut(test_cache_dir, dummy_hostname, expect_download);
  VerifyDiskState(test_cache_dir, dummy_hostname);
}

TEST_F(ModuleCacheTest, GetAndPutUuidExists) {
  FileSpec test_cache_dir = s_cache_dir;
  test_cache_dir.AppendPathComponent("GetAndPutUuidExists");

  FileSpec uuid_view = GetUuidView(test_cache_dir);
  std::error_code ec =
      llvm::sys::fs::create_directories(uuid_view.GetDirectory());
  ASSERT_FALSE(ec);
  ec = llvm::sys::fs::copy_file(s_test_executable, uuid_view.GetPath().c_str());
  ASSERT_FALSE(ec);

  const bool expect_download = false;
  TryGetAndPut(test_cache_dir, dummy_hostname, expect_download);
  VerifyDiskState(test_cache_dir, dummy_hostname);
}

TEST_F(ModuleCacheTest, GetAndPutStrangeHostname) {
  FileSpec test_cache_dir = s_cache_dir;
  test_cache_dir.AppendPathComponent("GetAndPutStrangeHostname");

  const bool expect_download = true;
  TryGetAndPut(test_cache_dir, "tab\tcolon:asterisk*", expect_download);
  VerifyDiskState(test_cache_dir, "tab_colon_asterisk_");
}

TEST_F(ModuleCacheTest, GetAndPutSpecialHostnames) {
  const std::pair<const char *, const char *> hostnames[] = {
      {"", "unknown"},
      {".", "_"},
      {"..", "_."},
      {".cache", "_cache"},
      {".CACHE", "_CACHE"},
      {".lock", "_lock"},
      // Windows drops the trailing period, and may alias .cache as CACHE~1.
      {".cache.", "_cache."},
      {"CACHE~1", "CACHE_1"}};
  int subdir = 0;
  for (const auto &[hostname, expected_dir] : hostnames) {
    FileSpec test_cache_dir = s_cache_dir;
    test_cache_dir.AppendPathComponent("GetAndPutSpecialHostnames");
    test_cache_dir.AppendPathComponent(std::to_string(subdir++));

    const bool expect_download = true;
    TryGetAndPut(test_cache_dir, hostname, expect_download);
    VerifyDiskState(test_cache_dir, expected_dir);
  }
}

TEST_F(ModuleCacheTest, GetAndPutReservedHostnameDoesNotOverwriteUuidEntry) {
  FileSpec test_cache_dir = s_cache_dir;
  test_cache_dir.AppendPathComponent(
      "GetAndPutReservedHostnameDoesNotOverwriteUuidEntry");

  TryGetAndPut(test_cache_dir, dummy_hostname, /*expect_download=*/true);
  FileSpec original_uuid_view = GetUuidView(test_cache_dir);
  ASSERT_TRUE(FileSystem::Instance().Exists(original_uuid_view));

  const char *other_uuid = "11111111-2222-3333-4444-555555555555-66666666";
  ModuleSP module_sp;
  Status error =
      RunGetAndPut(test_cache_dir, ".cache",
                   FileSpec(std::string("/") + module_uuid + "/" + module_name,
                            FileSpec::Style::posix),
                   other_uuid, module_sp);

  EXPECT_TRUE(error.Success()) << "Error was: " << error.AsCString();
  ASSERT_TRUE(bool(module_sp));

  FileSpec other_uuid_view = test_cache_dir;
  other_uuid_view.AppendPathComponent(".cache");
  other_uuid_view.AppendPathComponent(other_uuid);
  other_uuid_view.AppendPathComponent(module_name);
  ASSERT_TRUE(FileSystem::Instance().Exists(other_uuid_view));
  EXPECT_FALSE(llvm::sys::fs::equivalent(original_uuid_view.GetPath(),
                                         other_uuid_view.GetPath()));

  FileSpec expected_sysroot = test_cache_dir;
  expected_sysroot.AppendPathComponent("_cache");
  expected_sysroot.AppendPathComponent(module_uuid);
  expected_sysroot.AppendPathComponent(module_name);
  EXPECT_TRUE(FileSystem::Instance().Exists(expected_sysroot));
}

TEST_F(ModuleCacheTest, GetAndPutWithSymfile) {
  // The Windows-style path has no drive letter because a Windows host cannot
  // create the sysroot link for one that does.
  const std::pair<const char *, FileSpec> remote_paths[] = {
      {"Posix", GetDummyRemotePath()},
      {"Windows", FileSpec("\\Windows\\System32\\TestModule.so",
                           FileSpec::Style::windows)}};
  for (const auto &[subdir, remote_path] : remote_paths) {
    FileSpec test_cache_dir = s_cache_dir;
    test_cache_dir.AppendPathComponent("GetAndPutWithSymfile");
    test_cache_dir.AppendPathComponent(subdir);

    ModuleSP module_sp;
    Status error = RunGetAndPut(test_cache_dir, dummy_hostname, remote_path,
                                module_uuid, module_sp,
                                /*download_called=*/nullptr,
                                /*download_symfile=*/true);
    EXPECT_TRUE(error.Success()) << "Error was: " << error.AsCString();
    ASSERT_TRUE(bool(module_sp));

    FileSpec expected_uuid_sym(GetUuidView(test_cache_dir).GetPath() + ".sym");
    EXPECT_TRUE(FileSystem::Instance().Exists(expected_uuid_sym));
    EXPECT_EQ(module_sp->GetSymbolFileFileSpec(), expected_uuid_sym);

    FileSpec expected_sysroot_sym = test_cache_dir;
    expected_sysroot_sym.AppendPathComponent(dummy_hostname);
    expected_sysroot_sym.AppendPathComponent(remote_path.GetPath() + ".sym");
    EXPECT_TRUE(FileSystem::Instance().Exists(expected_sysroot_sym));
  }
}

TEST_F(ModuleCacheTest, GetAndPutValidRemotePaths) {
  const std::vector<std::pair<const char *, FileSpec>> valid_remote_paths = {
      {"NormalizedDotDot",
       FileSpec("/usr/lib/../bin/TestModule.so", FileSpec::Style::posix)},
      {"DoubleLeadingSlash",
       FileSpec("//usr/bin/TestModule.so", FileSpec::Style::posix)},
      {"ApkZipPath", FileSpec("/data/app/base.apk!/lib/arm64-v8a/TestModule.so",
                              FileSpec::Style::posix)},
#ifndef _WIN32
      // Backslashes and colons are ordinary characters on a POSIX host.
      {"PosixBackslash",
       FileSpec("/opt/foo\\x2dbar/TestModule.so", FileSpec::Style::posix)},
      // GetModuleInfo() falls back to POSIX style for a Windows remote if the
      // caller did not specify an architecture.
      {"WindowsRemoteWithoutArch",
       FileSpec("C:\\Users\\me\\TestModule.so", llvm::Triple())},
#endif
  };

  for (const auto &[subdir, remote_path] : valid_remote_paths) {
    FileSpec test_cache_dir = s_cache_dir;
    test_cache_dir.AppendPathComponent("GetAndPutValidRemotePaths");
    test_cache_dir.AppendPathComponent(subdir);

    ModuleSP module_sp;
    Status error = RunGetAndPut(test_cache_dir, dummy_hostname, remote_path,
                                module_uuid, module_sp);

    EXPECT_TRUE(error.Success())
        << "Expected success for " << remote_path.GetPath()
        << ", got: " << error.AsCString();
    ASSERT_TRUE(bool(module_sp));

    FileSpec expected_sysroot = test_cache_dir;
    expected_sysroot.AppendPathComponent(dummy_hostname);
    expected_sysroot.AppendPathComponent(remote_path.GetPath());
    EXPECT_TRUE(FileSystem::Instance().Exists(expected_sysroot))
        << "expected_sysroot is: " << expected_sysroot.GetPath();
  }
}

TEST_F(ModuleCacheTest, GetAndPutRejectsInvalidRemotePaths) {
  const auto posix = FileSpec::Style::posix;
  const auto windows = FileSpec::Style::windows;

  // Unnormalized parent-directory traversal set directly on a FileSpec.
  FileSpec unnormalized("", posix);
  unnormalized.SetDirectory("/bin/../../..");
  unnormalized.SetFilename("escaped.so");

  // Invalid on every host.
  const std::vector<FileSpec> always_invalid = {
      unnormalized,
      FileSpec("../../../escaped/TestModule.so", posix),
      // FileSpec does not normalize ".." directly after a leading "//".
      FileSpec("//../.cache/other-uuid/TestModule.so", posix),
      // Dot, dot-dot, root-only and empty paths.
      FileSpec(".", posix),
      FileSpec("..", posix),
      FileSpec("..", windows),
      FileSpec("/bin/..", posix),
      FileSpec("", posix),
  };
  // Invalid only if the host treats '\\' and "X:" specially.
  const std::vector<FileSpec> invalid_on_windows = {
      FileSpec("/bin/x\\..\\..\\..\\..\\..\\escaped.so", posix),
      FileSpec("/bin/x\\..\\..\\..\\escaped/TestModule.so", posix),
      FileSpec("/bin/sub\\TestModule.so", posix),
      FileSpec("..\\..\\escaped\\TestModule.so", windows),
      FileSpec("C:..\\escaped\\TestModule.so", windows),
      FileSpec("/bin/C:escaped.so", posix),
      FileSpec("C:/escaped/TestModule.so", posix),
  };

  auto expect_rejected = [this](const FileSpec &cache_dir,
                                const FileSpec &remote_path) {
    ModuleSP module_sp;
    bool download_called = false;
    Status error = RunGetAndPut(cache_dir, dummy_hostname, remote_path,
                                module_uuid, module_sp, &download_called);
    EXPECT_TRUE(error.Fail())
        << "Expected failure for remote path: " << remote_path.GetPath()
        << " with cache directory: " << cache_dir.GetPath();
    EXPECT_FALSE(download_called);
    EXPECT_FALSE(bool(module_sp));
  };

  FileSpec test_cache_dir = s_cache_dir;
  test_cache_dir.AppendPathComponent("GetAndPutRejectsInvalidRemotePaths");
  // Paths are rejected before the disk is touched, so a Windows cache directory
  // can be tested on any host.
  const FileSpec windows_cache_dir("C:\\cache", windows);

  for (const FileSpec &remote_path : always_invalid) {
    expect_rejected(test_cache_dir, remote_path);
    expect_rejected(windows_cache_dir, remote_path);
  }
  for (const FileSpec &remote_path : invalid_on_windows)
    expect_rejected(windows_cache_dir, remote_path);

  EXPECT_FALSE(FileSystem::Instance().Exists(test_cache_dir));
}
