//===-- copyprof_file_backend_test.cpp ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file contains unit tests for the CopyProf binary file reporting
/// backend.
///
//===----------------------------------------------------------------------===//

#include "copyprof/copyprof_file_backend.h"

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "copyprof/copyprof_report.h"
#include "copyprof/copyprof_report_buffer.h"
#include "copyprof/copyprof_report_sink.h"
#include "gtest/gtest.h"
#include "profile/CopyProfData.inc"
#include "sanitizer_common/sanitizer_allocator_internal.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_stackdepot.h"
#include "sanitizer_common/sanitizer_stacktrace.h"

namespace __copyprof {
namespace {

using ::llvm::copyprof::BuildIdMaxSize;
using ::llvm::copyprof::Header;
using ::llvm::copyprof::RawMagic64;
using ::llvm::copyprof::RawVersion;
using ::llvm::copyprof::SegmentEntry;
// Aliased to avoid shadowing `__sanitizer::Report`.
using RawReport = ::llvm::copyprof::Report;

// Used to obtain a code address inside the test binary's executable segment.
void AnchorFunction() {}

// Owns aligned storage for a `ReportBuffer` holding up to `capacity` reports.
class OwnedReportBuffer {
 public:
  explicit OwnedReportBuffer(usize capacity)
      : storage_((sizeof(ReportBuffer) + capacity * sizeof(CopyProfReport) +
                  sizeof(std::max_align_t) - 1) /
                 sizeof(std::max_align_t)),
        buffer_(new (storage_.data())
                    ReportBuffer(capacity * sizeof(CopyProfReport))) {}

  OwnedReportBuffer(const OwnedReportBuffer&) = delete;
  OwnedReportBuffer& operator=(const OwnedReportBuffer&) = delete;

  void Append(u32 stack_trace_id, usize copy_num_bytes) {
    void* mem = buffer_->TryAllocate(sizeof(CopyProfReport));
    ASSERT_NE(mem, nullptr);
    new (mem) CopyProfReport{stack_trace_id, copy_num_bytes};
  }

  ReportBuffer* get() const { return buffer_; }

 private:
  static_assert(alignof(std::max_align_t) >= alignof(ReportBuffer));
  std::vector<std::max_align_t> storage_;
  ReportBuffer* buffer_;
};

struct ParsedProfile {
  Header header = {};
  std::vector<RawReport> reports;
  std::vector<SegmentEntry> segments;
  std::map<uint64_t, std::vector<uint64_t>> stacks;
};

template <typename T>
bool ReadPod(const std::vector<char>& bytes, size_t* cursor, T* out) {
  if (bytes.size() - *cursor < sizeof(T))
    return false;
  std::memcpy(out, bytes.data() + *cursor, sizeof(T));
  *cursor += sizeof(T);
  return true;
}

testing::AssertionResult ParseProfile(const std::string& path,
                                      ParsedProfile* out) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    return testing::AssertionFailure() << "failed to open " << path;
  const std::streamsize size = in.tellg();
  if (size < 0)
    return testing::AssertionFailure() << "failed to get size of " << path;
  std::vector<char> bytes(static_cast<size_t>(size));
  in.seekg(0, std::ios::beg);
  if (size > 0 && !in.read(bytes.data(), size))
    return testing::AssertionFailure() << "failed to read " << path;

  size_t cursor = 0;
  if (!ReadPod(bytes, &cursor, &out->header))
    return testing::AssertionFailure() << "truncated header";
  if (out->header.TotalSize != bytes.size())
    return testing::AssertionFailure()
           << "unexpected TotalSize: " << out->header.TotalSize << " (expected "
           << bytes.size() << ")";
  if (out->header.ReportOffset != sizeof(Header))
    return testing::AssertionFailure()
           << "unexpected ReportOffset: " << out->header.ReportOffset;

  const size_t remaining_after_header = bytes.size() - cursor;
  if (out->header.NumReports > remaining_after_header / sizeof(RawReport))
    return testing::AssertionFailure()
           << "truncated report section for NumReports="
           << out->header.NumReports;
  out->reports.resize(static_cast<size_t>(out->header.NumReports));
  for (RawReport& report : out->reports) {
    if (!ReadPod(bytes, &cursor, &report))
      return testing::AssertionFailure() << "truncated report entry";
  }

  if (out->header.SegmentOffset != cursor)
    return testing::AssertionFailure()
           << "unexpected SegmentOffset: " << out->header.SegmentOffset
           << " (expected " << cursor << ")";
  if (out->header.NumSegments > (bytes.size() - cursor) / sizeof(SegmentEntry))
    return testing::AssertionFailure()
           << "truncated segment section for NumSegments="
           << out->header.NumSegments;
  out->segments.resize(static_cast<size_t>(out->header.NumSegments));
  for (SegmentEntry& segment : out->segments) {
    if (!ReadPod(bytes, &cursor, &segment))
      return testing::AssertionFailure() << "truncated segment entry";
  }

  if (out->header.StackOffset != cursor)
    return testing::AssertionFailure()
           << "unexpected StackOffset: " << out->header.StackOffset
           << " (expected " << cursor << ")";
  out->stacks.clear();
  for (uint64_t i = 0; i < out->header.NumStacks; ++i) {
    uint64_t id = 0;
    uint64_t num_pcs = 0;
    if (!ReadPod(bytes, &cursor, &id) || !ReadPod(bytes, &cursor, &num_pcs))
      return testing::AssertionFailure() << "truncated stack header " << i;
    if (num_pcs > (bytes.size() - cursor) / sizeof(uint64_t))
      return testing::AssertionFailure() << "truncated PCs for stack " << id;
    std::vector<uint64_t> pcs(static_cast<size_t>(num_pcs));
    for (uint64_t& pc : pcs) {
      if (!ReadPod(bytes, &cursor, &pc))
        return testing::AssertionFailure() << "truncated PC for stack " << id;
    }
    if (!out->stacks.emplace(id, std::move(pcs)).second)
      return testing::AssertionFailure() << "duplicate stack ID " << id;
  }

  if (cursor != bytes.size())
    return testing::AssertionFailure()
           << "trailing bytes: parsed " << cursor << " of " << bytes.size();
  return testing::AssertionSuccess();
}

u32 PutStack(const std::vector<uptr>& pcs) {
  StackTrace st(pcs.data(), static_cast<u32>(pcs.size()));
  return StackDepotPut(st);
}

std::vector<uint64_t> ExpectedPcs(const std::vector<uptr>& pcs) {
  std::vector<uint64_t> result;
  result.reserve(pcs.size());
  for (uptr pc : pcs)
    result.push_back(
        static_cast<uint64_t>(StackTrace::GetPreviousInstructionPc(pc)));
  return result;
}

struct FileBackendDeleter {
  void operator()(FileBackend* backend) const {
    backend->Finalize();
    InternalFree(backend);
  }
};
using FileBackendPtr = std::unique_ptr<FileBackend, FileBackendDeleter>;

// Returns all open file descriptors in the current process pointing to `path`.
std::vector<int> FindOpenFdsForPath(const std::string& path) {
  std::vector<int> matches;
  char resolved_buf[PATH_MAX];
  if (realpath(path.c_str(), resolved_buf) == nullptr)
    return matches;
  const std::string target(resolved_buf);

  DIR* dir = opendir("/proc/self/fd");
  if (dir == nullptr)
    return matches;
  const int dir_fd = dirfd(dir);
  while (dirent* entry = readdir(dir)) {
    if (entry->d_name[0] == '.')
      continue;
    char* end = nullptr;
    long fd = std::strtol(entry->d_name, &end, 10);
    if (end == entry->d_name || *end != '\0' || fd == dir_fd)
      continue;
    std::string link_path = std::string("/proc/self/fd/") + entry->d_name;
    char link_target[PATH_MAX];
    ssize_t len = readlink(link_path.c_str(), link_target, sizeof(link_target));
    if (len > 0 && static_cast<size_t>(len) < sizeof(link_target) &&
        std::string(link_target, static_cast<size_t>(len)) == target)
      matches.push_back(static_cast<int>(fd));
  }
  closedir(dir);
  return matches;
}

class CopyProfFileBackendTest : public testing::Test {
 protected:
  void SetUp() override {
    DisableBackgroundFlushing();
    std::string base = testing::TempDir();
    if (!base.empty() && base.back() != '/')
      base.push_back('/');
    std::string tmpl = base + "copyprof_file_backend_test.XXXXXX";
    ASSERT_NE(mkdtemp(&tmpl[0]), nullptr);
    temp_dir_ = std::move(tmpl);
  }

  void TearDown() override {
    DisableBackgroundFlushing();
    if (temp_dir_.empty())
      return;
    if (DIR* dir = opendir(temp_dir_.c_str())) {
      while (dirent* entry = readdir(dir)) {
        if (std::strcmp(entry->d_name, ".") == 0 ||
            std::strcmp(entry->d_name, "..") == 0)
          continue;
        std::string full = temp_dir_ + "/" + entry->d_name;
        unlink(full.c_str());
      }
      closedir(dir);
    }
    rmdir(temp_dir_.c_str());
  }

  std::string ProfilePrefix() const { return temp_dir_ + "/profile"; }

  std::vector<std::string> ListProfileFiles() const {
    constexpr char kSuffix[] = ".copyprof";
    constexpr size_t kSuffixLen = sizeof(kSuffix) - 1;
    std::vector<std::string> files;
    DIR* dir = opendir(temp_dir_.c_str());
    if (dir == nullptr)
      return files;
    while (dirent* entry = readdir(dir)) {
      std::string name(entry->d_name);
      if (name.size() >= kSuffixLen &&
          name.compare(name.size() - kSuffixLen, kSuffixLen, kSuffix) == 0)
        files.push_back(temp_dir_ + "/" + name);
    }
    closedir(dir);
    return files;
  }

  testing::AssertionResult ReadSingleProfile(ParsedProfile* out) const {
    const std::vector<std::string> files = ListProfileFiles();
    if (files.size() != 1u)
      return testing::AssertionFailure()
             << "expected 1 .copyprof file, found " << files.size();
    return ParseProfile(files[0], out);
  }

  std::string temp_dir_;
};

TEST_F(CopyProfFileBackendTest, CreateRejectsNullEmptyAndInvalidPath) {
  EXPECT_EQ(FileBackend::Create(nullptr), nullptr);
  EXPECT_EQ(FileBackend::Create(""), nullptr);
  const std::string invalid = temp_dir_ + "/no_such_dir/out";
  EXPECT_EQ(FileBackend::Create(invalid.c_str()), nullptr);
  EXPECT_TRUE(ListProfileFiles().empty());
}

TEST_F(CopyProfFileBackendTest, EmptyProfile) {
  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);

  OwnedReportBuffer empty(0);
  backend->Flush(empty.get());
  // Calling `Finalize()` more than once must be a safe no-op.
  backend->Finalize();
  backend.reset();

  ParsedProfile profile;
  ASSERT_TRUE(ReadSingleProfile(&profile));
  EXPECT_EQ(profile.header.Magic, RawMagic64);
  EXPECT_EQ(profile.header.Version, RawVersion);
  EXPECT_EQ(profile.header.ReportOffset, sizeof(Header));
  EXPECT_EQ(profile.header.NumReports, 0u);
  EXPECT_EQ(profile.header.SegmentOffset, sizeof(Header));
  EXPECT_EQ(profile.header.NumStacks, 0u);
  EXPECT_EQ(profile.header.TotalSize, profile.header.StackOffset);
  EXPECT_EQ(profile.header.TotalSize % 8u, 0u);
  EXPECT_TRUE(profile.reports.empty());
  EXPECT_TRUE(profile.stacks.empty());

  ListOfModules modules;
  modules.init();
  std::vector<SegmentEntry> expected_segments;
  for (const LoadedModule& mod : modules) {
    for (const LoadedModule::AddressRange& range : mod.ranges()) {
      if (!range.executable)
        continue;
      SegmentEntry entry;
      entry.Start = range.beg;
      entry.End = range.end;
      entry.Offset = mod.base_address();
      entry.BuildIdSize = mod.uuid_size();
      if (entry.BuildIdSize > 0)
        std::memcpy(entry.BuildId, mod.uuid(), entry.BuildIdSize);
      expected_segments.push_back(entry);
    }
  }

  ASSERT_FALSE(profile.segments.empty());
  ASSERT_EQ(profile.segments.size(), expected_segments.size());
  const uint64_t anchor_addr = reinterpret_cast<uintptr_t>(&AnchorFunction);
  bool found_anchor = false;
  for (size_t i = 0; i < profile.segments.size(); ++i) {
    const SegmentEntry& seg = profile.segments[i];
    const SegmentEntry& expected = expected_segments[i];
    EXPECT_LT(seg.Start, seg.End);
    EXPECT_EQ(seg.Start, expected.Start);
    EXPECT_EQ(seg.End, expected.End);
    EXPECT_EQ(seg.Offset, expected.Offset);
    ASSERT_LE(seg.BuildIdSize, BuildIdMaxSize);
    ASSERT_EQ(seg.BuildIdSize, expected.BuildIdSize);
    if (seg.BuildIdSize > 0)
      EXPECT_EQ(std::memcmp(seg.BuildId, expected.BuildId, seg.BuildIdSize), 0);
    for (uint64_t j = seg.BuildIdSize; j < BuildIdMaxSize; ++j)
      EXPECT_EQ(seg.BuildId[j], 0u);
    if (seg.Start <= anchor_addr && anchor_addr < seg.End)
      found_anchor = true;
  }
  EXPECT_TRUE(found_anchor);
}

TEST_F(CopyProfFileBackendTest, SetsCloseOnExecAndClosesOnFinalize) {
  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);

  const std::vector<std::string> files = ListProfileFiles();
  ASSERT_EQ(files.size(), 1u);
  const std::vector<int> open_fds = FindOpenFdsForPath(files[0]);
  ASSERT_EQ(open_fds.size(), 1u);
  const int flags = fcntl(open_fds[0], F_GETFD);
  ASSERT_NE(flags, -1);
  EXPECT_NE(flags & FD_CLOEXEC, 0);

  backend.reset();
  EXPECT_TRUE(FindOpenFdsForPath(files[0]).empty());
}

TEST_F(CopyProfFileBackendTest, SetsCloseOnExecWhenStandardFdClosed) {
  // Closing stdin forces `internal_open` to return fd 0 so `ReserveStandardFds`
  // duplicates it above stderr and exercises the `FD_CLOEXEC` re-application.
  const int saved_stdin = dup(STDIN_FILENO);
  auto restore_stdin = at_scope_exit([saved_stdin] {
    if (saved_stdin != -1) {
      dup2(saved_stdin, STDIN_FILENO);
      close(saved_stdin);
    }
  });
  if (saved_stdin != -1)
    ASSERT_EQ(close(STDIN_FILENO), 0);

  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);

  const std::vector<std::string> files = ListProfileFiles();
  ASSERT_EQ(files.size(), 1u);
  const std::vector<int> open_fds = FindOpenFdsForPath(files[0]);
  ASSERT_EQ(open_fds.size(), 1u);
  EXPECT_GT(open_fds[0], STDERR_FILENO);
  const int flags = fcntl(open_fds[0], F_GETFD);
  ASSERT_NE(flags, -1);
  EXPECT_NE(flags & FD_CLOEXEC, 0);
}

TEST_F(CopyProfFileBackendTest,
       WritesReportsAcrossBufferBoundaryAndDeduplicatesStacks) {
  const std::vector<uptr> pcs1 = {0x10010, 0x10020, 0x10030};
  const std::vector<uptr> pcs2 = {0x20010, 0x20020};
  const std::vector<uptr> pcs_unused = {0x30010, 0x30020};
  const u32 id1 = PutStack(pcs1);
  const u32 id2 = PutStack(pcs2);
  const u32 id_unused = PutStack(pcs_unused);
  ASSERT_NE(id1, 0u);
  ASSERT_NE(id2, 0u);
  ASSERT_NE(id_unused, 0u);

  // Flush 650 reports across two buffers to cross the internal 4 KiB
  // (256-report) buffered-writer boundary multiple times.
  constexpr usize kFirstCount = 600;
  constexpr usize kSecondCount = 50;
  constexpr usize kTotalCount = kFirstCount + kSecondCount;
  OwnedReportBuffer first(kFirstCount);
  OwnedReportBuffer second(kSecondCount);
  for (usize i = 0; i < kFirstCount; ++i)
    ASSERT_NO_FATAL_FAILURE(first.Append(i % 2 == 0 ? id1 : id2, 100u + i));
  for (usize i = 0; i < kSecondCount; ++i) {
    const usize idx = kFirstCount + i;
    ASSERT_NO_FATAL_FAILURE(
        second.Append(idx % 2 == 0 ? id1 : id2, 100u + idx));
  }

  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);
  backend->Flush(first.get());
  backend->Flush(second.get());
  backend.reset();

  ParsedProfile profile;
  ASSERT_TRUE(ReadSingleProfile(&profile));
  EXPECT_EQ(profile.header.Magic, RawMagic64);
  EXPECT_EQ(profile.header.Version, RawVersion);
  ASSERT_EQ(profile.reports.size(), kTotalCount);
  for (usize i = 0; i < kTotalCount; ++i) {
    const uint64_t expected_id = i % 2 == 0 ? id1 : id2;
    EXPECT_EQ(profile.reports[i].StackTraceId, expected_id);
    EXPECT_EQ(profile.reports[i].CopyNumBytes, 100u + i);
  }

  ASSERT_EQ(profile.stacks.size(), 2u);
  EXPECT_EQ(profile.stacks.count(id_unused), 0u);
  ASSERT_EQ(profile.stacks.count(id1), 1u);
  ASSERT_EQ(profile.stacks.count(id2), 1u);
  EXPECT_EQ(profile.stacks[id1], ExpectedPcs(pcs1));
  EXPECT_EQ(profile.stacks[id2], ExpectedPcs(pcs2));
}

TEST_F(CopyProfFileBackendTest, StreamsManyStacksAcrossBufferBoundary) {
  // 150 stacks with 4 PCs each = 150 * 48 = 7200 bytes, exceeding the 4 KiB
  // buffered writer used during `Finalize()`.
  constexpr usize kNumStacks = 150;
  OwnedReportBuffer buf(kNumStacks);
  std::map<uint64_t, std::vector<uint64_t>> expected_stacks;
  for (usize i = 0; i < kNumStacks; ++i) {
    const uptr base = 0x100000 + i * 0x100;
    const std::vector<uptr> pcs = {base + 1, base + 2, base + 3, base + 4};
    const u32 id = PutStack(pcs);
    ASSERT_NE(id, 0u);
    expected_stacks.emplace(id, ExpectedPcs(pcs));
    ASSERT_NO_FATAL_FAILURE(buf.Append(id, 64u + i));
  }

  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);
  backend->Flush(buf.get());
  backend.reset();

  ParsedProfile profile;
  ASSERT_TRUE(ReadSingleProfile(&profile));
  EXPECT_EQ(profile.reports.size(), kNumStacks);
  EXPECT_EQ(profile.stacks, expected_stacks);
}

TEST_F(CopyProfFileBackendTest, HandlesZeroStackIdAndZeroFrames) {
  const u32 leading_zero_id = PutStack({0u, 0x70010});
  const u32 embedded_zero_id = PutStack({0x80010, 0u, 0x80020});
  ASSERT_NE(leading_zero_id, 0u);
  ASSERT_NE(embedded_zero_id, 0u);

  OwnedReportBuffer buf(3);
  ASSERT_NO_FATAL_FAILURE(buf.Append(0u, 32u));
  ASSERT_NO_FATAL_FAILURE(buf.Append(leading_zero_id, 64u));
  ASSERT_NO_FATAL_FAILURE(buf.Append(embedded_zero_id, 96u));

  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);
  backend->Flush(buf.get());
  backend.reset();

  ParsedProfile profile;
  ASSERT_TRUE(ReadSingleProfile(&profile));
  ASSERT_EQ(profile.reports.size(), 3u);
  EXPECT_EQ(profile.reports[0].StackTraceId, 0u);
  EXPECT_EQ(profile.reports[0].CopyNumBytes, 32u);
  EXPECT_EQ(profile.reports[1].StackTraceId, leading_zero_id);
  EXPECT_EQ(profile.reports[1].CopyNumBytes, 64u);
  EXPECT_EQ(profile.reports[2].StackTraceId, embedded_zero_id);
  EXPECT_EQ(profile.reports[2].CopyNumBytes, 96u);

  // ID 0 is omitted; every non-zero ID has an entry (empty if leading PC is 0).
  ASSERT_EQ(profile.stacks.size(), 2u);
  EXPECT_EQ(profile.stacks.count(0u), 0u);
  ASSERT_EQ(profile.stacks.count(leading_zero_id), 1u);
  EXPECT_TRUE(profile.stacks[leading_zero_id].empty());
  ASSERT_EQ(profile.stacks.count(embedded_zero_id), 1u);
  EXPECT_EQ(profile.stacks[embedded_zero_id], ExpectedPcs({0x80010}));
}

TEST_F(CopyProfFileBackendTest, ForkedChildDoesNotCorruptParentProfile) {
  const u32 parent_id = PutStack({0x40010, 0x40020});
  const u32 child_id = PutStack({0x50010, 0x50020});
  OwnedReportBuffer before_fork(1);
  OwnedReportBuffer child_buf(1);
  OwnedReportBuffer after_fork(1);
  ASSERT_NO_FATAL_FAILURE(before_fork.Append(parent_id, 48u));
  ASSERT_NO_FATAL_FAILURE(child_buf.Append(child_id, 999u));
  ASSERT_NO_FATAL_FAILURE(after_fork.Append(parent_id, 96u));

  FileBackendPtr backend(FileBackend::Create(ProfilePrefix().c_str()));
  ASSERT_NE(backend, nullptr);
  backend->Flush(before_fork.get());

  // Exercise both the `Flush()` and direct `Finalize()` post-fork guards.
  for (bool flush_in_child : {true, false}) {
    const pid_t pid = fork();
    ASSERT_NE(pid, -1);
    if (pid == 0) {
      if (flush_in_child)
        backend->Flush(child_buf.get());
      backend->Finalize();
      _exit(0);
    }
    int status = 0;
    pid_t waited = -1;
    do {
      waited = waitpid(pid, &status, 0);
    } while (waited == -1 && errno == EINTR);
    ASSERT_EQ(waited, pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
  }

  backend->Flush(after_fork.get());
  backend.reset();

  ParsedProfile profile;
  ASSERT_TRUE(ReadSingleProfile(&profile));
  EXPECT_EQ(profile.header.Magic, RawMagic64);
  ASSERT_EQ(profile.reports.size(), 2u);
  EXPECT_EQ(profile.reports[0].StackTraceId, parent_id);
  EXPECT_EQ(profile.reports[0].CopyNumBytes, 48u);
  EXPECT_EQ(profile.reports[1].StackTraceId, parent_id);
  EXPECT_EQ(profile.reports[1].CopyNumBytes, 96u);
  ASSERT_EQ(profile.stacks.size(), 1u);
  EXPECT_EQ(profile.stacks.count(parent_id), 1u);
}

TEST_F(CopyProfFileBackendTest, FlushAndFinalizeThroughReportSink) {
  const std::vector<uptr> pcs = {0x60010, 0x60020};
  const u32 id = PutStack(pcs);
  ASSERT_NE(id, 0u);

  FileBackend* backend = FileBackend::Create(ProfilePrefix().c_str());
  ASSERT_NE(backend, nullptr);
  EnableBackgroundFlushing(backend);

  ReportBuffer* buf = AcquireReportBuffer();
  ASSERT_NE(buf, nullptr);
  void* mem = buf->TryAllocate(sizeof(CopyProfReport));
  ASSERT_NE(mem, nullptr);
  new (mem) CopyProfReport{id, 128u};
  ReturnReportBuffer(buf);
  DisableBackgroundFlushing();

  ParsedProfile profile;
  ASSERT_TRUE(ReadSingleProfile(&profile));
  EXPECT_EQ(profile.header.Magic, RawMagic64);
  EXPECT_EQ(profile.header.Version, RawVersion);
  ASSERT_EQ(profile.reports.size(), 1u);
  EXPECT_EQ(profile.reports[0].StackTraceId, id);
  EXPECT_EQ(profile.reports[0].CopyNumBytes, 128u);
  ASSERT_EQ(profile.stacks.size(), 1u);
  EXPECT_EQ(profile.stacks[id], ExpectedPcs(pcs));
}

}  // namespace
}  // namespace __copyprof
