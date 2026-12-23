//===-- copyprof_file_backend.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file implements the binary file reporting backend for CopyProf,
/// serializing copy profiling reports into raw binary profile data files.
///
//===----------------------------------------------------------------------===//

#include "copyprof_file_backend.h"

#include <fcntl.h>
#include <unistd.h>

#include "copyprof_report.h"
#include "copyprof_report_buffer.h"
#include "profile/CopyProfData.inc"
#include "sanitizer_common/sanitizer_allocator_internal.h"
#include "sanitizer_common/sanitizer_array_ref.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_dense_map_info.h"
#include "sanitizer_common/sanitizer_file.h"
#include "sanitizer_common/sanitizer_libc.h"
#include "sanitizer_common/sanitizer_placement_new.h"
#include "sanitizer_common/sanitizer_posix.h"
#include "sanitizer_common/sanitizer_stackdepot.h"
#include "sanitizer_common/sanitizer_stacktrace.h"
#include "sanitizer_common/sanitizer_type_traits.h"

namespace __copyprof {
namespace {

using ::llvm::copyprof::BuildIdMaxSize;
using ::llvm::copyprof::Header;
using ::llvm::copyprof::RawMagic64;
using ::llvm::copyprof::RawVersion;
using ::llvm::copyprof::SegmentEntry;
// Aliased to avoid shadowing `__sanitizer::Report`.
using RawReport = ::llvm::copyprof::Report;
using AddressRange = LoadedModule::AddressRange;

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "CopyProf file backend assumes little-endian byte order");

// `WriteToFile` issues a single `internal_write` (which already retries on
// `EINTR` on Linux) and returns `true` on partial writes, so loop until all
// bytes are written.
bool WriteAll(fd_t fd, const void* buf, uptr size, error_t* err) {
  const char* ptr = static_cast<const char*>(buf);
  uptr remaining = size;
  while (remaining > 0) {
    uptr written = 0;
    error_t write_err = 0;
    if (!WriteToFile(fd, ptr, remaining, &written, &write_err) ||
        written == 0) {
      if (err != nullptr)
        *err = write_err;
      return false;
    }
    ptr += written;
    remaining -= written;
  }
  return true;
}

// Fixed-size buffered writer to batch writes without allocating a large
// contiguous buffer.
class BufferedWriter {
 public:
  explicit BufferedWriter(fd_t fd) : fd_(fd) {}

  template <class T>
  bool WritePod(const T& pod) {
    static_assert(is_trivially_copyable<T>::value,
                  "T must be trivially copyable");
    return Write(&pod, sizeof(T));
  }

  bool Flush() {
    if (pos_ == 0)
      return true;
    if (!WriteAll(fd_, buf_, pos_, &last_error_))
      return false;
    bytes_flushed_ += pos_;
    pos_ = 0;
    return true;
  }

  u64 bytes_flushed() const { return bytes_flushed_; }
  error_t last_error() const { return last_error_; }

 private:
  bool Write(const void* data, uptr size) {
    const char* src = static_cast<const char*>(data);
    while (size > 0) {
      if (pos_ == sizeof(buf_) && !Flush())
        return false;
      uptr chunk = Min(size, sizeof(buf_) - pos_);
      internal_memcpy(buf_ + pos_, src, chunk);
      pos_ += chunk;
      src += chunk;
      size -= chunk;
    }
    return true;
  }

  fd_t fd_;
  uptr pos_ = 0;
  u64 bytes_flushed_ = 0;
  error_t last_error_ = 0;
  char buf_[16384];
};

bool WriteSegments(BufferedWriter& writer, ArrayRef<LoadedModule> modules,
                   u64* num_segments_out) {
  u64 num_segments = 0;
  for (const LoadedModule& module : modules) {
    for (const AddressRange& segment : module.ranges()) {
      if (!segment.executable)
        continue;
      SegmentEntry entry = {};
      entry.Start = segment.beg;
      entry.End = segment.end;
      entry.Offset = module.base_address();
      CHECK_LE(module.uuid_size(), BuildIdMaxSize);
      entry.BuildIdSize = module.uuid_size();
      if (entry.BuildIdSize > 0)
        internal_memcpy(entry.BuildId, module.uuid(), entry.BuildIdSize);
      if (!writer.WritePod(entry))
        return false;
      ++num_segments;
    }
  }
  *num_segments_out = num_segments;
  return true;
}

bool WriteStacks(BufferedWriter& writer, const DenseMap<u32, bool>& stack_ids) {
  bool ok = true;
  stack_ids.forEach([&](const auto& kv) {
    const u32 id = kv.first;
    const StackTrace st = StackDepotGet(id);
    u64 frame_count = 0;
    if (st.trace != nullptr) {
      while (frame_count < st.size && st.trace[frame_count] != 0) ++frame_count;
    }

    if (!writer.WritePod(static_cast<u64>(id)) ||
        !writer.WritePod(frame_count)) {
      ok = false;
      return false;
    }
    for (u64 i = 0; i < frame_count; ++i) {
      // Stored PCs are return addresses; adjust to the preceding instruction
      // for symbolization.
      uptr pc = StackTrace::GetPreviousInstructionPc(st.trace[i]);
      if (!writer.WritePod(static_cast<u64>(pc))) {
        ok = false;
        return false;
      }
    }
    return true;
  });
  return ok;
}

}  // namespace

FileBackend* FileBackend::Create(const char* path) {
  if (!path || path[0] == '\0')
    return nullptr;
  const uptr pid = internal_getpid();
  InternalScopedString profile_path;
  profile_path.AppendF("%s.%zu.%llu.copyprof", path, pid, NanoTime());
  // Use `internal_open` with `O_CLOEXEC` (which `OpenFile` omits) so the
  // profile descriptor does not leak into `exec()`'d child processes.
  error_t err = 0;
  uptr res = internal_open(profile_path.data(),
                           O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0660);
  if (internal_iserror(res, &err)) {
    Report("%s: ERROR: failed to open profile file '%s' (reason: %d)\n",
           SanitizerToolName, profile_path.data(), err);
    return nullptr;
  }
  const fd_t raw_fd = static_cast<fd_t>(res);
  const fd_t fd = ReserveStandardFds(raw_fd);
  // `ReserveStandardFds` duplicates via `internal_dup`, which clears
  // `FD_CLOEXEC`. `sanitizer_common` has no `internal_fcntl` wrapper, so call
  // `fcntl` directly.
  if (fd != raw_fd)
    CHECK_EQ(0, fcntl(fd, F_SETFD, FD_CLOEXEC));

  // Write a placeholder header to reserve space at the start of the file.
  Header header = {};
  err = 0;
  if (!WriteAll(fd, &header, sizeof(header), &err)) {
    Report("%s: ERROR: failed to write profile header to '%s' (reason: %d)\n",
           SanitizerToolName, profile_path.data(), err);
    CloseFile(fd);
    internal_unlink(profile_path.data());
    return nullptr;
  }
  return new (InternalAlloc(sizeof(FileBackend)))
      FileBackend(fd, pid, internal_strdup(profile_path.data()));
}

FileBackend::FileBackend(fd_t report_fd, uptr owner_pid, char* profile_path)
    : report_fd_(report_fd),
      owner_pid_(owner_pid),
      profile_path_(profile_path) {}

void FileBackend::Flush(const ReportBuffer* buffer) {
  if (report_fd_ == kInvalidFd)
    return;
  if (internal_getpid() != owner_pid_) {
    CloseFile(report_fd_);
    report_fd_ = kInvalidFd;
    return;
  }

  const char* data = buffer->data();
  const usize pos = buffer->pos();
  UNINITIALIZED BufferedWriter writer(report_fd_);
  u64 count = 0;
  bool ok = true;
  for (usize offset = 0; offset + sizeof(CopyProfReport) <= pos;
       offset += sizeof(CopyProfReport)) {
    const auto* src = reinterpret_cast<const CopyProfReport*>(data + offset);
    if (src->stack_trace_id != 0) {
      // `StackDepot` reserves the top bit, so valid IDs never collide with
      // `DenseMapInfo<u32>::getEmptyKey()` (`~0u`).
      CHECK_NE(src->stack_trace_id, DenseMapInfo<u32>::getEmptyKey());
      seen_stack_ids_.try_emplace(src->stack_trace_id, true);
    }
    const RawReport report{/*StackTraceId=*/src->stack_trace_id,
                           /*CopyNumBytes=*/src->copy_num_bytes};
    if (!writer.WritePod(report)) {
      ok = false;
      break;
    }
    ++count;
  }
  if (!ok || !writer.Flush()) {
    Report(
        "%s: ERROR: failed to write reports to '%s' (reason: %d); profile file "
        "is corrupt\n",
        SanitizerToolName, profile_path_, writer.last_error());
    CloseFile(report_fd_);
    report_fd_ = kInvalidFd;
    return;
  }
  num_reports_ += count;
}

void FileBackend::Finalize() {
  // Do not overwrite the parent process's profile after a `fork()` without
  // `exec()`. Check before releasing `seen_stack_ids_` or `profile_path_` in
  // case the parent's background thread was mid-`DenseMap::grow()` or holding
  // the internal allocator lock when `fork()` ran.
  if (internal_getpid() != owner_pid_) {
    if (report_fd_ != kInvalidFd) {
      CloseFile(report_fd_);
      report_fd_ = kInvalidFd;
    }
    return;
  }

  // `ReportSink::Disable()` frees the backend via `InternalFree` without
  // invoking its destructor, so release owned resources on every return path.
  // Use `swap` because `DenseMap::clear()` keeps its bucket mapping allocated
  // and `DenseMap::operator=(DenseMap&&)` in `sanitizer_dense_map.h` does not
  // compile.
  DenseMap<u32, bool> stack_ids;
  stack_ids.swap(seen_stack_ids_);
  char* profile_path = profile_path_;
  profile_path_ = nullptr;
  auto free_path = at_scope_exit([profile_path] {
    if (profile_path != nullptr)
      InternalFree(profile_path);
  });

  if (report_fd_ == kInvalidFd)
    return;
  const fd_t fd = report_fd_;
  report_fd_ = kInvalidFd;
  FileCloser closer(fd);

  const u64 segment_offset = sizeof(Header) + num_reports_ * sizeof(RawReport);
  ListOfModules list;
  list.init();
  ArrayRef<LoadedModule> modules(list.begin(), list.end());

  UNINITIALIZED BufferedWriter writer(fd);
  u64 num_segments = 0;
  if (!WriteSegments(writer, modules, &num_segments) ||
      !WriteStacks(writer, stack_ids) || !writer.Flush()) {
    Report(
        "%s: ERROR: failed to write profile metadata to '%s' (reason: %d); "
        "profile file is corrupt\n",
        SanitizerToolName, profile_path, writer.last_error());
    return;
  }

  // Patch the placeholder header at the start of the file.
  Header header = {};
  header.Magic = RawMagic64;
  header.Version = RawVersion;
  header.TotalSize = segment_offset + writer.bytes_flushed();
  header.ReportOffset = sizeof(Header);
  header.NumReports = num_reports_;
  header.SegmentOffset = segment_offset;
  header.NumSegments = num_segments;
  header.StackOffset = segment_offset + num_segments * sizeof(SegmentEntry);
  header.NumStacks = stack_ids.size();
  error_t err = 0;
  if (internal_iserror(internal_lseek(fd, 0, SEEK_SET), &err) ||
      !WriteAll(fd, &header, sizeof(header), &err))
    Report(
        "%s: ERROR: failed to finalize profile header in '%s' (reason: %d); "
        "profile file is corrupt\n",
        SanitizerToolName, profile_path, err);
}

}  // namespace __copyprof
