//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Linux implementation of internal state and formatting for syslog.
///
//===----------------------------------------------------------------------===//

#include "src/syslog/linux/syslog_internal.h"

#include "hdr/fcntl_macros.h"
#include "hdr/syslog_macros.h"
#include "hdr/time_macros.h"
#include "hdr/types/pid_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/struct_timespec.h"
#include "hdr/types/struct_tm.h"
#include "hdr/unistd_macros.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/stringstream.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/close.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/getpid.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/openat.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/write.h"
#include "src/__support/arg_list.h"
#include "src/__support/integer_to_string.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/printf_main.h"
#include "src/__support/printf_core/writer.h"
#include "src/__support/threads/mutex.h"
#include "src/__support/time/clock_gettime.h"
#include "src/errno/program_invocation_short_name.h"
#include "src/syslog/linux/log_connection.h"
#include "src/time/strftime_core/strftime_main.h"
#include "src/time/time_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace syslog_internal {

namespace {

constexpr size_t BUFFER_SIZE = 256;
constexpr size_t RECORD_SIZE = 2048;
// The length of "Mmm dd HH:MM:SS ".
constexpr size_t TIMESTAMP_LENGTH = 16;

Mutex log_mutex(/*is_priority_inherit=*/false, /*is_recursive=*/false,
                /*is_robust=*/false, /*is_pshared=*/false);
LIBC_CONSTINIT detail::LogState log_state;

// Guarded by log_mutex.
LIBC_CONSTINIT LogConnection log_connection;

int append_to_record(cpp::string_view str, void *record) {
  // A record that does not fit is truncated.
  *static_cast<cpp::StringStream *>(record) << str;
  return printf_core::WRITE_OK;
}

// |record| is followed by a null byte.
void send_record(cpp::string_view record, int options) {
  // What follows the priority and the timestamp is what a person reads.
  size_t start = 0;
  while (start < record.size() && record[start] != '>')
    ++start;
  start += 1 + TIMESTAMP_LENGTH;
  if (start > record.size())
    start = record.size();
  const cpp::string_view text = record.substr(start);

  if (options & LOG_PERROR) {
    linux_syscalls::write(STDERR_FILENO, text.data(), text.size());
    linux_syscalls::write(STDERR_FILENO, "\n", 1);
  }

  if (!log_connection.send(record) && (options & LOG_CONS)) {
    ErrorOr<int> console = linux_syscalls::openat(AT_FDCWD, "/dev/console",
                                                  O_WRONLY | O_NOCTTY, 0);
    if (console) {
      linux_syscalls::write(*console, text.data(), text.size());
      linux_syscalls::write(*console, "\r\n", 2);
      linux_syscalls::close(*console);
    }
  }
}

} // namespace

namespace detail {

bool write_log_message(
    printf_core::Writer<printf_core::OverflowMode::CALLBACK> &writer,
    const LogState &state, int priority, const char *__restrict format,
    internal::ArgList &args, const tm &timestamp, pid_t pid,
    const char *default_ident) {
  if (!state.allows_priority(priority))
    return false;
  if ((priority & FACILITY_MASK) == 0)
    priority |= state.facility;

  const char *ident = state.ident;
  if (ident == nullptr)
    ident = default_ident;
  if (ident == nullptr)
    ident = "";

  writer.write('<');
  const IntegerToString<int> priority_str(priority);
  writer.write(priority_str.view());
  writer.write('>');

  // RFC 3164 timestamp format: abbreviated month name, space-padded day of
  // month, and 24-hour HH:MM:SS time
  // (e.g. "Nov 14 01:02:03 " or "Jan  5 23:59:58 ").
  if (!strftime_core::strftime_main(&writer, "%b %e %T ", &timestamp)
           .has_value())
    return false;

  writer.write(ident);
  if (state.options & LOG_PID) {
    writer.write('[');
    const IntegerToString<pid_t> pid_str(pid);
    writer.write(pid_str.view());
    writer.write(']');
  }
  writer.write(cpp::string_view(": "));

  if (!printf_core::printf_main(&writer, format, args).has_value())
    return false;

  const auto &wb = writer.get_write_buffer();
  if (wb.buff_cur == 0 || wb.buff[wb.buff_cur - 1] != '\n')
    writer.write('\n');

  return true;
}

} // namespace detail

void open_log(const char *ident, int options, int facility) {
  log_mutex.lock();
  log_state.configure(ident, options, facility);
  if (options & LOG_NDELAY)
    log_connection.connect();
  log_mutex.unlock();
}

void close_log() {
  log_mutex.lock();
  log_connection.disconnect();
  log_state.reset();
  log_mutex.unlock();
}

void set_log_path(const char *path) {
  log_mutex.lock();
  log_connection.set_path(path);
  log_mutex.unlock();
}

int set_log_mask(int mask) {
  log_mutex.lock();
  int old_mask = log_state.update_mask(mask);
  log_mutex.unlock();
  return old_mask;
}

void log_message(int priority, const char *__restrict format,
                 internal::ArgList &args) {
  log_mutex.lock();
  if (log_state.allows_priority(priority)) {
    timespec now = {};
    internal::clock_gettime(CLOCK_REALTIME, &now);
    tm local_time = {};
    if (time_utils::localtime_internal(&now.tv_sec, &local_time).has_value()) {
      pid_t pid = (log_state.options & LOG_PID) ? linux_syscalls::getpid() : 0;
      char data[RECORD_SIZE];
      // The last byte is kept for the null after the record.
      cpp::StringStream record({data, sizeof(data) - 1});
      char buffer[BUFFER_SIZE];
      printf_core::Writer writer = printf_core::make_writer(
          buffer, sizeof(buffer),
          &printf_core::overflow_write_flush_to_sink<char, append_to_record>,
          &record);
      if (detail::write_log_message(writer, log_state, priority, format, args,
                                    local_time, pid,
                                    program_invocation_short_name)) {
        writer.get_write_buffer().flush_to_sink<append_to_record>(&record);
        size_t length = record.str().size();
        if (length > 0 && data[length - 1] == '\n')
          --length;
        data[length] = '\0';
        send_record(cpp::string_view(data, length), log_state.options);
      }
    }
  }
  log_mutex.unlock();
}

} // namespace syslog_internal
} // namespace LIBC_NAMESPACE_DECL
