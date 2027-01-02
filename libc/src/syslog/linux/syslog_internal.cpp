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

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/syslog_macros.h"
#include "hdr/time_macros.h"
#include "hdr/types/pid_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "hdr/types/struct_timespec.h"
#include "hdr/types/struct_tm.h"
#include "hdr/unistd_macros.h"
#include "src/__support/CPP/span.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/close.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/getpid.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/openat.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/write.h"
#include "src/__support/arg_list.h"
#include "src/__support/error_or.h"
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

// The most that is sent for one message. The rest of a longer one is dropped.
static constexpr size_t RECORD_SIZE = 2048;
// The length of "Mmm dd HH:MM:SS ".
static constexpr size_t TIMESTAMP_LENGTH = 16;

static Mutex log_mutex(/*is_priority_inherit=*/false, /*is_recursive=*/false,
                       /*is_robust=*/false, /*is_pshared=*/false);

// Guarded by log_mutex.
LIBC_CONSTINIT static detail::LogState log_state;
LIBC_CONSTINIT static LogConnection log_connection;

// Returns the part of a record that is meant for a person, which comes after
// the priority and the timestamp.
static cpp::string_view text_of(cpp::string_view record) {
  const size_t start = record.find_first_of('>') + 1 + TIMESTAMP_LENGTH;
  return start < record.size() ? record.substr(start) : record;
}

// Writes all of the text if it can. There is nobody to tell that it could not.
static void write_all(int fd, cpp::string_view text) {
  while (!text.empty()) {
    ErrorOr<ssize_t> written =
        linux_syscalls::write(fd, text.data(), text.size());
    if (!written && written.error() == EINTR)
      continue;
    if (!written || *written <= 0)
      return;
    text.remove_prefix(static_cast<size_t>(*written));
  }
}

// Sends a record to the logger and to where else `options` asks for. The last
// byte of the record is its terminator, which this function sets.
static void send_record(cpp::span<char> record, int options) {
  const cpp::string_view view(record.data(), record.size());
  const cpp::string_view text = text_of(view);
  char &terminator = record[record.size() - 1];

  if (options & LOG_PERROR) {
    terminator = '\n';
    write_all(STDERR_FILENO, text);
  }

  terminator = '\0';
  log_mutex.lock();
  const bool sent = log_connection.send(view);
  log_mutex.unlock();
  if (sent || !(options & LOG_CONS))
    return;

  ErrorOr<int> console =
      linux_syscalls::openat(AT_FDCWD, "/dev/console",
                             O_WRONLY | O_NOCTTY | O_CLOEXEC | O_NONBLOCK, 0);
  if (!console)
    return;
  terminator = '\n';
  write_all(*console, text);
  linux_syscalls::close(*console);
}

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
  const detail::LogState state = log_state;
  log_mutex.unlock();
  if (!state.allows_priority(priority))
    return;

  timespec now = {};
  internal::clock_gettime(CLOCK_REALTIME, &now);
  tm local_time = {};
  if (!time_utils::localtime_internal(&now.tv_sec, &local_time).has_value())
    return;

  const pid_t pid = (state.options & LOG_PID) ? linux_syscalls::getpid() : 0;
  char record[RECORD_SIZE];
  // One byte is left for the terminator.
  printf_core::Writer writer = printf_core::make_writer(
      record, sizeof(record) - 1,
      &printf_core::overflow_write_drop_overflow<char>);
  if (!detail::write_log_message(writer, state, priority, format, args,
                                 local_time, pid,
                                 program_invocation_short_name))
    return;

  size_t length = writer.get_write_buffer().buff_cur;
  if (length > 0 && record[length - 1] == '\n')
    --length;
  send_record({record, length + 1}, state.options);
}

} // namespace syslog_internal
} // namespace LIBC_NAMESPACE_DECL
