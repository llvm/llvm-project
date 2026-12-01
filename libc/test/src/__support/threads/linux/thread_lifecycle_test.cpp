//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for Linux Thread stack setup, detach/join transitions, and name
/// helpers.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "hdr/types/struct___pthread_cleanup_frame.h"
#include "src/__support/CPP/atomic.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/CPP/stringstream.h"
#include "src/__support/OSUtil/syscall.h"
#include "src/__support/threads/mutex.h"
#include "src/__support/threads/mutex_common.h"
#include "src/__support/threads/sleep.h"
#include "src/__support/threads/thread.h"
#include "src/__support/threads/thread_attributes.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/Test.h"

#include <linux/param.h>
#include <sys/syscall.h>

namespace {

struct HoldState {
  LIBC_NAMESPACE::Mutex mu{/*is_priority_inherit=*/false,
                           /*is_recursive=*/false,
                           /*is_robust=*/false,
                           /*is_pshared=*/false};
  LIBC_NAMESPACE::cpp::Atomic<uint32_t> done{0};
};

} // namespace

alignas(LIBC_NAMESPACE::STACK_ALIGNMENT) static uintptr_t preset_stack[4096];
alignas(
    LIBC_NAMESPACE::STACK_ALIGNMENT) static unsigned char nonzero_stack[32768];

static int hold_on_mutex(void *arg) {
  auto *state = static_cast<HoldState *>(arg);
  if (state->mu.lock() != LIBC_NAMESPACE::MutexError::NONE)
    return 1;
  if (state->mu.unlock() != LIBC_NAMESPACE::MutexError::NONE)
    return 2;
  state->done.store(1, LIBC_NAMESPACE::cpp::MemoryOrder::RELEASE);
  return 0;
}

static int record_owned_stack_and_exit(void *arg) {
  auto *slot = static_cast<LIBC_NAMESPACE::cpp::Atomic<uintptr_t> *>(arg);
  uintptr_t stack_base = reinterpret_cast<uintptr_t>(
      LIBC_NAMESPACE::current_thread().attrib->stack);
  slot->store(stack_base, LIBC_NAMESPACE::cpp::MemoryOrder::RELEASE);
  return 0;
}

static void record_cleanup_call(void *arg) {
  auto *counter = static_cast<LIBC_NAMESPACE::cpp::Atomic<uint32_t> *>(arg);
  counter->fetch_add(1, LIBC_NAMESPACE::cpp::MemoryOrder::ACQ_REL);
}

static void *return_arg_posix(void *arg) { return arg; }

using LlvmLibcLinuxThreadLifecycleTest =
    LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcLinuxThreadLifecycleTest, DetachedThreadUnmapsOwnedStack) {
  LIBC_NAMESPACE::cpp::Atomic<uintptr_t> stack_addr{0};
  LIBC_NAMESPACE::Thread th;
  ASSERT_EQ(th.run(record_owned_stack_and_exit, &stack_addr, nullptr, 0,
                   EXEC_PAGESIZE, /*detached=*/true),
            0);

  uintptr_t page = 0;
  while ((page = stack_addr.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE)) ==
         0) {
    LIBC_NAMESPACE::sleep_briefly();
  }

  unsigned char vec = 0;
  long last_rc = 0;
  for (int attempt = 0; attempt < 100000; ++attempt) {
    last_rc = LIBC_NAMESPACE::syscall_impl<long>(SYS_mincore,
                                                 reinterpret_cast<void *>(page),
                                                 static_cast<size_t>(1), &vec);
    if (last_rc == -static_cast<long>(ENOMEM) ||
        last_rc == -static_cast<long>(ENOSYS))
      break;
    LIBC_NAMESPACE::syscall_impl<long>(SYS_sched_yield);
  }
  if (last_rc != -static_cast<long>(ENOSYS))
    EXPECT_EQ(last_rc, -static_cast<long>(ENOMEM));
}

TEST_F(LlvmLibcLinuxThreadLifecycleTest, DetachTwiceReturnsAlreadyDetached) {
  HoldState state{};
  ASSERT_EQ(state.mu.lock(), LIBC_NAMESPACE::MutexError::NONE);
  bool locked = true;
  bool started = false;
  bool detached = false;
  LIBC_NAMESPACE::Thread th;
  LIBC_NAMESPACE::cpp::scope_exit cleanup([&] {
    if (locked)
      state.mu.unlock();
    if (!started)
      return;
    if (detached) {
      while (state.done.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE) == 0)
        LIBC_NAMESPACE::sleep_briefly();
    } else {
      int rv = 0;
      th.join(&rv);
    }
  });

  ASSERT_EQ(th.run(hold_on_mutex, &state), 0);
  started = true;

  int first_rc = th.detach();
  detached = true;
  EXPECT_EQ(first_rc, static_cast<int>(LIBC_NAMESPACE::DetachType::SIMPLE));
  EXPECT_EQ(th.detach(),
            static_cast<int>(LIBC_NAMESPACE::DetachType::ALREADY_DETACHED));
}

TEST_F(LlvmLibcLinuxThreadLifecycleTest, JoinAfterDetachReturnsEinval) {
  HoldState state{};
  ASSERT_EQ(state.mu.lock(), LIBC_NAMESPACE::MutexError::NONE);
  bool locked = true;
  bool started = false;
  bool detached = false;
  LIBC_NAMESPACE::Thread th;
  LIBC_NAMESPACE::cpp::scope_exit cleanup([&] {
    if (locked)
      state.mu.unlock();
    if (!started)
      return;
    if (detached) {
      while (state.done.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE) == 0)
        LIBC_NAMESPACE::sleep_briefly();
    } else {
      int rv = 0;
      th.join(&rv);
    }
  });

  ASSERT_EQ(th.run(hold_on_mutex, &state), 0);
  started = true;

  int detach_rc = th.detach();
  detached = true;
  ASSERT_EQ(detach_rc, static_cast<int>(LIBC_NAMESPACE::DetachType::SIMPLE));

  int retval = 0;
  EXPECT_EQ(th.join(&retval), EINVAL);
}

TEST_F(LlvmLibcLinuxThreadLifecycleTest, SmallCallerStackReturnsEinval) {
  alignas(LIBC_NAMESPACE::STACK_ALIGNMENT) unsigned char tiny_stack[64] = {};
  LIBC_NAMESPACE::Thread th1;
  EXPECT_EQ(th1.run(hold_on_mutex, nullptr, tiny_stack, sizeof(tiny_stack)),
            EINVAL);

  if constexpr (sizeof(void *) == 8) {
    alignas(
        LIBC_NAMESPACE::STACK_ALIGNMENT) unsigned char boundary_stack[144] = {};
    LIBC_NAMESPACE::Thread th2;
    EXPECT_EQ(
        th2.run(hold_on_mutex, nullptr, boundary_stack, sizeof(boundary_stack)),
        EINVAL);
  }
}

TEST_F(LlvmLibcLinuxThreadLifecycleTest, CallerStackInitializesAttributes) {
  LIBC_NAMESPACE::cpp::Atomic<uint32_t> cleanup_calls{0};
  __pthread_cleanup_frame preset_frame{&record_cleanup_call, &cleanup_calls,
                                       nullptr};
  for (uintptr_t &word : preset_stack)
    word = reinterpret_cast<uintptr_t>(&preset_frame);

  void *expected = reinterpret_cast<void *>(0x1234);
  LIBC_NAMESPACE::Thread th1;
  ASSERT_EQ(
      th1.run(return_arg_posix, expected, preset_stack, sizeof(preset_stack)),
      0);
  void *retval1 = nullptr;
  ASSERT_EQ(th1.join(&retval1), 0);
  EXPECT_EQ(retval1, expected);
  EXPECT_EQ(cleanup_calls.load(LIBC_NAMESPACE::cpp::MemoryOrder::ACQUIRE), 0U);

  for (unsigned char &byte : nonzero_stack)
    byte = 0xA5;

  LIBC_NAMESPACE::Thread th2;
  ASSERT_EQ(
      th2.run(return_arg_posix, expected, nonzero_stack, sizeof(nonzero_stack)),
      0);
  void *retval2 = nullptr;
  ASSERT_EQ(th2.join(&retval2), 0);
  EXPECT_EQ(retval2, expected);
}

TEST_F(LlvmLibcLinuxThreadLifecycleTest, SetAndGetNameOtherThread) {
  HoldState state{};
  ASSERT_EQ(state.mu.lock(), LIBC_NAMESPACE::MutexError::NONE);
  bool locked = true;
  bool started = false;
  LIBC_NAMESPACE::Thread th;
  LIBC_NAMESPACE::cpp::scope_exit cleanup([&] {
    if (locked)
      state.mu.unlock();
    if (started) {
      int rv = 0;
      th.join(&rv);
    }
  });

  ASSERT_EQ(th.run(hold_on_mutex, &state), 0);
  started = true;

  int set_rc = th.set_name("worker_thread");
  if (set_rc != ENOENT) {
    ASSERT_EQ(set_rc, 0);
    char name_buf[16] = {};
    LIBC_NAMESPACE::cpp::StringStream stream(name_buf);
    ASSERT_EQ(th.get_name(stream), 0);
    EXPECT_STREQ(name_buf, "worker_thread");
  }
}
