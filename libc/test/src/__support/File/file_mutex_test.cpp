//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for the compact recursive FileMutex class.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/type_traits.h"
#include "src/__support/File/file_mutex.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/os.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::FileMutex;

#if LIBC_THREAD_MODE == LIBC_THREAD_MODE_PLATFORM &&                           \
    defined(LIBC_TARGET_OS_IS_LINUX)
static_assert(sizeof(FileMutex) == 8);
static_assert(alignof(FileMutex) == 4);
#elif LIBC_THREAD_MODE == LIBC_THREAD_MODE_SINGLE
static_assert(sizeof(FileMutex) == 1);
static_assert(alignof(FileMutex) == 1);
#if __has_cpp_attribute(no_unique_address)
struct EmptyFileMutexHolder {
  LIBC_NO_UNIQUE_ADDRESS FileMutex mutex;
  char sentinel;
};
static_assert(sizeof(EmptyFileMutexHolder) == 1);
#endif
#endif

static_assert(!LIBC_NAMESPACE::cpp::is_copy_constructible_v<FileMutex>);
static_assert(!LIBC_NAMESPACE::cpp::is_copy_assignable_v<FileMutex>);
static_assert(!LIBC_NAMESPACE::cpp::is_move_constructible_v<FileMutex>);
static_assert(!LIBC_NAMESPACE::cpp::is_move_assignable_v<FileMutex>);

// Verify constant initialization with zero dynamic global constructors.
LIBC_CONSTINIT static FileMutex global_file_mutex;

TEST(LlvmLibcFileMutexTest, ConstinitGlobalLockUnlock) {
  global_file_mutex.lock();
  ASSERT_TRUE(global_file_mutex.try_lock());
  global_file_mutex.unlock();
  global_file_mutex.unlock();
}

TEST(LlvmLibcFileMutexTest, BasicLockAndTryLock) {
  FileMutex mutex;

  mutex.lock();
  mutex.unlock();

  ASSERT_TRUE(mutex.try_lock());
  mutex.unlock();

  mutex.lock();
  mutex.unlock();
}

TEST(LlvmLibcFileMutexTest, RecursiveDepth) {
  constexpr unsigned DEPTH = 64;
  FileMutex mutex;

  for (unsigned i = 0; i < DEPTH; ++i) {
    if ((i % 2) == 0)
      mutex.lock();
    else
      ASSERT_TRUE(mutex.try_lock());
  }

  for (unsigned i = 0; i < DEPTH; ++i)
    mutex.unlock();

  // Mutex must be cleanly released and re-acquirable.
  ASSERT_TRUE(mutex.try_lock());
  mutex.unlock();
}

TEST(LlvmLibcFileMutexTest, UnmatchedUnlockIsNoOp) {
  FileMutex mutex;

  // Unlocking an unlocked mutex must not underflow or corrupt state.
  mutex.unlock();
  mutex.unlock();

  mutex.lock();
  mutex.unlock();
  mutex.unlock();

  ASSERT_TRUE(mutex.try_lock());
  mutex.unlock();
}
