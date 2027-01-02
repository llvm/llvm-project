//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Death tests for freelist_heap.
///
//===----------------------------------------------------------------------===//
#include "src/__support/freelist_heap.h"
#include "test/UnitTest/Test.h"

// Just a stub, not really used
asm(".globl _end, __llvm_libc_heap_limit\n_end:\n__llvm_libc_heap_limit:\n");

using LIBC_NAMESPACE::BlockRef;
using LIBC_NAMESPACE::FreeListHeap;
using LIBC_NAMESPACE::cpp::byte;
using LIBC_NAMESPACE::cpp::span;

TEST(LlvmLibcFreeListHeapDeathTest, DoubleFreeDeath) {
  byte buf[2048] = {byte(0)};
  FreeListHeap allocator(buf);
  void *ptr = allocator.allocate(512);
  ASSERT_NE(ptr, static_cast<void *>(nullptr));
  allocator.free(ptr);
#if LIBC_COPT_HARDENING_MODE >= LIBC_HARDENING_MODE_FAST
  EXPECT_EXITS([&] { allocator.free(ptr); }, 255);
#endif
}

TEST(LlvmLibcFreeListHeapDeathTest, DoubleFreeOfMergedBlockDeath) {
  byte buf[2048] = {byte(0)};
  FreeListHeap allocator(buf);
  void *ptr1 = allocator.allocate(256);
  void *ptr2 = allocator.allocate(256);
  void *ptr3 = allocator.allocate(256);
  ASSERT_NE(ptr3, static_cast<void *>(nullptr));
  allocator.free(ptr1);
  allocator.free(ptr2);
#if LIBC_COPT_HARDENING_MODE >= LIBC_HARDENING_MODE_FAST
  EXPECT_EXITS([&] { allocator.free(ptr2); }, 255);
#endif
}

TEST(LlvmLibcFreeListHeapDeathTest, InvalidPointerDeath) {
  alignas(BlockRef::MIN_ALIGN) byte buf[2048] = {byte(0)};
  // The heap leaves out both ends of the buffer.
  span<byte> region(buf);
  FreeListHeap allocator(region.subspan(256, 1536));
  byte *ptr = static_cast<byte *>(allocator.allocate(512));
  ASSERT_NE(ptr, static_cast<byte *>(nullptr));
#if LIBC_COPT_HARDENING_MODE >= LIBC_HARDENING_MODE_FAST
  // Before and after the heap.
  EXPECT_EXITS([&] { allocator.free(buf + BlockRef::MIN_ALIGN); }, 255);
  EXPECT_EXITS([&] { allocator.free(buf + 1920); }, 255);
  // The start of the heap, which has no space for a header before it.
  EXPECT_EXITS([&] { allocator.free(buf + 256); }, 255);
  // Not aligned.
  EXPECT_EXITS([&] { allocator.free(ptr + 1); }, 255);
  // Inside of the allocation, where the header is zero.
  EXPECT_EXITS([&] { allocator.free(ptr + 128); }, 255);
  EXPECT_EXITS([&] { allocator.realloc(ptr + 128, 1024); }, 255);
#endif
}

TEST(LlvmLibcFreeListHeapDeathTest, CorruptedHeaderDeath) {
  byte buf[2048] = {byte(0)};
  FreeListHeap allocator(buf);
  byte *ptr1 = static_cast<byte *>(allocator.allocate(256));
  byte *ptr2 = static_cast<byte *>(allocator.allocate(256));
  ASSERT_NE(ptr1, static_cast<byte *>(nullptr));
  ASSERT_NE(ptr2, static_cast<byte *>(nullptr));
#if LIBC_COPT_HARDENING_MODE >= LIBC_HARDENING_MODE_FAST
  // Write past the end of the first allocation, over the size of the second
  // one, which then ends outside of the heap.
  size_t used_size = allocator.allocation_size(ptr1);
  ASSERT_LT(ptr1 + used_size, ptr2);
  for (byte *p = ptr1 + used_size; p != ptr2; ++p)
    *p = byte(0x40);
  EXPECT_EXITS([&] { allocator.free(ptr2); }, 255);
  EXPECT_EXITS([&] { allocator.realloc(ptr2, 128); }, 255);
  EXPECT_EXITS([&] { allocator.realloc(ptr2, 512); }, 255);
  EXPECT_EXITS([&] { allocator.allocation_size(ptr2); }, 255);
#endif
}

TEST(LlvmLibcFreeListHeapDeathTest, UseAfterFreeDeath) {
  byte buf[2048] = {byte(0)};
  FreeListHeap allocator(buf);
  void *ptr = allocator.allocate(512);
  ASSERT_NE(ptr, static_cast<void *>(nullptr));
  allocator.free(ptr);
#if LIBC_COPT_HARDENING_MODE > LIBC_HARDENING_MODE_FAST
  new (ptr) uintptr_t{0xDEADBEEF};
  EXPECT_EXITS([&] { allocator.integrity_check(); }, 255);
#endif
}
