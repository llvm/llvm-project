//===-- sanitizer_malloc.cpp ------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Private allocator of the internal symbolizer. The symbolizer runs when the
// heap of the process can be locked or corrupted, and should not change it.
//
// Sanitizers call the symbolizer under a lock, so there are no locks here.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

namespace {

struct alignas(16) Chunk {
  size_t size;  // Includes this header.
  Chunk* next;  // For free chunks.
};

// Chunks up to kMaxSize have power of two sizes, and are never unmapped. Larger
// ones are mapped individually.
constexpr size_t kMaxSizeLog = 16;
constexpr size_t kMaxSize = 1 << kMaxSizeLog;
constexpr size_t kRegionSize = 4 * kMaxSize;

Chunk* free_chunks[kMaxSizeLog + 1];
char* region_begin;
char* region_end;

Chunk* Map(size_t size) {
  void* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr == MAP_FAILED)
    return nullptr;
  Chunk* chunk = static_cast<Chunk*>(ptr);
  chunk->size = size;
  return chunk;
}

size_t SizeLog(size_t size) { return 64 - __builtin_clzll(size - 1); }

Chunk* AllocateSmall(size_t size) {
  Chunk*& free_chunk = free_chunks[SizeLog(size)];
  if (Chunk* chunk = free_chunk) {
    free_chunk = chunk->next;
    return chunk;
  }

  size = size_t(1) << SizeLog(size);
  if (size_t(region_end - region_begin) < size) {
    char* region = reinterpret_cast<char*>(Map(kRegionSize));
    if (!region)
      return nullptr;
    region_begin = region;
    region_end = region + kRegionSize;
  }
  Chunk* chunk = reinterpret_cast<Chunk*>(region_begin);
  region_begin += size;
  chunk->size = size;
  return chunk;
}

}  // namespace

extern "C" {

void* malloc(size_t size) {
  if (__builtin_add_overflow(size, sizeof(Chunk), &size))
    size = SIZE_MAX;  // mmap fails and sets errno.
  Chunk* chunk = size <= kMaxSize ? AllocateSmall(size) : Map(size);
  return chunk ? chunk + 1 : nullptr;
}

void free(void* ptr) {
  if (!ptr)
    return;
  Chunk* chunk = static_cast<Chunk*>(ptr) - 1;
  if (chunk->size > kMaxSize) {
    munmap(chunk, chunk->size);
    return;
  }
  Chunk*& free_chunk = free_chunks[SizeLog(chunk->size)];
  chunk->next = free_chunk;
  free_chunk = chunk;
}

// Without no_builtin the compiler can replace the body with a call to calloc.
__attribute__((noinline, no_builtin)) void* calloc(size_t num, size_t size) {
  size_t bytes;
  if (__builtin_mul_overflow(num, size, &bytes))
    bytes = SIZE_MAX;
  void* ptr = malloc(bytes);
  if (ptr)
    memset(ptr, 0, bytes);
  return ptr;
}

void* realloc(void* ptr, size_t size) {
  if (!ptr)
    return malloc(size);
  size_t old_size = (static_cast<Chunk*>(ptr) - 1)->size - sizeof(Chunk);
  if (size <= old_size)
    return ptr;
  void* new_ptr = malloc(size);
  if (new_ptr) {
    memcpy(new_ptr, ptr, old_size);
    free(ptr);
  }
  return new_ptr;
}

}  // extern "C"
