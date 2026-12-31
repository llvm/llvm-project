// Verifies that standalone LSan clears recycled primary chunks returned by
// realloc(nullptr, size) and clears the newly grown tail on realloc(p, size)
// so stale pointers cannot hide leaks.
//
// RUN: %clangxx_lsan %s -o %t
// RUN: %run %t
// REQUIRES: lsan-standalone

#include <cassert>
#include <cstddef>
#include <cstdlib>

static void Fill(void *p, unsigned char val, size_t n) {
  auto *bytes = static_cast<volatile unsigned char *>(p);
  for (size_t i = 0; i < n; ++i)
    bytes[i] = val;
}

static void Check(void *p, size_t begin, size_t end, unsigned char expected) {
  auto *bytes = static_cast<volatile unsigned char *>(p);
  for (size_t i = begin; i < end; ++i)
    assert(bytes[i] == expected);
}

int main() {
  constexpr size_t kOldSize = 32;
  constexpr size_t kNewSize = 128;

  // realloc(nullptr, kNewSize) must clear a recycled primary chunk.
  void *dirty = malloc(kNewSize);
  assert(dirty);
  Fill(dirty, 0x5a, kNewSize);
  free(dirty);

  void *volatile null_ptr = nullptr;
  void *p = realloc(null_ptr, kNewSize);
  assert(p == dirty);
  Check(p, 0, kNewSize, 0);
  free(p);

  // Growing realloc(old_p, kNewSize) must preserve [0, kOldSize) and clear
  // [kOldSize, kNewSize) in a recycled primary chunk.
  void *old_p = malloc(kOldSize);
  assert(old_p);
  Fill(old_p, 0x33, kOldSize);

  dirty = malloc(kNewSize);
  assert(dirty);
  Fill(dirty, 0x5a, kNewSize);
  free(dirty);

  void *grown = realloc(old_p, kNewSize);
  assert(grown == dirty);
  Check(grown, 0, kOldSize, 0x33);
  Check(grown, kOldSize, kNewSize, 0);
  free(grown);

  return 0;
}
