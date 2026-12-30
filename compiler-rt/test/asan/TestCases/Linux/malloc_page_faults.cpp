// Check that malloc faults a new heap page in once, not twice. Linux maps the
// zero page on a read fault.
// RUN: %clangxx_asan -O0 %s -o %t && %run %t

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <unistd.h>

static long PageFaults() {
  rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_minflt;
}

int main() {
  const int kCount = 1000;
  static void *blocks[kCount];
  size_t page_size = sysconf(_SC_PAGESIZE);
  size_t alloc_size = page_size - page_size / 32;
  long before = PageFaults();
  // With the redzone, each block fills one page.
  for (void *&p : blocks)
    p = malloc(alloc_size);
  long faults = PageFaults() - before;
  fprintf(stderr, "%ld faults\n", faults);
  // One fault per block, plus the shadow.
  assert(faults < kCount * 3 / 2);
}
