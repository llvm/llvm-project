// Test that a malloc called by the unwinder does not unwind again.
// libgcc's unwinder sorts the FDEs of an object registered with
// __register_frame the first time it looks up a pc in it, and it calls malloc
// twice to do so while holding a mutex. If the second malloc unwinds again, it
// deadlocks on that mutex.

// RUN: %clangxx_asan -O0 %s -pthread -o %t
// RUN: %env_asan_opts=fast_unwind_on_malloc=0 %run %t 2>&1 | FileCheck %s
// RUN: %env_asan_opts=fast_unwind_on_malloc=0:verbosity=1 %run %t thread 2>&1 | FileCheck %s --check-prefixes=THREAD,CHECK

// The AsanThread must be gone before Test runs.
// THREAD: T1 exited

// ARM EHABI has no __register_frame. Bionic's dl_iterate_phdr gives the
// executable's path in dlpi_name, not an empty string.
// UNSUPPORTED: android, target={{(arm|thumb).*}}

#include <limits.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" void __register_frame(const void *);

static int FindEhFrame(dl_phdr_info *info, size_t, void *data) {
  if (info->dlpi_name[0] != '\0')
    return 0;
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr) &phdr = info->dlpi_phdr[i];
    if (phdr.p_type != PT_GNU_EH_FRAME)
      continue;
    const uint8_t *hdr =
        reinterpret_cast<const uint8_t *>(info->dlpi_addr + phdr.p_vaddr);
    // Version 1, with eh_frame_ptr encoded as DW_EH_PE_pcrel | DW_EH_PE_sdata4.
    if (hdr[0] != 1 || hdr[1] != 0x1b)
      return 0;
    int32_t offset;
    memcpy(&offset, hdr + 4, sizeof(offset));
    *static_cast<const void **>(data) = hdr + 4 + offset;
    return 1;
  }
  return 0;
}

static void Test() {
  // Register the executable's own .eh_frame, so that the unwinder finds Test
  // in the registered object before it searches the loaded modules.
  const void *eh_frame = nullptr;
  dl_iterate_phdr(FindEhFrame, &eh_frame);
  if (!eh_frame) {
    fprintf(stderr, "no .eh_frame_hdr\n");
    exit(1);
  }
  __register_frame(eh_frame);
  void *volatile p = malloc(1);
  free(p);
  fprintf(stderr, "DONE\n");
  // CHECK: DONE
}

static pthread_key_t key;

// ASan destroys the AsanThread in the last round of TSD destructors. Its key is
// older than this one, so its destructor runs first in that round.
static void Destructor(void *arg) {
  size_t round = reinterpret_cast<size_t>(arg);
  if (round < PTHREAD_DESTRUCTOR_ITERATIONS)
    pthread_setspecific(key, reinterpret_cast<void *>(round + 1));
  else
    Test();
}

static void *Thread(void *) {
  pthread_setspecific(key, reinterpret_cast<void *>(1));
  return nullptr;
}

int main(int argc, char **argv) {
  if (argc == 1) {
    Test();
    return 0;
  }
  pthread_key_create(&key, Destructor);
  pthread_t t;
  pthread_create(&t, nullptr, Thread, nullptr);
  pthread_join(t, nullptr);
  return 0;
}
