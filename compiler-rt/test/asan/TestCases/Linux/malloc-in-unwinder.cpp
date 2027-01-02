// Test that a malloc called by the unwinder does not unwind again.
// libgcc's unwinder sorts the FDEs of an object registered with
// __register_frame the first time it looks up a pc in it, and it calls malloc
// twice to do so while holding a mutex. If the second malloc unwinds again, it
// deadlocks on that mutex.

// RUN: %clangxx_asan -O0 %s -o %t
// RUN: %env_asan_opts=fast_unwind_on_malloc=0 %run %t 2>&1 | FileCheck %s

// ARM EHABI has no __register_frame. Bionic's dl_iterate_phdr gives the
// executable's path in dlpi_name, not an empty string.
// UNSUPPORTED: android, target={{(arm|thumb).*}}

#include <link.h>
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

int main() {
  // Register the executable's own .eh_frame, so that the unwinder finds main
  // in the registered object before it searches the loaded modules.
  const void *eh_frame = nullptr;
  dl_iterate_phdr(FindEhFrame, &eh_frame);
  if (!eh_frame) {
    fprintf(stderr, "no .eh_frame_hdr\n");
    return 1;
  }
  __register_frame(eh_frame);
  void *volatile p = malloc(1);
  free(p);
  fprintf(stderr, "DONE\n");
  // CHECK: DONE
  return 0;
}
