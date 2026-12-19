// clang-format off
// RUN: %libomptarget-compile-generic -DREQ=0x48 && %libomptarget-run-generic 2>&1 | %fcheck-generic -check-prefix=GOOD
// RUN: %libomptarget-compile-generic -DREQ=0x08 && %not --crash %libomptarget-run-generic 2>&1 | %fcheck-generic -check-prefix=BAD
// RUN: %libomptarget-compile-generic -DREQ=0xc8 && %not --crash %libomptarget-run-generic 2>&1 | %fcheck-generic -check-prefix=BAD-UNTRACKED
// clang-format on

// requires self_maps must be used consistently by all images, like
// unified_shared_memory. The first image requires self_maps (0x48), the
// second REQ.

#include <stdint.h>
#include <stdio.h>

typedef struct {
  uint64_t Reserved;
  uint16_t Version;
  uint16_t Kind;
  uint32_t Flags;
  void *Address;
  char *SymbolName;
  uint64_t Size;
  uint64_t Data;
  void *AuxAddr;
} __tgt_offload_entry;

enum Flags {
  OMP_REGISTER_REQUIRES = 0x10,
};

typedef struct {
  void *ImageStart;
  void *ImageEnd;
  __tgt_offload_entry *EntriesBegin;
  __tgt_offload_entry *EntriesEnd;
} __tgt_device_image;

typedef struct {
  int32_t NumDeviceImages;
  __tgt_device_image *DeviceImages;
  __tgt_offload_entry *HostEntriesBegin;
  __tgt_offload_entry *HostEntriesEnd;
} __tgt_bin_desc;

void __tgt_register_lib(__tgt_bin_desc *Desc);

int main() {
  __tgt_offload_entry entries[] = {
      {0, 0, 1, OMP_REGISTER_REQUIRES, NULL, "", 0, 0x48, NULL},
      {0, 0, 1, OMP_REGISTER_REQUIRES, NULL, "", 0, REQ, NULL}};
  __tgt_device_image image = {NULL, NULL, &entries[0], &entries[1] + 1};
  __tgt_bin_desc bin = {1, &image, &entries[0], &entries[1] + 1};
  __tgt_register_lib(&bin);
  // GOOD: SUCCESS
  // BAD: '#pragma omp requires self_maps' not used consistently!
  // BAD-UNTRACKED: ompx_untracked_self_maps' not used consistently!
  printf("SUCCESS\n");
  return 0;
}
