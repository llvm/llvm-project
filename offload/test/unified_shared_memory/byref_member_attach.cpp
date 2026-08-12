// RUN: %libomptarget-compilexx-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

// A reference member of a structure, referring to a pointer, where the pointee
// was given device storage by an earlier construct.
//
// Mapping the member directly is what makes this distinct: a whole-structure map
// produces an ordinary attach entry, whereas mapping the reference member
// produces a PTR_AND_OBJ entry, which is attached as the mapping is processed
// rather than afterwards.
//
// That eager attachment is skipped when the storage holding the pointer is the
// original storage, which under unified shared memory it is here. So the pointee
// being device-bound while the pointer is not does not write a device address
// into the original pointer -- it means the device reaches the pointee through
// the original storage instead, and the close mapping of the pointee is not used
// on this path.

#include <cstdio>
#include <omp.h>

#pragma omp requires unified_shared_memory

int arr[10];

struct WithRef {
  int *&ref;
};

int main() {
  for (int i = 0; i < 10; ++i)
    arr[i] = i + 1;

  int *p = &arr[0];
  WithRef s{p};

  // The unified_shared_memory requirement is registered when a device image is
  // loaded, so the program needs a target region for it to take effect.
#pragma omp target
  {
  }

  int dev = omp_get_default_device();

  // The pointee is mapped on its own, and with close, so it has device storage
  // that this construct cannot give up.
#pragma omp target enter data map(close, alloc : arr)

  // CHECK: arr: device-bound
  std::printf("arr: %s\n", omp_get_mapped_ptr(&arr[0], dev) == (void *)&arr[0]
                               ? "host-bound"
                               : "device-bound");

  int *ref_before = p;

  // The reference member, so a PTR_AND_OBJ entry for the pointer it refers to.
#pragma omp target enter data map(alloc : s.ref)

  // CHECK: p: intact
  std::printf("p: %s\n", ref_before == p ? "intact" : "overwritten");

  int from_device = -1;
#pragma omp target map(present, alloc : s.ref) map(from : from_device)
  {
    from_device = s.ref[0];
  }

  // Reached through the original storage, so the value is the host one rather
  // than whatever the close allocation holds.
  // CHECK: device s.ref[0] = 1
  std::printf("device s.ref[0] = %d\n", from_device);

  // CHECK: Done!
  std::printf("Done!\n");
  return 0;
}
