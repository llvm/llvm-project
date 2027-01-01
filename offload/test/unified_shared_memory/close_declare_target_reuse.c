// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic -check-prefixes=PLAIN
//
// RUN: %libomptarget-compile-generic -DCLOSE=1
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic -check-prefixes=CLOSE

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

// Mapping declare-target storage, with and without the close modifier, checked by
// device address rather than by the value that comes back.
//
// A declare-target variable's storage is on the device for the whole program, so
// a map of it should refer to that storage rather than getting its own. Comparing
// the address obtained before the map with the one obtained after says so
// directly: they have to be the same object.
//
// A variable that is not declare-target is mapped alongside as a control, since it
// should be absent before the map and absent again after it, where the
// declare-target one stays present throughout.
//
// The exit maps the same storage the enter did. Naming a wider range there would
// not find the mapping to release, which is a separate question from this one.

#include <omp.h>
#include <stdio.h>

#pragma omp requires unified_shared_memory

#pragma omp begin declare target
int declare_target_arr[10];
#pragma omp end declare target

int ordinary_arr[10];

static int present(void *P) {
  return omp_target_is_present(P, omp_get_default_device());
}

int main(void) {
  // The unified_shared_memory requirement is registered when a device image is
  // loaded, so the program needs a target region for it to take effect.
#pragma omp target
  {
  }

  int dev = omp_get_default_device();

  void *before_map = omp_get_mapped_ptr(&declare_target_arr[1], dev);

  // A declare-target variable's storage is present for the whole program, and an
  // ordinary one's is not.
  //
  // FIXME: expected "1 0". The entry registered for a declare-target variable
  // under unified shared memory describes the device reference pointer rather
  // than the variable, so a query about the variable finds nothing. A later
  // change in this series communicates the variable's own extent.
  // PLAIN: present before mapping: 0 0
  // CLOSE: present before mapping: 0 0
  printf("present before mapping: %d %d\n", present(&declare_target_arr[1]),
         present(&ordinary_arr[1]));

#if CLOSE
#pragma omp target enter data map(close, to : declare_target_arr[1],           \
                                      ordinary_arr[1])
#else
#pragma omp target enter data map(to : declare_target_arr[1], ordinary_arr[1])
#endif

  void *after_map = omp_get_mapped_ptr(&declare_target_arr[1], dev);

  // FIXME: expected "1 1" in both variations, for the same reason.
  // PLAIN: present after mapping: 0 0
  // CLOSE: present after mapping: 1 1
  printf("present after mapping: %d %d\n", present(&declare_target_arr[1]),
         present(&ordinary_arr[1]));

  // Whether an address was found at all, reported separately: comparing two
  // addresses that are both absent would otherwise look like agreement.
  //
  // FIXME: expected "yes yes" in both variations, for the same reason.
  // PLAIN: addresses found before/after: no no
  // CLOSE: addresses found before/after: no yes
  printf("addresses found before/after: %s %s\n", before_map ? "yes" : "no",
         after_map ? "yes" : "no");

  // The map should refer to the storage that is already on the device, so the
  // address should not change.
  //
  // FIXME: for CLOSE the expected value is "yes". The mapping does not overlap
  // the entry registered for the variable, so it allocates a second copy of the
  // storage and the address moves. PLAIN reports "yes" only because neither
  // address was found, which the line above distinguishes.
  // PLAIN: declare-target address unchanged by the map: yes
  // CLOSE: declare-target address unchanged by the map: no
  printf("declare-target address unchanged by the map: %s\n",
         before_map == after_map ? "yes" : "no");

#pragma omp target exit data map(from : declare_target_arr[1], ordinary_arr[1])

  // The declare-target storage stays present, the ordinary one does not.
  //
  // FIXME: expected "1 0" in both variations, for the same reason.
  // PLAIN: present after unmapping: 0 0
  // CLOSE: present after unmapping: 0 0
  printf("present after unmapping: %d %d\n", present(&declare_target_arr[1]),
         present(&ordinary_arr[1]));

  // PLAIN: Done!
  // CLOSE: Done!
  printf("Done!\n");
  return 0;
}
