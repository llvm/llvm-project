// RUN: %libomptarget-compilexx-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

// The same lambda capture as lambda_capture_attach.cpp, but with the closure
// mapped by an earlier construct.
//
// That distinction decides what can be done about it. A closure the current
// construct maps could be given device storage, so that attaching the capture
// writes into that rather than into the original closure. One that is already
// present cannot: its device address may already have been obtained, so the
// storage of a mapped list item must not change while it is mapped.
//
// So if the captured pointer ends up device-bound here, there is nothing left to
// change on either side, and the capture in the original closure would have to
// receive a device address.
//
// TODO: as in lambda_capture_attach.cpp, lambda captures are attached on a path
// of their own that runs after the deferred attachment processing, so they are
// not covered by it. The fix is for captures to be expressed as attach map
// entries and settle like everything else.

#include <cstdio>
#include <omp.h>

#pragma omp requires unified_shared_memory

int arr[10];

int main() {
  for (int i = 0; i < 10; ++i)
    arr[i] = i + 1;

  int *p = &arr[0];

  auto lambda = [&p]() { return p[0]; };

  // The unified_shared_memory requirement is registered when a device image is
  // loaded, so the program needs a target region for it to take effect.
#pragma omp target
  {
  }

  int dev = omp_get_default_device();

  int *arr_device = (int *)omp_target_alloc(sizeof(int) * 10, dev);
  if (!arr_device) {
    std::printf("omp_target_alloc failed\n");
    return 1;
  }
  if (omp_target_associate_ptr(&arr[0], arr_device, sizeof(int) * 10, 0, dev)) {
    std::printf("omp_target_associate_ptr failed\n");
    return 1;
  }

  // Mapped here, so it is already present on the construct below.
#pragma omp target enter data map(to : lambda)

  // FIXME: the closure's mapping shares storage with the original, so this
  // should report "closure: host-bound". Today no entry records such a mapping,
  // so there is nothing to report; a later change in this series adds one.
  // CHECK: closure: device-bound
  std::printf("closure: %s\n",
              omp_get_mapped_ptr(&lambda, dev) == (void *)&lambda
                  ? "host-bound"
                  : "device-bound");

  void *capture_before = *reinterpret_cast<void **>(&lambda);

#pragma omp target map(to : lambda) map(alloc : p) map(alloc : p[0 : 0])
  {
    // Referring to the closure in the region is what makes the capture a mapped
    // entry that gets attached.
    (void)lambda;
  }

  void *capture_after = *reinterpret_cast<void **>(&lambda);

  // CHECK: capture: intact
  std::printf("capture: %s\n",
              capture_before == capture_after ? "intact" : "overwritten");

  // CHECK: Done!
  std::printf("Done!\n");
  return 0;
}
