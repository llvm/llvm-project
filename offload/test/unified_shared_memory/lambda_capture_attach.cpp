// RUN: %libomptarget-compilexx-run-and-check-generic

// REQUIRES: unified_shared_memory
// UNSUPPORTED: clang-6, clang-7, clang-8, clang-9

// amdgpu runtime crash
// Fails on nvptx with error: an illegal memory access was encountered
// UNSUPPORTED: amdgcn-amd-amdhsa
// UNSUPPORTED: nvptx64-nvidia-cuda
// UNSUPPORTED: nvptx64-nvidia-cuda-LTO
// UNSUPPORTED: intelgpu

// A C++ lambda that captures a pointer by reference, where the pointer's pointee
// has device storage, under unified shared memory.
//
// The capture is a pointer, and the runtime attaches it so that the lambda works
// on the device. Under unified shared memory the closure object itself is the
// original storage, so that attachment assigns a device address to the original
// capture -- the same situation that pointer attachment for a mapped pointer has
// to avoid, and which the host can then observe.
//
// The captured variable has to be mapped as well for this to arise. Without
// that, the runtime finds no mapping for it and leaves the capture alone.
//
// The capture holds the address of the captured pointer, so the closure is itself
// a pointer whose pointee is that variable. If the variable is given device
// storage -- which is what makes the attachment of a pointer to a device-resident
// pointee possible -- then the capture has to hold its device address, and with a
// host-bound closure that write reaches the original closure object.
//
// This is intact today only because nothing gives the captured variable device
// storage. It is checked here so that a later change which does cannot make the
// original closure hold a device address without this test noticing.
//
// TODO: lambda captures are attached on a path of their own, which runs after the
// deferred attachment processing that decides which side of an attachment holds
// device storage, so they are not covered by it. That path exists because
// captures are encoded as PTR_AND_OBJ rather than as attach map entries; the
// right fix is for them to be expressed as attach maps and settle like everything
// else, rather than being worked around here.

#include <cstdio>
#include <omp.h>

#pragma omp requires unified_shared_memory

int arr[10];

int main() {
  for (int i = 0; i < 10; ++i)
    arr[i] = i + 1;

  int *p = &arr[0];

  // The unified_shared_memory requirement is registered when a device image is
  // loaded, so the program needs a target region for it to take effect.
#pragma omp target
  {
  }

  int dev = omp_get_default_device();

  // Give the pointee device storage without involving a map modifier, so that
  // the pointer has something device-resident to be attached to.
  int *arr_device = (int *)omp_target_alloc(sizeof(int) * 10, dev);
  if (!arr_device) {
    std::printf("omp_target_alloc failed\n");
    return 1;
  }
  if (omp_target_associate_ptr(&arr[0], arr_device, sizeof(int) * 10, 0, dev)) {
    std::printf("omp_target_associate_ptr failed\n");
    return 1;
  }

  auto lambda = [&p]() { return p[0]; };

  void *capture_before = *reinterpret_cast<void **>(&lambda);

  // p is mapped alongside the lambda, which is what brings the capture into the
  // attachment.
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
