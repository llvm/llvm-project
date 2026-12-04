//===-- lib/openmp/omp_alloc.cpp --------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Runtime/OpenMP/omp_alloc.h"
#include "flang-rt/runtime/allocator-registry.h"
#include "flang-rt/runtime/descriptor.h"
#include "flang-rt/runtime/terminator.h"
#include "flang/Runtime/OpenMP/omp_util.h"

namespace Fortran::runtime::omp {

// Declare OpenMP memory management routines to avoid importing
// definitions via "omp.h" (and thus create a dependency to the
// OpenMP runtime library code).
extern "C" int omp_get_default_device(void);
extern "C" void *omp_target_alloc(std::size_t, int);
extern "C" void omp_target_free(void *, int);

// Track which device each pointer was allocated on so that
// OpenMPFree can pass the correct device ID to omp_target_free,
// even if omp_set_default_device() was called between ALLOCATE
// and DEALLOCATE.
static PointerDeviceMap allocDeviceMap;

/// Allocate \p AllocationSize bytes on the current default OpenMP device.
static void *OpenMPAlloc(
    std::size_t AllocationSize, std::size_t, std::int64_t *) {
  int device{omp_get_default_device()};
  void *pointer{omp_target_alloc(AllocationSize, device)};
  if (pointer) {
    allocDeviceMap.insert(pointer, device);
  }
  return pointer;
}

/// Free a pointer previously allocated by OpenMPAlloc on the correct device.
static void OpenMPFree(void *pointer) {
  int device{allocDeviceMap.removeAndGet(pointer)};
  if (device == -1) {
    Terminator{__FILE__, __LINE__}.Crash(
        "OpenMPFree: pointer %p was not allocated by OpenMPAlloc", pointer);
  }
  omp_target_free(pointer, device);
}

extern "C" {
void RTDEF(OpenMPRegisterAllocator)() {
  allocatorRegistry.Register(
      kOpenMPTargetAllocatorPos, {&OpenMPAlloc, &OpenMPFree});
}

void RTDEF(OpenMPAllocatableSetAllocIdx)(Descriptor &descriptor, int pos) {
  if (descriptor.IsAllocatable() && !descriptor.IsAllocated()) {
    descriptor.SetAllocIdx(pos);
  }
}
} // extern "C"

} // namespace Fortran::runtime::omp
