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
#include "flang-rt/runtime/lock.h"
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

/// Allocate \p sizeInBytes bytes on the current default OpenMP device.
/// The alignment request is not forwarded: omp_target_alloc has no alignment
/// argument and offload device allocators return memory that is aligned well
/// beyond kDefaultArrayAlignment (the CUDA Fortran allocators make the same
/// assumption). Zero-sized requests never reach this function, because
/// Descriptor::Allocate always requests at least one byte.
static void *OpenMPAlloc(std::size_t sizeInBytes,
    [[maybe_unused]] std::size_t alignment,
    [[maybe_unused]] std::int64_t *asyncObject) {
  int device{omp_get_default_device()};
  void *pointer{omp_target_alloc(sizeInBytes, device)};
  if (pointer) {
    allocDeviceMap.insert(pointer, device);
  }
  return pointer;
}

/// Free a pointer previously allocated by OpenMPAlloc on the correct device.
static void OpenMPFree(void *pointer) {
  if (!pointer) {
    return;
  }
  int device{allocDeviceMap.removeAndGet(pointer)};
  if (device == -1) {
    Terminator{__FILE__, __LINE__}.Crash(
        "OpenMPFree: pointer %p was not allocated by OpenMPAlloc", pointer);
  }
  omp_target_free(pointer, device);
}

static Lock registrationLock;
static bool isRegistered{false};

/// Register the OpenMP target allocator on first use. Registration is lazy so
/// that it does not depend on the main program being compiled with
/// -fopenmp-default-allocate=target (or being written in Fortran at all).
static void EnsureRegistered() {
  CriticalSection guard{registrationLock};
  if (!isRegistered) {
    allocatorRegistry.Register(
        kOpenMPTargetAllocatorPos, {&OpenMPAlloc, &OpenMPFree});
    isRegistered = true;
  }
}

extern "C" {
void RTDEF(OpenMPRegisterAllocator)() { EnsureRegistered(); }

void RTDEF(OpenMPAllocatableSetAllocIdx)(Descriptor &descriptor, int pos) {
  if (descriptor.IsAllocatable() && !descriptor.IsAllocated()) {
    if (pos == static_cast<int>(kOpenMPTargetAllocatorPos)) {
      EnsureRegistered();
    }
    descriptor.SetAllocIdx(pos);
  }
}
} // extern "C"

} // namespace Fortran::runtime::omp
