//===-- include/flang/Runtime/OpenMP/omp_alloc.h ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_RUNTIME_OMP_ALLOC_H_
#define FORTRAN_RUNTIME_OMP_ALLOC_H_

#include "flang/Runtime/descriptor-consts.h"
#include "flang/Runtime/entry-names.h"

namespace Fortran::runtime::omp {

extern "C" {

/// Register the OpenMP target device allocator with the Fortran runtime's
/// allocator registry at index kOpenMPTargetAllocatorPos.  The allocator uses
/// omp_target_alloc/omp_target_free to place Fortran ALLOCATABLE storage on
/// the current default device.  Registration is idempotent and also happens
/// lazily in OpenMPAllocatableSetAllocIdx, so calling this is optional.
void RTDECL(OpenMPRegisterAllocator)();

/// Set the allocator index on an allocatable descriptor so that subsequent
/// AllocatableAllocate calls route through the corresponding allocator.
/// \p descriptor must be an unallocated ALLOCATABLE; \p pos is the allocator
/// registry slot (kOpenMPTargetAllocatorPos for the OpenMP target allocator,
/// which is registered on first use).  No-op if the descriptor is already
/// allocated or is not allocatable.
void RTDECL(OpenMPAllocatableSetAllocIdx)(Descriptor &descriptor, int pos);
}

} // namespace Fortran::runtime::omp
#endif // FORTRAN_RUNTIME_OMP_ALLOC_H_
