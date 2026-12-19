//===-- unittests/Runtime/OpenMP/Allocator.cpp ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"
#include "flang-rt/runtime/allocator-registry.h"
#include "flang-rt/runtime/descriptor.h"
#include "flang/Runtime/OpenMP/omp_alloc.h"
#include "flang/Runtime/allocatable.h"
#include "flang/Support/Fortran.h"
#include <cstdlib>

using namespace Fortran::runtime;
using namespace Fortran::runtime::omp;
using Fortran::common::TypeCategory;

// Stand-ins for the OpenMP device memory routines used by the allocator, so
// that it can be tested without an OpenMP offload runtime.
namespace {
int defaultDevice{0};
bool failNextAllocation{false};
int allocationCount{0};
int freeCount{0};
int lastAllocationDevice{-1};
int lastFreeDevice{-1};
void *lastFreePointer{nullptr};
} // namespace

extern "C" {
int omp_get_default_device(void) { return defaultDevice; }

void *omp_target_alloc(std::size_t size, int device) {
  ++allocationCount;
  lastAllocationDevice = device;
  if (failNextAllocation) {
    failNextAllocation = false;
    return nullptr;
  }
  return std::malloc(size);
}

void omp_target_free(void *pointer, int device) {
  ++freeCount;
  lastFreeDevice = device;
  lastFreePointer = pointer;
  std::free(pointer);
}
} // extern "C"

static OwningPtr<Descriptor> createAllocatable(
    TypeCategory tc, int kind, int rank = 1) {
  return Descriptor::Create(TypeCode{tc, kind}, kind, nullptr, rank, nullptr,
      CFI_attribute_allocatable);
}

TEST(OpenMPAllocatorTest, AllocateOnDefaultDevice) {
  // REAL(4), ALLOCATABLE :: a(:)
  auto a{createAllocatable(TypeCategory::Real, 4)};
  RTNAME(OpenMPAllocatableSetAllocIdx)(*a, kOpenMPTargetAllocatorPos);
  EXPECT_EQ((int)kOpenMPTargetAllocatorPos, a->GetAllocIdx());

  defaultDevice = 1;
  int allocations{allocationCount};
  int frees{freeCount};
  RTNAME(AllocatableSetBounds)(*a, 0, 1, 10);
  RTNAME(AllocatableAllocate)
  (*a, /*asyncObject=*/nullptr, /*hasStat=*/false, /*errMsg=*/nullptr, __FILE__,
      __LINE__);
  EXPECT_TRUE(a->IsAllocated());
  EXPECT_EQ(allocationCount, allocations + 1);
  EXPECT_EQ(lastAllocationDevice, 1);

  // Deallocation must use the device the storage was allocated on, even if
  // the default device has changed in the meantime.
  defaultDevice = 2;
  void *pointer{a->raw().base_addr};
  RTNAME(AllocatableDeallocate)
  (*a, /*hasStat=*/false, /*errMsg=*/nullptr, __FILE__, __LINE__);
  EXPECT_FALSE(a->IsAllocated());
  EXPECT_EQ(freeCount, frees + 1);
  EXPECT_EQ(lastFreeDevice, 1);
  EXPECT_EQ(lastFreePointer, pointer);
  defaultDevice = 0;
}

TEST(OpenMPAllocatorTest, ZeroSizedAllocation) {
  // INTEGER(4), ALLOCATABLE :: a(:); ALLOCATE(a(1:0))
  auto a{createAllocatable(TypeCategory::Integer, 4)};
  RTNAME(OpenMPAllocatableSetAllocIdx)(*a, kOpenMPTargetAllocatorPos);
  RTNAME(AllocatableSetBounds)(*a, 0, 1, 0);
  RTNAME(AllocatableAllocate)
  (*a, /*asyncObject=*/nullptr, /*hasStat=*/false, /*errMsg=*/nullptr, __FILE__,
      __LINE__);
  EXPECT_TRUE(a->IsAllocated());
  RTNAME(AllocatableDeallocate)
  (*a, /*hasStat=*/false, /*errMsg=*/nullptr, __FILE__, __LINE__);
  EXPECT_FALSE(a->IsAllocated());
}

TEST(OpenMPAllocatorTest, AllocationFailure) {
  auto a{createAllocatable(TypeCategory::Real, 8)};
  RTNAME(OpenMPAllocatableSetAllocIdx)(*a, kOpenMPTargetAllocatorPos);
  RTNAME(AllocatableSetBounds)(*a, 0, 1, 10);
  failNextAllocation = true;
  int stat{RTNAME(AllocatableAllocate)(*a, /*asyncObject=*/nullptr,
      /*hasStat=*/true, /*errMsg=*/nullptr, __FILE__, __LINE__)};
  EXPECT_NE(stat, 0);
  EXPECT_FALSE(a->IsAllocated());
}

TEST(OpenMPAllocatorTest, SetAllocIdxIgnoresAllocatedDescriptor) {
  auto a{createAllocatable(TypeCategory::Real, 8)};
  RTNAME(AllocatableSetBounds)(*a, 0, 1, 4);
  RTNAME(AllocatableAllocate)
  (*a, /*asyncObject=*/nullptr, /*hasStat=*/false, /*errMsg=*/nullptr, __FILE__,
      __LINE__);
  RTNAME(OpenMPAllocatableSetAllocIdx)(*a, kOpenMPTargetAllocatorPos);
  EXPECT_EQ((int)kDefaultAllocator, a->GetAllocIdx());
  RTNAME(AllocatableDeallocate)
  (*a, /*hasStat=*/false, /*errMsg=*/nullptr, __FILE__, __LINE__);
}

TEST(OpenMPAllocatorTest, SetAllocIdxIgnoresPointer) {
  auto p{Descriptor::Create(TypeCode{TypeCategory::Real, 4}, 4, nullptr, 1,
      nullptr, CFI_attribute_pointer)};
  RTNAME(OpenMPAllocatableSetAllocIdx)(*p, kOpenMPTargetAllocatorPos);
  EXPECT_EQ((int)kDefaultAllocator, p->GetAllocIdx());
}
