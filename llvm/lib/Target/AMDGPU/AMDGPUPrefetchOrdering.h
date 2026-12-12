//===- AMDGPUPrefetchOrdering.h - Order prefetches and loads ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUPREFETCHORDERING_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUPREFETCHORDERING_H

#include "llvm/CodeGen/ScheduleDAGMutation.h"
#include <memory>

namespace llvm {

/// Keeps prefetches in program order with respect to loads. Add it before the
/// clustering and IGroupLP mutations, so that their edges cannot break the
/// order.
std::unique_ptr<ScheduleDAGMutation> createAMDGPUPrefetchOrderingDAGMutation();

} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUPREFETCHORDERING_H
