//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file is a part of BorrowSanitizer (BorSan), a detector of Rust aliasing
/// violations under Tree Borrows.
///
/// BorrowSanitizer tracks two-word pointer provenance (a borrow tag and an
/// allocation metadata pointer) through shadow memory, TLS parameter arrays,
/// and a per-thread shadow stack, emitting runtime checks on memory accesses
/// and lowering `llvm.borsan.retag.{reg,mem}` intrinsics.
///
/// More details: https://borrowsanitizer.com/
///
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Instrumentation/BorrowSanitizer.h"

using namespace llvm;

#define DEBUG_TYPE "borsan"

PreservedAnalyses BorrowSanitizerPass::run(Module &M,
                                           ModuleAnalysisManager &MAM) {
  return PreservedAnalyses::all();
}
