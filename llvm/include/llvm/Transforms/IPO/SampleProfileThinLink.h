//===- SampleProfileThinLink.h - Sample profile in thin link ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Use the sample profile in the ThinLTO thin link to mark the critical call
/// edges of the functions inlined into top-level functions in the profile from
/// their inline contexts there.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TRANSFORMS_IPO_SAMPLEPROFILETHINLINK_H
#define LLVM_TRANSFORMS_IPO_SAMPLEPROFILETHINLINK_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"

namespace llvm {

class ModuleSummaryIndex;

/// In the combined summary \p Index, mark the critical call edges of the
/// functions inlined into top-level functions in the sample profile
/// \p ProfileFile from their inline contexts there.
///
/// ThinLTO pre-link records in the summary of each function the GUID of its
/// profile name and the top-level functions (roots) whose profiles have it
/// inlined. For each root R, walk the inline frames of R's profile down the
/// call graph of \p Index, matching each frame to a call edge of its caller.
/// At the first function F on the chain that recorded R as a root, apply R's
/// profile context of F:
/// - The functions inlined into F in that context become the critical edges of
///   F, in place of the ones from F's own top-level profile, which are demoted
///   to hot.
/// - The edge from R to F becomes critical, so R's module imports F.
/// Several roots for the same function are combined. If more than one root's
/// context matches F, F's critical edges are the union of what's inlined in
/// each.
///
/// This has to run before the liveness of the index is computed, so that the
/// new edges keep their callees alive.
LLVM_ABI Error applySampleProfileInlineContexts(ModuleSummaryIndex &Index,
                                                StringRef ProfileFile,
                                                StringRef RemappingFile);

} // namespace llvm

#endif // LLVM_TRANSFORMS_IPO_SAMPLEPROFILETHINLINK_H
