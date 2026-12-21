//===--- SanitizerMetadata.cpp - Ignored entities for sanitizers ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Emits sanitizer metadata on CIR globals. Mirrors
// clang/lib/CodeGen/SanitizerMetadata.cpp, but only
// disableSanitizerForGlobal is implemented. reportGlobal, no_sanitize
// attributes, the no-sanitize list, memtag and dynamic init are NYI.
//
//===----------------------------------------------------------------------===//

#include "CIRGenModule.h"

using namespace clang;
using namespace clang::CIRGen;

void CIRGenModule::disableSanitizerForGlobal(cir::GlobalOp gv) {
  const SanitizerSet &sanitize = getLangOpts().Sanitize;
  bool noAddress =
      sanitize.hasOneOf(SanitizerKind::Address | SanitizerKind::KernelAddress);
  bool noHWAddress = sanitize.has(SanitizerKind::HWAddress);
  if (noAddress || noHWAddress)
    gv.setSanitizerMetadataAttr(cir::SanitizerMetadataAttr::get(
        &getMLIRContext(), noAddress, noHWAddress));
}
