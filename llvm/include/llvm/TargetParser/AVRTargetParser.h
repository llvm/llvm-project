//===-- AVRTargetParser - Parser for AVR target features ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements a target parser to recognise AVR hardware features.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_TARGETPARSER_AVRTARGETPARSER_H
#define LLVM_TARGETPARSER_AVRTARGETPARSER_H

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <optional>
#include <string>

namespace llvm {
namespace AVR {

LLVM_ABI Expected<std::string> getFeatureSetFromEFlag(const unsigned EFlag);

/// Returns the features the AVR device or device family \p CPU has, including
/// the ones implied by its family, or std::nullopt if \p CPU is unknown.
LLVM_ABI std::optional<StringMap<bool>> getCPUFeatures(StringRef CPU);

} // namespace AVR
} // namespace llvm
#endif
