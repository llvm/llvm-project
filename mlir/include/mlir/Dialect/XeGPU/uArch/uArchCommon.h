//===- uArchCommon.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file
// Common functionality related to uArch instances.
//
//
//===----------------------------------------------------------------------===//
#ifndef MLIR_DIALECT_XEGPU_UARCH_UARCHCOMMON_H
#define MLIR_DIALECT_XEGPU_UARCH_UARCHCOMMON_H

#include "mlir/Dialect/XeGPU/uArch/uArchBase.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>

namespace llvm::IntelGPU {
enum GPUKind : uint8_t;
} // namespace llvm::IntelGPU

namespace mlir {
namespace xegpu {
namespace uArch {
/// Returns the uArch capability groups of a parsed product, or nullptr for
/// unsupported products.
const uArch *getUArch(llvm::IntelGPU::GPUKind kind);

/// Returns the uArch of an `ocloc -device` product name (e.g. "pvc", "bmg",
/// "bmg-g21", "ptl-h", "cri"), or nullptr for unsupported targets. Matching is
/// case-insensitive and accepts '-' or '_' separators. Aliases resolve to the
/// canonical product, e.g. "nvl-h" to "nvl-u".
const uArch *getUArch(llvm::StringRef chipName);

/// Returns the uArch of a packed GPU IP version, or nullptr for unsupported
/// devices.
const uArch *getUArch(uint32_t ipVersion);
} // namespace uArch
} // namespace xegpu
} // namespace mlir

#endif // MLIR_DIALECT_XEGPU_UARCH_UARCHCOMMON_H
