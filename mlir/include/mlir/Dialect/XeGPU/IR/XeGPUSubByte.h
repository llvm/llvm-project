//===- XeGPUSubByte.h - Sub-byte element type rules for XeGPU ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_XEGPU_IR_XEGPUSUBBYTE_H
#define MLIR_DIALECT_XEGPU_IR_XEGPUSUBBYTE_H

#include "mlir/Dialect/XeGPU/IR/XeGPU.h"

#include <optional>
#include <string>

namespace mlir {
namespace xegpu {
/// Sub-byte element types (e.g. i4, f4E2M1FN) are allowed only for contiguous
/// access that covers a whole number of bytes. Returns why `layout` breaks
/// that, or std::nullopt. `contiguousDim` is the data dimension that is
/// contiguous in memory. On every other dimension lane_data must be 1. On
/// `contiguousDim`, sg_data, inst_data and lane_data must cover a whole number
/// of bytes; lane_data only when lanes split that dimension.
std::optional<std::string> getSubByteLayoutError(Type elemTy,
                                                 DistributeLayoutAttr layout,
                                                 int64_t contiguousDim);
} // namespace xegpu
} // namespace mlir

#endif // MLIR_DIALECT_XEGPU_IR_XEGPUSUBBYTE_H
