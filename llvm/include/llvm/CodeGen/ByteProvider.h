//===-- include/llvm/CodeGen/ByteProvider.h - Map bytes ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file
// This file implements ByteProvider. The purpose of ByteProvider is to provide
// a map between a byte of a target node and the source that provides it.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_BYTEPROVIDER_H
#define LLVM_CODEGEN_BYTEPROVIDER_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/DataTypes.h"
#include <optional>
#include <type_traits>

namespace llvm {

/// Represents known origin of an individual byte in combine pattern. The
/// value of the byte is either constant zero, or comes from memory /
/// some other productive instruction (e.g. arithmetic instructions).
/// Bit manipulation instructions like shifts are not ByteProviders, rather
/// are used to extract Bytes.
template <typename ISelOp> class ByteProvider {
private:
  ByteProvider(std::optional<ISelOp> Src, int64_t DestOffset, int64_t SrcOffset)
      : Src(Src), DestOffset(DestOffset), SrcOffset(SrcOffset) {}

  // TODO -- use constraint in c++20
  // Does this type correspond with an operation in selection DAG
  // Only allow classes with member function getOpcode
  template <typename U>
  using check_has_getOpcode =
      decltype(std::declval<std::remove_pointer_t<U> &>().getOpcode());

  template <typename U>
  static constexpr bool has_getOpcode =
      is_detected<check_has_getOpcode, U>::value;

public:
  // For constant zero providers Src is set to nullopt. For actual providers
  // Src represents the node which originally produced the relevant bits.
  std::optional<ISelOp> Src = std::nullopt;
  int64_t DestOffset = 0; // Load byte in DAGCombiner, unused in AMDGPU.
  int64_t SrcOffset = 0;  // Vector lane in DAGCombiner, byte in Src in AMDGPU.

  ByteProvider() = default;

  static ByteProvider getSrc(std::optional<ISelOp> Val, int64_t ByteOffset,
                             int64_t VectorOffset) {
    static_assert(has_getOpcode<ISelOp>,
                  "ByteProviders must contain an operation in selection DAG.");
    return ByteProvider(Val, ByteOffset, VectorOffset);
  }

  static ByteProvider getConstantZero() {
    return ByteProvider<ISelOp>(std::nullopt, 0, 0);
  }
  bool isConstantZero() const { return !Src; }

  bool hasSrc() const { return Src.has_value(); }

  bool hasSameSrc(const ByteProvider &Other) const { return Other.Src == Src; }

  bool operator==(const ByteProvider &Other) const {
    return Other.Src == Src && Other.DestOffset == DestOffset &&
           Other.SrcOffset == SrcOffset;
  }
};

/// In a well formed or, one of the two byte providers is constant zero.
template <typename ISelOp>
std::optional<ByteProvider<ISelOp>>
selectOrByteProvider(const std::optional<ByteProvider<ISelOp>> &LHS,
                     const std::optional<ByteProvider<ISelOp>> &RHS) {
  if (!LHS || !RHS)
    return std::nullopt;
  if (LHS->isConstantZero())
    return RHS;
  if (RHS->isConstantZero())
    return LHS;
  return std::nullopt;
}

enum class NarrowByteAction { Unknown, ConstantZero, FromNarrow };

/// FromNarrow keeps \p Index. \p NarrowBitWidth is not always the operand
/// width, sign_extend_inreg takes it from the VTSDNode.
inline NarrowByteAction
classifyNarrowByte(unsigned Index, unsigned NarrowBitWidth, bool ZeroFills) {
  if (NarrowBitWidth % 8 != 0)
    return NarrowByteAction::Unknown;
  if (Index < NarrowBitWidth / 8)
    return NarrowByteAction::FromNarrow;
  return ZeroFills ? NarrowByteAction::ConstantZero : NarrowByteAction::Unknown;
}

} // end namespace llvm

#endif // LLVM_CODEGEN_BYTEPROVIDER_H
