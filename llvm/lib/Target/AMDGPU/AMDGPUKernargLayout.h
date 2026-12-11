//===-- AMDGPUKernargLayout.h - Kernel argument layout ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUKERNARGLAYOUT_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUKERNARGLAYOUT_H

#include "llvm/IR/Argument.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/Support/Alignment.h"
#include <cstdint>
#include <utility>

namespace llvm::AMDGPU {

inline std::pair<Type *, Align> getKernargTypeAlign(const Argument &Arg,
                                                    const DataLayout &DL) {
  Type *Ty = Arg.getType();
  MaybeAlign ArgAlign;
  if (Arg.hasByRefAttr()) {
    Ty = Arg.getParamByRefType();
    ArgAlign = Arg.getParamAlign();
  }

  if (!ArgAlign)
    ArgAlign = DL.getABITypeAlign(Ty);

  return std::pair(Ty, *ArgAlign);
}

/// Return the aligned start of the slot and advance Cursor past it.
inline uint64_t advanceKernargOffset(uint64_t &Cursor, Type *Ty,
                                     Align Alignment, const DataLayout &DL) {
  uint64_t Offset = alignTo(Cursor, Alignment);
  Cursor = Offset + DL.getTypeAllocSize(Ty);
  return Offset;
}

} // namespace llvm::AMDGPU

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUKERNARGLAYOUT_H
