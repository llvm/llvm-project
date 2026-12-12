//===- ODRWhitelist.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_ELF_ODR_WHITELIST_H
#define LLD_ELF_ODR_WHITELIST_H

#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBufferRef.h"

namespace lld::elf {
llvm::Error parseOdrWhitelist(llvm::MemoryBufferRef buffer,
                              llvm::StringSet<> &whitelist);
} // namespace lld::elf

#endif
