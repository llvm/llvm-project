//===- ODRCheck.h -----------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_ELF_ODR_CHECK_H
#define LLD_ELF_ODR_CHECK_H

namespace lld::elf {
struct Ctx;

// Merge records after parallel initialization, report conflicts, and retain
// checker tables for relocatable links.
void checkOdrViolations(Ctx &ctx);
} // namespace lld::elf

#endif
