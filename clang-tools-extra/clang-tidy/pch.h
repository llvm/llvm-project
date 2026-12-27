//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// Precompiled header for clangTidy, reused by the check modules.
///
/// Every check includes ClangTidyCheck.h. Do not add headers that only some
/// checks need, as this would hide missing includes.
///
//===----------------------------------------------------------------------===//

#include "ClangTidyCheck.h"
#include "llvm/Support/pch.h"
