//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
///
/// libgcov API compatibility header for llvm-cov.
///
/// This header provides access to "public" symbols/APIs to ease llvm-cov use
/// with projects needing coverage that can be built in gcc and llvm
/// environments.
///
//===----------------------------------------------------------------------===//

#ifndef PROFILE_GCOV_H
#define PROFILE_GCOV_H

#ifdef __cplusplus
extern "C" {
#endif

// Reset coverage counters.
extern void __gcov_reset(void);

// Dump profile information to the appropriate .gcda files.
extern void __gcov_dump(void);

#ifdef __cplusplus
}
#endif

#endif
