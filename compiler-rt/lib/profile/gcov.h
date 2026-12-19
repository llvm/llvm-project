/*===- gcov.h- Header providing gcov compatibility in llvm-cov ------------===*\
|*
|* Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
|* See https://llvm.org/LICENSE.txt for license information.
|* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
|*
\*===----------------------------------------------------------------------===*/

#ifndef PROFILE_GCOV_H
#define PROFILE_GCOV_H

extern "C" {

/* Reset coverage counters. */
extern void __gcov_reset(void);

/* Dump profile information to the appropriate .gcda files. */
extern void __gcov_dump(void);
}

#endif
