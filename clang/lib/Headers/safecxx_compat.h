/*===---- safecxx_compat.h - Safe C++ compatibility macros -----------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 *
 * Macros for code that uses Safe C++ (P3390) safe contexts and must also build
 * with compilers that do not implement it. With a Safe C++ compiler they
 * expand to the Safe C++ keywords; elsewhere they expand to nothing.
 *
 * This header has no dependencies, so it can be copied into a project that
 * also builds with GCC, MSVC or an upstream Clang.
 *
 * Usage:
 *
 *   #include <safecxx_compat.h>
 *   #if defined(__SAFE_CXX__)
 *   #feature on safety
 *   #endif
 *
 *   int first(const int *p) SAFECXX_SAFE {
 *     int v = 0;
 *     SAFECXX_UNSAFE { v = *p; }
 *     return v;
 *   }
 *
 * 'unsafe { ... }' does not open a scope, but the plain '{ ... }' it becomes
 * elsewhere does. Code that must build with both should therefore not declare
 * names inside SAFECXX_UNSAFE blocks that are used after them.
 *
 * Under '#feature on safety', calling a non-const member function on an
 * object, or binding a non-const lvalue reference to one, needs 'mut':
 * write SAFECXX_MUT before the expression ('SAFECXX_MUT v.push_back(x)').
 *
 * The #feature line cannot come from a macro; it must be written in each file
 * that uses safe contexts, guarded as above.
 *
 *===-----------------------------------------------------------------------===
 */

#ifndef __SAFECXX_COMPAT_H
#define __SAFECXX_COMPAT_H

#if defined(__SAFE_CXX__)

/* The 'safe' specifier, written after the parameter list and any noexcept. */
#define SAFECXX_SAFE safe

/* The conditional 'safe(B)' specifier. */
#define SAFECXX_SAFE_IF(B) safe(B)

/* 'unsafe' before a block, a condition or a mem-initializer. */
#define SAFECXX_UNSAFE unsafe

/* 'mut' before a cast-expression, entering the mutable context. */
#define SAFECXX_MUT mut

#else

#define SAFECXX_SAFE
#define SAFECXX_SAFE_IF(B)
#define SAFECXX_UNSAFE
#define SAFECXX_MUT

#endif

#endif /* __SAFECXX_COMPAT_H */
