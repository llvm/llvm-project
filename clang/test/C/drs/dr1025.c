/* RUN: %clang_cc1 -std=c89 -fsyntax-only -verify -ffreestanding -Wno-c23-extensions %s
   RUN: %clang_cc1 -std=c99 -fsyntax-only -verify -ffreestanding -Wno-c23-extensions %s
   RUN: %clang_cc1 -std=c11 -fsyntax-only -verify -ffreestanding -Wno-c23-extensions %s
   RUN: %clang_cc1 -std=c17 -fsyntax-only -verify -ffreestanding -Wno-c23-extensions %s
   RUN: %clang_cc1 -std=c23 -fsyntax-only -verify -ffreestanding %s
   RUN: %clang_cc1 -std=c2y -fsyntax-only -verify -ffreestanding %s
 */

/* expected-no-diagnostics */

/* WG14 DR1025: yes
 * Variably modified standard library types
 *
 * This issue ensures that types defined by Clause 7, Annex H, and Annex K in
 * the C standard are not variably-modified types nor are they directly
 * qualified ('const int *' is acceptable but 'int * const' is not). This tests
 * standard types Clang provides the definition for and it relies on the fact
 * that objects of variably-modified type are not allowed to be defined at file
 * scope. We only test headers that are vended by the compiler and only in
 * freestanding mode; the standard library is responsible for testing their own
 * interfaces.
 */
#define IS_UNQUALIFIED(Type) _Generic(__typeof__(Type), \
                                      __typeof_unqual__(Type) : 1, \
                                      default : 0)
#define CAT_IMPL(X, Y) X ## Y
#define CAT(X, Y) CAT_IMPL(X, Y)
#define NAME(Name) CAT(Name, __COUNTER__)

/* This static aserts the type is not qualified and defines a file scope
 * variable of the given type.
 */
#define IS_VALID(Type) _Static_assert(IS_UNQUALIFIED(Type)); Type NAME(Type);

#include <stdint.h>
IS_VALID(int8_t)
IS_VALID(uint8_t)
IS_VALID(int16_t)
IS_VALID(uint16_t)
IS_VALID(int32_t)
IS_VALID(uint32_t)
IS_VALID(int64_t)
IS_VALID(uint64_t)

IS_VALID(int_least8_t)
IS_VALID(uint_least8_t)
IS_VALID(int_least16_t)
IS_VALID(uint_least16_t)
IS_VALID(int_least32_t)
IS_VALID(uint_least32_t)
IS_VALID(int_least64_t)
IS_VALID(uint_least64_t)

IS_VALID(int_fast8_t)
IS_VALID(uint_fast8_t)
IS_VALID(int_fast16_t)
IS_VALID(uint_fast16_t)
IS_VALID(int_fast32_t)
IS_VALID(uint_fast32_t)
IS_VALID(int_fast64_t)
IS_VALID(uint_fast64_t)

IS_VALID(intptr_t)
IS_VALID(uintptr_t)

IS_VALID(intmax_t)
IS_VALID(uintmax_t)

#include <stdarg.h>
IS_VALID(va_list)

#include <stddef.h>
IS_VALID(ptrdiff_t)
IS_VALID(size_t)
#if __STDC_VERSION >= 201112L
  IS_VALID(max_align_t)
#endif
IS_VALID(wchar_t)
#if __STDC_VERSION__ >= 202311L
  IS_VALID(nullptr_t)
#endif
