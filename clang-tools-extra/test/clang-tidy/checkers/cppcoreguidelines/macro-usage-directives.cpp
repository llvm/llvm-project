// RUN: %check_clang_tidy -std=c++11-or-later %s cppcoreguidelines-macro-usage %t -- -- -I%S/Inputs/macro-usage

// Macros used by preprocessor directives cannot be replaced by 'constexpr'.
#define USED_IN_IF 1
#if USED_IN_IF
#endif

#define USED_IN_TAKEN_ELIF 1
#if 0
#elif USED_IN_TAKEN_ELIF
#endif

#define USED_IN_SKIPPED_ELIF 1
#if 1
#elif USED_IN_SKIPPED_ELIF
#endif

#define USED_IN_IFDEF 1
#ifdef USED_IN_IFDEF
#endif

#define USED_IN_IFNDEF 1
#ifndef USED_IN_IFNDEF
#endif

#define USED_IN_DEFINED 1
#if defined(USED_IN_DEFINED)
#endif

#define USED_IN_INCLUDE "included.h"
#include USED_IN_INCLUDE

#define USED_FUNCTION(X) ((X) > 1)
#if USED_FUNCTION(2)
#endif

#define USED_INDIRECTLY 1
#define USES_OTHER_MACRO USED_INDIRECTLY
#if USES_OTHER_MACRO
#endif

#define USED_BY_PASTING 1
#define PASTE(X, Y) X##Y
#if PASTE(USED_BY_, PASTING)
#endif

// Using the macro in regular code as well does not make it replaceable.
#define USED_IN_IF_AND_CODE 1
int A = USED_IN_IF_AND_CODE;
#if USED_IN_IF_AND_CODE
#endif

#define ONLY_USED_IN_CODE 1
// CHECK-MESSAGES: [[@LINE-1]]:9: warning: macro 'ONLY_USED_IN_CODE' used to declare a constant; consider using a 'constexpr' constant
#if 1
int B = ONLY_USED_IN_CODE;
#endif

#define UNUSED 1
// CHECK-MESSAGES: [[@LINE-1]]:9: warning: macro 'UNUSED' used to declare a constant; consider using a 'constexpr' constant

// Only the definition that is visible to the directive is ignored.
#define REDEFINED 1
#if REDEFINED
#endif
#undef REDEFINED
#define REDEFINED 2
// CHECK-MESSAGES: [[@LINE-1]]:9: warning: macro 'REDEFINED' used to declare a constant; consider using a 'constexpr' constant
