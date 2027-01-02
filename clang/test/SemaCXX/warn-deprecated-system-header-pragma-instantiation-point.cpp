// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -fsyntax-only -Wdeprecated-declarations -verify %t/user.cpp
// RUN: %clang_cc1 -fsyntax-only -Wdeprecated-declarations -DUNRELATED_PRAGMA -verify=sys,user %t/user.cpp
// RUN: %clang_cc1 -fsyntax-only -Wdeprecated-declarations -DNO_PRAGMA -verify=sys,user %t/user.cpp
// RUN: %clang_cc1 -fsyntax-only -Wdeprecated-declarations -DNO_PRAGMA -verify=sys \
// RUN:   --warning-suppression-mappings=%t/mapping.txt %t/user.cpp
// RUN: %clang_cc1 -fsyntax-only -Wdeprecated-declarations -verify \
// RUN:   --warning-suppression-mappings=%t/mapping.txt %t/user.cpp

// A deprecation warning emitted inside a system header is shown when the
// instantiation is requested from user code, but a pragma suppressing it at
// the point of instantiation must silence it (GH219685). Pragmas for other
// groups, no pragma at all, or a suppression mapping for the user file must
// not.

//--- trait.h
#pragma clang system_header

template <class T>
struct TUnderlying {
  using Type = __underlying_type(T); // sys-warning {{'EDoomed' is deprecated}} \
                                     // sys-warning {{'EGone' is deprecated: use EFine}}
};

//--- user.cpp
#include "trait.h"

enum class [[deprecated]] EDoomed { A }; // sys-note {{'EDoomed' has been explicitly marked deprecated here}} \
                                         // user-note {{'EDoomed' has been explicitly marked deprecated here}}
enum class [[deprecated("use EFine")]] EGone { A }; // sys-note {{'EGone' has been explicitly marked deprecated here}} \
                                                    // user-note {{'EGone' has been explicitly marked deprecated here}}

#if defined(UNRELATED_PRAGMA)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-variable"
#endif
#if !defined(UNRELATED_PRAGMA) && !defined(NO_PRAGMA)
// expected-no-diagnostics
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif

using FUnder = TUnderlying<EDoomed>::Type; // user-warning {{'EDoomed' is deprecated}} \
                                           // sys-note {{in instantiation of template class 'TUnderlying<EDoomed>' requested here}}
using FUnder2 = TUnderlying<EGone>::Type; // user-warning {{'EGone' is deprecated: use EFine}} \
                                          // sys-note {{in instantiation of template class 'TUnderlying<EGone>' requested here}}

#if !defined(NO_PRAGMA)
#pragma clang diagnostic pop
#endif

//--- mapping.txt
[deprecated-declarations]
src:*user.cpp
