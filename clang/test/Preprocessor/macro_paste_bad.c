// RUN: %clang_cc1 -Eonly -verify -pedantic %s
// RUN: %clang_cc1 -Eonly -verify -pedantic -x c++ -std=c++98 %s
// RUN: %clang_cc1 -Eonly -verify -pedantic -x c++ -std=c++23 %s
// pasting ""x"" and ""+"" does not give a valid preprocessing token
#define XYZ  x ## + 
XYZ   // expected-error {{pasting formed 'x+', an invalid preprocessing token}}
#define XXYZ  . ## test
XXYZ   // expected-error {{pasting formed '.test', an invalid preprocessing token}}

// GCC PR 20077

#define a   a ## ## // expected-error {{'##' cannot appear at end of macro expansion}}
#define b() b ## ## // expected-error {{'##' cannot appear at end of macro expansion}}
#define c   c ##    // expected-error {{'##' cannot appear at end of macro expansion}}
#define d() d ##    // expected-error {{'##' cannot appear at end of macro expansion}}


#define e   ## ## e // expected-error {{'##' cannot appear at start of macro expansion}}
#define f() ## ## f // expected-error {{'##' cannot appear at start of macro expansion}}
#define g   ## g    // expected-error {{'##' cannot appear at start of macro expansion}}
#define h() ## h    // expected-error {{'##' cannot appear at start of macro expansion}}
#define i   ##      // expected-error {{'##' cannot appear at start of macro expansion}}
#define j() ##      // expected-error {{'##' cannot appear at start of macro expansion}}

// Invalid token pasting.
// PR3918

// When pasting creates poisoned identifiers, we error.
#pragma GCC poison BLARG
BLARG  // expected-error {{attempt to use a poisoned identifier}}
#define XX BL ## ARG
XX     // expected-error {{attempt to use a poisoned identifier}}

#define VA __VA_ ## ARGS__
int VA;   // expected-warning {{__VA_ARGS__ can only appear in the expansion of a C99 variadic macro}}

#define LOG_ON_ERROR(x) x ## #y; // expected-error {{'#' is not followed by a macro parameter}}
LOG_ON_ERROR(0);

#define PR21379A(x) printf ##x // expected-note {{macro 'PR21379A' defined here}}
PR21379A(0 {, }) // expected-error {{too many arguments provided to function-like macro invocation}}
                 // expected-note@-1 {{parentheses are required around macro argument containing braced initializer list}}

#define PR21379B(x) printf #x // expected-note {{macro 'PR21379B' defined here}}
PR21379B(0 {, }) // expected-error {{too many arguments provided to function-like macro invocation}}
                 // expected-note@-1 {{parentheses are required around macro argument containing braced initializer list}}

// GH132535
#define GH132535_UCN \ ## Udeadbeef
GH132535_UCN // expected-error {{pasting formed '\Udeadbeef', an invalid preprocessing token}}

#if defined(__cplusplus) && __cplusplus >= 201103L
#define GH132535_RAW_LONG R ## "averylongdelimiter()averylongdelimiter"
GH132535_RAW_LONG // expected-error {{pasting formed 'R"averylongdelimiter()averylongdelimiter"', an invalid preprocessing token}}

#define GH132535_RAW_CHAR R ## "aわ()aわ"
GH132535_RAW_CHAR // expected-error {{pasting formed 'R"aわ()aわ"', an invalid preprocessing token}}

#define GH132535_RAW_UNTERM R ## "a()b"
GH132535_RAW_UNTERM // expected-error {{pasting formed 'R"a()b"', an invalid preprocessing token}}

#define GH132535_RAW_OK R ## "delimiter()delimiter"
GH132535_RAW_OK

#define GH132535_UDL_WCHAR L'b' ## ud_suffix
GH132535_UDL_WCHAR
#define GH132535_UDL_CHAR 'b' ## ud_suffix
GH132535_UDL_CHAR
#define GH132535_UDL_STR "a" ## ud_suffix
GH132535_UDL_STR
#define GH132535_UDL_RAW R"(a)" ## ud_suffix
GH132535_UDL_RAW
#define GH132535_UDL_BAD L'b' ## 123
GH132535_UDL_BAD // expected-error {{pasting formed 'L'b'123', an invalid preprocessing token}}
#else
#define GH132535_UDL_WCHAR L'b' ## ud_suffix
GH132535_UDL_WCHAR // expected-error {{pasting formed 'L'b'ud_suffix', an invalid preprocessing token}}
#endif
