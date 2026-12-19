// RUN: %clang_cc1 -verify -std=c2y -Wall -pedantic %s

/* WG14 N3881: Clang 24
 * Type Compatibility: Ghosts, Readability, and A Missing Rule for Atomic
 *
 * A qualified or atomic type is incompatible with its unqualified, non-atomic
 * version. Two atomic types are compatible if and only if their non-atomic
 * types are.
 */

// A _Generic type operand keeps qualifiers, so this tests compatibility.
#define COMPAT(A, B) _Generic(A, B : 1, default : 0)

enum E : int { Zero }; // Compatible with int.

// 6.7.4.1p11: qualified versus unqualified.
static_assert(COMPAT(const int, const int));
static_assert(COMPAT(const volatile int, volatile const int));
static_assert(COMPAT(const enum E, const int));
static_assert(!COMPAT(const int, int));
static_assert(!COMPAT(volatile int, int));
static_assert(!COMPAT(int *restrict, int *));
static_assert(!COMPAT(const int, volatile int));

// 6.7.4.1p11: atomic versus non-atomic.
static_assert(!COMPAT(_Atomic int, int));
static_assert(!COMPAT(_Atomic(int *), int *));
static_assert(COMPAT(const _Atomic int, _Atomic const int));
static_assert(!COMPAT(const _Atomic int, const int));

// 6.7.3.5p4': atomic types are compatible if their non-atomic types are.
static_assert(COMPAT(_Atomic int, _Atomic int));
static_assert(COMPAT(_Atomic(enum E), _Atomic int));
static_assert(COMPAT(_Atomic(int (*)[]), _Atomic(int (*)[3])));
static_assert(!COMPAT(_Atomic int, _Atomic long));
static_assert(!COMPAT(_Atomic(int (*)[2]), _Atomic(int (*)[3])));

// 6.7.7.2p2: pointers are compatible if their referenced types are.
static_assert(COMPAT(int *, enum E *));
static_assert(COMPAT(int (*)[], int (*)[3]));
static_assert(!COMPAT(int *, long *));
static_assert(!COMPAT(int *, const int *));
static_assert(!COMPAT(int *, _Atomic int *));

// Redeclarations require compatible types.
extern _Atomic int a;
extern _Atomic(enum E) a;

extern int b;         // expected-note {{previous declaration is here}}
extern _Atomic int b; // expected-error {{with a different type}}

extern _Atomic int c;  // expected-note {{previous declaration is here}}
extern _Atomic long c; // expected-error {{with a different type}}
