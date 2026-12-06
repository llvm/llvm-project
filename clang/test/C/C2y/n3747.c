// RUN: %clang_cc1 -std=c2y -verify %s

/* WG14 N3747: Clang 24
 * Integer Sets
 *
 * _BitInt(1) is valid in C2y. The type of 0wb is now _BitInt(1), not
 * _BitInt(2). All other bit-precise integer literals are unaffected.
 */
// expected-no-diagnostics

#define TYPE_IS(EXPR, TYPE) _Generic((EXPR), TYPE: 1, default: 0)

_Static_assert(TYPE_IS(0wb, _BitInt(1)), "0wb should have one bit");
_Static_assert(TYPE_IS(1wb, _BitInt(2)), "1wb should have two bits");
_Static_assert(TYPE_IS(0uwb, unsigned _BitInt(1)), "0uwb should have one bit");

_Static_assert((_BitInt(1))0 == 0, "zero should be representable");
_Static_assert((_BitInt(1))-1 == -1, "minus one should be representable");
