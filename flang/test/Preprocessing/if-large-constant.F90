! Integer constants in #if up to 2**64 - 1 are accepted and wrap, as they do
! in gfortran. They must not crash the preprocessor.
! RUN: %flang -E %s 2>&1 | FileCheck %s
! CHECK: accepted_large
! CHECK: accepted_max
! CHECK: dec_wraps
! CHECK: hex_wraps
! CHECK: two63_wraps
! CHECK-NOT: rejected

#if 9999999999999999999
accepted_large
#endif

#if 18446744073709551615
accepted_max
#endif

#if 18446744073709551615 == -1
dec_wraps
#endif

#if 0xFFFFFFFFFFFFFFFF == -1
hex_wraps
#endif

#if 9223372036854775808 == ~9223372036854775807
two63_wraps
#endif

#if 0 && 18446744073709551615
rejected
#endif
end
