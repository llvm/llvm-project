! Integer constants in #if up to 2**64 - 1 are accepted and wrap, as they do
! in gfortran. They must not crash the preprocessor.
! RUN: %flang -E %s 2>&1 | FileCheck %s
! CHECK: accepted_large
! CHECK: accepted_max
! CHECK-NOT: rejected

#if 9999999999999999999
accepted_large
#endif

#if 18446744073709551615
accepted_max
#endif

#if 0 && 18446744073709551615
rejected
#endif
end
