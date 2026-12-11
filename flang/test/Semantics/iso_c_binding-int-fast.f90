! The kinds of C_INT_FAST16_T and C_INT_FAST32_T match the C library's
! int_fast16_t and int_fast32_t, which are long on 64-bit glibc. Flang-RT
! determines them using the C library it was built against.
! REQUIRES: target=x86_64-{{.*}}-linux-gnu
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -fdebug-unparse %s 2>&1 | FileCheck %s

! CHECK-NOT: error
use iso_c_binding

! CHECK: if16 = 8_4
integer, parameter :: if16 = c_int_fast16_t
! CHECK: if32 = 8_4
integer, parameter :: if32 = c_int_fast32_t
! CHECK: uf16 = 8_4
integer, parameter :: uf16 = c_uint_fast16_t
! CHECK: uf32 = 8_4
integer, parameter :: uf32 = c_uint_fast32_t
end
