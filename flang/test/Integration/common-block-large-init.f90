! Verify that a large COMMON block array initialized on only a few elements by a
! DATA statement lowers to a compact constant global instead of an enormous
! `insertvalue` chain (which is pathologically slow to generate, see
! https://github.com/llvm/llvm-project/issues/209393).

! RUN: %flang_fc1 -emit-llvm %s -o - | FileCheck %s
! RUN: %flang_fc1 -emit-fir %s -o - | FileCheck %s --check-prefix=FIR

block data large_init
  integer i(55000)
  common /b/ i
  data (i(j), j = 1, 2) / 7, 77 /
end block data large_init

! CHECK: @b_ = {{.*}}global { [55000 x i32] } { [55000 x i32] [i32 7, i32 77, i32 0
! CHECK-NOT: insertvalue

! A trailing uninitialized scalar in the same COMMON block (zero-initialized by
! the fir.zero_bits root) must not defeat the fold.
block data large_scalar_init
  integer m(55000), k
  common /c/ m, k
  data (m(j), j = 1, 2) / 7, 77 /
end block data large_scalar_init

! CHECK: @c_ = {{.*}}global { [55000 x i32], [4 x i8] } { [55000 x i32] [i32 7, i32 77, i32 0{{.*}}, [4 x i8] zeroinitializer }
! CHECK-NOT: insertvalue

! Separated DATA initializers leave zero runs both between and after them.
block data separated_init
  integer, parameter :: n = 8
  integer a(n+2)
  common /two_zero_runs/ a
  data a(1)/7/, a(n)/9/
end block data separated_init

! FIR-LABEL: fir.global @two_zero_runs_
! FIR: fir.insert_on_range {{.*}} from (1) to (6)
! FIR: fir.insert_on_range {{.*}} from (8) to (9)

! CHECK: @two_zero_runs_ = {{.*}}global { [10 x i32] } { [10 x i32] [i32 7, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 9, i32 0, i32 0] }
! CHECK-NOT: insertvalue
