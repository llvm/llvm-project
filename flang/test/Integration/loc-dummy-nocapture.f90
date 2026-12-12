! A procedure that observes the address of a dummy argument with the LOC
! extension must not be given llvm.nocapture for it. Otherwise MemCpyOpt may
! pass a read-only constant in place of an actual argument that was initialized
! from it, and the address the procedure observes is no longer that of the
! actual argument.
!
! RUN: %flang_fc1 -emit-llvm -O1 %s -o - | FileCheck %s
! RUN: %flang_fc1 -emit-llvm -O2 %s -o - | FileCheck %s

subroutine caller(ok)
  integer, target :: arr(8)
  logical :: ok
  arr = [1, 2, 3, 4, 5, 6, 7, 8]
  !dir$ noinline
  call check(arr)
contains
  subroutine check(a)
    integer :: a(8)
    ok = sum(a) == 36 .and. loc(a) == loc(arr)
  end subroutine
end subroutine

! CHECK-LABEL: define void @caller_(
! CHECK:         %[[ARR:.*]] = alloca [8 x i32]
! CHECK:         call {{.*}}void @_QFcallerPcheck(ptr {{.*}}%[[ARR]],
! CHECK-LABEL: define internal {{.*}}void @_QFcallerPcheck(
! CHECK-NOT:     captures(none)
! CHECK-SAME:    %{{.*}},
