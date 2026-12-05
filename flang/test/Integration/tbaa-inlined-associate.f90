! The name of an ASSOCIATE construct that follows an inlined call must belong
! to the TBAA tree of the procedure containing the construct, and not to the
! tree of the inlined procedure. Otherwise the store through "x" is a sibling
! of the load of "b" in the inlined "g", and LLVM may reorder them.

! RUN: %flang_fc1 -emit-llvm -O2 -mllvm -inline-all -mllvm -opt-bisect-limit=0 %s -o - 2>/dev/null | FileCheck %s

module m
contains
  subroutine g(b, k, r)
    real :: b(4), r
    integer :: k
    r = r + b(k)
  end subroutine
  subroutine s(a, k, v, r, n)
    real :: a(4), v, r
    integer :: k, n, i
    i = 0
10  continue
    i = i + 1
    call g(a, k, r)
    associate (x => a)
      x(1) = v + i
    end associate
    if (i < n) goto 10
  end subroutine
end module

! "v" and "a" are dummy arguments of "s". "b" and "k" are dummy arguments of the
! inlined "g".
! CHECK-DAG: !{!"dummy arg data/_QMmFgEb", [[CALLEE:![0-9]+]], i64 0}
! CHECK-DAG: !{!"dummy arg data/_QMmFgEk", [[CALLEE]], i64 0}
! CHECK-DAG: !{!"dummy arg data/_QMmFsEv", [[CALLER:![0-9]+]], i64 0}
! CHECK-DAG: !{!"dummy arg data/_QMmFsEa", [[CALLER]], i64 0}
