! RUN: %flang_fc1 -fopenacc -fdebug-unparse %s | FileCheck %s --check-prefix=UNPARSE
! RUN: %flang_fc1 -fopenacc -fdebug-dump-parse-tree %s | FileCheck %s --check-prefix=TREE

module acc_prefetch_types
  type t
    real :: a(10)
  end type
end module

subroutine sub(a, g, idx, v, n, i1, i2, j)
  use acc_prefetch_types
  integer :: n, i1, i2, j, i
  integer :: idx(n)
  real :: a(n), g(n, n)
  type(t) :: v

  !$acc parallel loop
  do i = 1, n
    !$acc prefetch(a)
    !$acc prefetch(a(i))
    !$acc prefetch(a(i1:i2))
    !$acc prefetch(a(i1:), a(:i2))
    !$acc prefetch(g(i1:i2, j))
    !$acc prefetch(g(i1:i2, j), a(idx(i)), v%a(1:5))
    a(i) = g(i, j)
  end do
end subroutine

! UNPARSE-LABEL: SUBROUTINE sub
! UNPARSE: !$ACC PREFETCH(a)
! UNPARSE: !$ACC PREFETCH(a(i))
! UNPARSE: !$ACC PREFETCH(a(i1:i2))
! UNPARSE: !$ACC PREFETCH(a(i1:),a(:i2))
! UNPARSE: !$ACC PREFETCH(g(i1:i2,j))
! UNPARSE: !$ACC PREFETCH(g(i1:i2,j),a(idx({{.*}})),v%a(1_4:5_4))

! TREE: OpenACCConstruct -> OpenACCPrefetchConstruct
! TREE-NEXT: | | | | | | Verbatim
! TREE-NEXT: | | | | | | AccObjectList -> AccObject -> Designator -> DataRef -> Name = 'a'
