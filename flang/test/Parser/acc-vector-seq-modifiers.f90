! RUN: %flang_fc1 -fopenacc -fdebug-unparse %s | FileCheck %s
! RUN: %flang_fc1 -fopenacc -fdebug-dump-parse-tree %s | FileCheck %s --check-prefix=TREE

! Static and unroll arguments of the VECTOR clause and the unroll argument of
! the SEQ clause.

subroutine vector_seq_modifiers(a, n, vl)
  integer :: i, n, vl
  real :: a(n)

!CHECK-LABEL: SUBROUTINE vector_seq_modifiers

  !$acc parallel loop vector(static: 2)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC PARALLEL LOOP VECTOR(STATIC:2_4)
!TREE: AccClause -> Vector -> AccVectorArgList -> AccVectorArg -> Static -> AccSizeExpr -> Scalar -> Integer -> Expr = '2_4'

  !$acc parallel loop vector(static:*)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC PARALLEL LOOP VECTOR(STATIC:*)

  !$acc parallel loop vector(unroll : 4)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC PARALLEL LOOP VECTOR(UNROLL:4_4)
!TREE: AccClause -> Vector -> AccVectorArgList -> AccVectorArg -> Unroll -> AccSizeExpr -> Scalar -> Integer -> Expr = '4_4'

  !$acc parallel loop vector(unroll:*)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC PARALLEL LOOP VECTOR(UNROLL:*)

  !$acc kernels loop vector(length: vl, unroll: 2)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC KERNELS LOOP VECTOR(vl,UNROLL:2_4)

  !$acc kernels loop vector(static: 2, vl)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC KERNELS LOOP VECTOR(STATIC:2_4,vl)

  !$acc kernels loop vector(128)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC KERNELS LOOP VECTOR(128_4)
!TREE: AccClause -> Vector -> AccVectorArgList -> AccVectorArg -> Length -> Scalar -> Integer -> Expr = '128_4'

  !$acc parallel loop vector
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC PARALLEL LOOP VECTOR{{$}}

  !$acc parallel loop seq(unroll: 4)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC PARALLEL LOOP SEQ(UNROLL:4_4)
!TREE: AccClause -> Seq -> AccSeqArg -> AccSizeExpr -> Scalar -> Integer -> Expr = '4_4'

  !$acc loop seq(unroll:*)
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC LOOP SEQ(UNROLL:*)

  !$acc loop seq
  do i = 1, n
    a(i) = i
  end do
!CHECK: !$ACC LOOP SEQ{{$}}
end subroutine
