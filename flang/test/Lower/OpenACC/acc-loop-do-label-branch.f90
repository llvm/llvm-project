! Test a branch to the label of a DO statement that has an `!$acc loop`
! directive. A directive is a comment and cannot carry a label, so the label of
! the DO stands in for the label of the whole loop construct: the branch must
! enter the acc.loop construct, exactly as a label on a statement before the
! directive does.

! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s
! RUN: %flang_fc1 -fopenacc -emit-hlfir %s -o - | FileCheck %s

! The branch skips `a(1) = 5` and enters the loop construct.
! CHECK-LABEL: func.func @_QPseq_loop(
! CHECK:         acc.serial
! CHECK:           cf.cond_br %{{.*}}, ^[[SKIP:bb[0-9]+]], ^[[ASSIGN:bb[0-9]+]]
! CHECK:         ^[[SKIP]]:
! CHECK-NEXT:      cf.br ^[[LOOP:bb[0-9]+]]
! CHECK:         ^[[ASSIGN]]:
! CHECK:           hlfir.assign
! CHECK-NEXT:      cf.br ^[[LOOP]]
! CHECK:         ^[[LOOP]]:
! CHECK:           acc.loop {{.*}}control
subroutine seq_loop(a, k)
  integer :: a(4), i, k
  !$acc serial copy(a) copyin(k)
  if (k > 0) goto 10
  a(1) = 5
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
end subroutine

! Same program with the label on a statement before the directive: the loop
! construct is the same, only the enclosing IF is a structured fir.if.
! CHECK-LABEL: func.func @_QPlabel_before_directive(
! CHECK:         acc.serial
! CHECK:           fir.if
! CHECK:             hlfir.assign
! CHECK:           acc.loop {{.*}}control
subroutine label_before_directive(a, k)
  integer :: a(4), i, k
  !$acc serial copy(a) copyin(k)
  if (k > 0) goto 10
  a(1) = 5
10 continue
  !$acc loop seq
  do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
end subroutine

! CHECK-LABEL: func.func @_QPvector_loop(
! CHECK:         cf.cond_br
! CHECK:         acc.loop vector {{.*}}control
subroutine vector_loop(a, k)
  integer :: a(4), i, k
  !$acc parallel num_gangs(1) copy(a) copyin(k)
  if (k > 0) goto 10
  a(1) = 5
  !$acc loop vector
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end parallel
end subroutine

! CHECK-LABEL: func.func @_QPgang_loop(
! CHECK:         cf.cond_br
! CHECK:         acc.loop gang {{.*}}control
subroutine gang_loop(a, k)
  integer :: a(4), i, k
  !$acc parallel copy(a) copyin(k)
  if (k > 0) goto 10
  a(1) = 5
  !$acc loop gang
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end parallel
end subroutine

! A computed GOTO reaches the loop construct for k == 1, and the assignment
! otherwise.
! CHECK-LABEL: func.func @_QPcomputed_goto(
! CHECK:         acc.serial
! CHECK:           fir.select %{{.*}} : i32 [1, ^[[LOOP:bb[0-9]+]], unit, ^[[ASSIGN:bb[0-9]+]]]
! CHECK:         ^[[ASSIGN]]:
! CHECK:           hlfir.assign
! CHECK-NEXT:      cf.br ^[[LOOP]]
! CHECK:         ^[[LOOP]]:
! CHECK:           acc.loop {{.*}}control
subroutine computed_goto(a, k)
  integer :: a(4), i, k
  !$acc serial copy(a) copyin(k)
  goto (10) k
  a(1) = 5
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
end subroutine

! The label of the outermost DO of a collapsed nest is the label of the loop
! construct.
! CHECK-LABEL: func.func @_QPcollapse_loop(
! CHECK:         cf.cond_br
! CHECK:         acc.loop {{.*}}control(%{{.*}}, %{{.*}} :
subroutine collapse_loop(a, k)
  integer :: a(4,4), i, j, k
  !$acc serial copy(a) copyin(k)
  if (k > 0) goto 10
  a(1,1) = 5
  !$acc loop seq collapse(2)
10 do i = 1, 4
    do j = 1, 4
      a(i,j) = i + j
    end do
  end do
  !$acc end serial
end subroutine

! A branch from inside the loop body to the label of its own DO statement
! executes the DO statement again, as in plain Fortran: the loop restarts from
! its first iteration. It stays inside the acc.loop region and does not leave
! the construct.
! CHECK-LABEL: func.func @_QPinternal_label(
! CHECK:         acc.loop
! CHECK:           cf.br ^[[HEAD:bb[0-9]+]]
! CHECK:         ^[[HEAD]]:{{.*}}2 preds
! CHECK:           cf.br ^[[HEAD]]
! CHECK:         } seq unstructured
subroutine internal_label(a, n)
  integer :: a(4), i, n
  !$acc serial copy(a, n)
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto 10
    end if
  end do
  !$acc end serial
end subroutine

! Both kinds of reference to the same label: a branch from outside enters the
! construct and a branch from inside restarts the loop.
! CHECK-LABEL: func.func @_QPinternal_and_external_label(
! CHECK:         acc.serial
! CHECK:           cf.cond_br %{{.*}}, ^[[SKIP:bb[0-9]+]], ^[[ASSIGN:bb[0-9]+]]
! CHECK:         ^[[SKIP]]:
! CHECK-NEXT:      cf.br ^[[LOOP:bb[0-9]+]]
! CHECK:         ^[[ASSIGN]]:
! CHECK:           cf.br ^[[LOOP]]
! CHECK:         ^[[LOOP]]:
! CHECK:           acc.loop
! CHECK:             cf.br ^[[HEAD:bb[0-9]+]]
! CHECK:           ^[[HEAD]]:{{.*}}2 preds
! CHECK:             cf.br ^[[HEAD]]
subroutine internal_and_external_label(a, n)
  integer :: a(4), i, n
  !$acc serial copy(a, n)
  if (n == 0) goto 10
  a = -1
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto 10
    end if
  end do
  !$acc end serial
end subroutine

! An arithmetic IF whose zero branch is the label of an `!$acc loop` DO
! statement enters the loop construct for a zero value. The negative and
! positive branches both reach the assignment.
! CHECK-LABEL: func.func @_QParithmetic_if(
! CHECK:         acc.serial
! CHECK:           cf.cond_br %{{.*}}, ^[[ASSIGN:bb[0-9]+]], ^[[SECOND:bb[0-9]+]]
! CHECK:         ^[[SECOND]]:
! CHECK:           cf.cond_br %{{.*}}, ^[[ASSIGN]], ^[[LOOP:bb[0-9]+]]
! CHECK:         ^[[ASSIGN]]:
! CHECK:           hlfir.assign
! CHECK-NEXT:      cf.br ^[[LOOP]]
! CHECK:         ^[[LOOP]]:
! CHECK:           acc.loop
subroutine arithmetic_if(a, k)
  integer :: a(4), i, k
  !$acc serial copy(a) copyin(k)
  if (k) 20, 10, 20
20 a(1) = 5
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
end subroutine

! The err=, end= and eor= branches of an I/O statement reach the loop
! construct, and normal completion reaches the assignment. (This only checks
! the lowering; it is not meant to be executed on a device.)
! CHECK-LABEL: func.func @_QPio_specifiers(
! CHECK:         acc.serial
! CHECK:           fir.select %{{.*}} : index [-2, ^[[LOOP:bb[0-9]+]], -1, ^[[LOOP]], 0, ^[[ASSIGN:bb[0-9]+]], unit, ^[[LOOP]]]
! CHECK:         ^[[ASSIGN]]:
! CHECK:           hlfir.assign
! CHECK-NEXT:      cf.br ^[[LOOP]]
! CHECK:         ^[[LOOP]]:
! CHECK:           acc.loop
subroutine io_specifiers(a, u)
  integer :: a(4), i, u, k
  !$acc serial copy(a)
  read (u, '(i2)', advance='no', err=10, end=10, eor=10) k
  a(1) = k
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
end subroutine

! An alternate return reaches the loop construct, and a normal return reaches
! the assignment.
! CHECK-LABEL: func.func @_QPalt_return(
! CHECK:         fir.select %{{.*}} : index [1, ^[[LOOP:bb[0-9]+]], unit, ^[[ASSIGN:bb[0-9]+]]]
! CHECK:       ^[[ASSIGN]]:
! CHECK:         hlfir.assign
! CHECK-NEXT:    cf.br ^[[LOOP]]
! CHECK:       ^[[LOOP]]:
! CHECK:         acc.loop
subroutine alt_return(a)
  integer :: a(4), i
  interface
    subroutine q(*)
    end subroutine
  end interface
  call q(*10)
  a(1) = 5
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
  end do
end subroutine
