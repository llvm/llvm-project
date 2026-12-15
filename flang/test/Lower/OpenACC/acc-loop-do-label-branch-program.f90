! Branches to the label of a DO statement that has an `!$acc loop` directive,
! written as one self-checking program with several compute regions.
!
! By default this is only a lowering test (see the RUN lines): it checks the
! control flow lowered for each region. It is also a complete program, so it
! can be built and run to check the behavior itself. That is a manual step, not
! part of the lit run:
!   * CPU:  build WITHOUT OpenACC (no -fopenacc); the directives are comments
!           and the program is ordinary Fortran. It must print PASS.
!   * GPU:  build with an OpenACC compiler for a GPU target and run it. It must
!           print PASS as well. Any other output names the failing regions.
!
! A directive cannot carry a label, so the label of the DO statement stands in
! for the label of the whole loop construct:
!   * a branch from outside the loop enters the loop construct;
!   * a branch from inside the loop body executes the DO statement again, which
!     restarts the loop (as it does without OpenACC).

! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s
! RUN: %flang_fc1 -fopenacc -emit-hlfir %s -o - | FileCheck %s

! CHECK-LABEL: func.func @_QQmain()
program acc_loop_do_label_branch
  implicit none
  integer :: a(4), c(4, 4), i, j, k, n, nfail
  nfail = 0

  ! 1. External branch, taken, to the DO of a `loop seq`: the assignment before
  !    the loop is skipped and the loop construct is entered.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br %{{.*}}, ^[[SKIP1:bb[0-9]+]], ^[[ASSIGN1:bb[0-9]+]]
  ! CHECK:       ^[[SKIP1]]:
  ! CHECK-NEXT:    cf.br ^[[LOOP1:bb[0-9]+]]
  ! CHECK:       ^[[ASSIGN1]]:
  ! CHECK:         cf.br ^[[LOOP1]]
  ! CHECK:       ^[[LOOP1]]:
  ! CHECK:         acc.loop {{.*}}control
  a = 0
  k = 1
  !$acc serial copy(a) copyin(k)
  if (k > 0) goto 10
  a(1) = 5
  !$acc loop seq
10 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('external branch taken, seq', all(a == [1, 2, 3, 4]))

  ! 2. The same region with the branch not taken: the assignment executes and
  !    execution then enters the loop construct normally.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop {{.*}}control
  a = 0
  k = 0
  !$acc serial copy(a) copyin(k)
  if (k > 0) goto 20
  a(1) = 5
  !$acc loop seq
20 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('external branch not taken, seq', all(a == [6, 2, 3, 4]))

  ! 3. External branch to a `loop vector`.
  ! CHECK:       acc.parallel
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop vector {{.*}}control
  a = 0
  k = 1
  !$acc parallel num_gangs(1) copy(a) copyin(k)
  if (k > 0) goto 30
  a(1) = 5
  !$acc loop vector
30 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end parallel
  call check('external branch taken, vector', all(a == [1, 2, 3, 4]))

  ! 4. External branch to a `loop gang`.
  ! CHECK:       acc.parallel
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop gang {{.*}}control
  a = 0
  k = 1
  !$acc parallel copy(a) copyin(k)
  if (k > 0) goto 40
  a(1) = 5
  !$acc loop gang
40 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end parallel
  call check('external branch taken, gang', all(a == [1, 2, 3, 4]))

  ! 5. Computed GOTO to the DO of a `loop seq`: k == 1 enters the loop
  !    construct, an out-of-range k falls through to the assignment.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [1, ^[[LOOP5:bb[0-9]+]], unit, ^[[ASSIGN5:bb[0-9]+]]]
  ! CHECK:       ^[[ASSIGN5]]:
  ! CHECK:         cf.br ^[[LOOP5]]
  ! CHECK:       ^[[LOOP5]]:
  ! CHECK:         acc.loop {{.*}}control
  a = 0
  k = 1
  !$acc serial copy(a) copyin(k)
  goto (50) k
  a(1) = 5
  !$acc loop seq
50 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('computed goto, in range', all(a == [1, 2, 3, 4]))

  ! CHECK:       acc.serial
  ! CHECK:         fir.select
  ! CHECK:         acc.loop {{.*}}control
  a = 0
  k = 2
  !$acc serial copy(a) copyin(k)
  goto (55) k
  a(1) = 5
  !$acc loop seq
55 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('computed goto, out of range', all(a == [6, 2, 3, 4]))

  ! 6. Internal branch: a goto from inside the loop body to its own DO label
  !    executes the DO statement again, so the loop restarts at i = 1. The
  !    branch stays inside the acc.loop region.
  ! CHECK:       acc.serial
  ! CHECK:         acc.loop
  ! CHECK:           cf.br ^[[HEAD6:bb[0-9]+]]
  ! CHECK:         ^[[HEAD6]]:{{.*}}2 preds
  ! CHECK:           cf.br ^[[HEAD6]]
  ! CHECK:         } seq unstructured
  a = 0
  n = 0
  !$acc serial copy(a, n)
  !$acc loop seq
60 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto 60
    end if
  end do
  !$acc end serial
  ! The first pass adds 1, 2, 3 to a(1:3); the restart adds 1, 2, 3, 4 again.
  call check('internal branch restarts the loop', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 7. Both kinds of reference to one label: the external branch enters the
  !    loop construct and the internal branch restarts the loop inside it.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br %{{.*}}, ^[[SKIP7:bb[0-9]+]], ^[[ASSIGN7:bb[0-9]+]]
  ! CHECK:       ^[[SKIP7]]:
  ! CHECK-NEXT:    cf.br ^[[LOOP7:bb[0-9]+]]
  ! CHECK:       ^[[ASSIGN7]]:
  ! CHECK:         cf.br ^[[LOOP7]]
  ! CHECK:       ^[[LOOP7]]:
  ! CHECK:         acc.loop
  ! CHECK:           cf.br ^[[HEAD7:bb[0-9]+]]
  ! CHECK:         ^[[HEAD7]]:{{.*}}2 preds
  ! CHECK:           cf.br ^[[HEAD7]]
  a = 0
  n = 0
  !$acc serial copy(a, n)
  if (n == 0) goto 70
  a = -1
  !$acc loop seq
70 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto 70
    end if
  end do
  !$acc end serial
  call check('external and internal branches', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 8. Only the outermost DO of a collapsed nest is the loop construct's entry.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop {{.*}}control(%{{.*}}, %{{.*}} :
  c = 0
  k = 1
  !$acc serial copy(c) copyin(k)
  if (k > 0) goto 90
  c(1, 1) = 5
  !$acc loop seq collapse(2)
90 do i = 1, 4
    do j = 1, 4
      c(i, j) = i + j
    end do
  end do
  !$acc end serial
  call check('external branch taken, collapse(2)', c(1, 1) == 2 .and. sum(c) == 80)

  ! 9-12. Arithmetic IF with the label of the DO statement as the negative,
  ! zero or positive branch. The first conditional branch tests the negative
  ! branch and the second tests the zero branch.

  ! 9. Zero branch, k == 0: enters the loop construct.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br %{{.*}}, ^[[ASSIGN9:bb[0-9]+]], ^[[SECOND9:bb[0-9]+]]
  ! CHECK:       ^[[SECOND9]]:
  ! CHECK:         cf.cond_br %{{.*}}, ^[[ASSIGN9]], ^[[LOOP9:bb[0-9]+]]
  ! CHECK:       ^[[ASSIGN9]]:
  ! CHECK:         cf.br ^[[LOOP9]]
  ! CHECK:       ^[[LOOP9]]:
  ! CHECK:         acc.loop
  a = 0
  k = 0
  !$acc serial copy(a) copyin(k)
  if (k) 191, 190, 191
191 a(1) = 5
  !$acc loop seq
190 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, zero branch taken', all(a == [1, 2, 3, 4]))

  ! 10. Zero branch, k /= 0: executes the assignment first.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br %{{.*}}, ^[[ASSIGN10:bb[0-9]+]], ^[[SECOND10:bb[0-9]+]]
  ! CHECK:       ^[[SECOND10]]:
  ! CHECK:         cf.cond_br %{{.*}}, ^[[ASSIGN10]], ^[[LOOP10:bb[0-9]+]]
  ! CHECK:       ^[[ASSIGN10]]:
  ! CHECK:         cf.br ^[[LOOP10]]
  ! CHECK:       ^[[LOOP10]]:
  ! CHECK:         acc.loop
  a = 0
  k = 1
  !$acc serial copy(a) copyin(k)
  if (k) 201, 200, 201
201 a(1) = 5
  !$acc loop seq
200 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, zero branch not taken', all(a == [6, 2, 3, 4]))

  ! 11. Negative branch, k < 0: the first conditional branch reaches the loop
  !     construct and the second one reaches the assignment either way.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br %{{.*}}, ^[[LOOP11:bb[0-9]+]], ^[[SECOND11:bb[0-9]+]]
  ! CHECK:       ^[[SECOND11]]:
  ! CHECK:         cf.cond_br %{{.*}}, ^[[ASSIGN11:bb[0-9]+]], ^[[ASSIGN11]]
  ! CHECK:       ^[[ASSIGN11]]:
  ! CHECK:         cf.br ^[[LOOP11]]
  ! CHECK:       ^[[LOOP11]]:
  ! CHECK:         acc.loop
  a = 0
  k = -1
  !$acc serial copy(a) copyin(k)
  if (k) 210, 211, 211
211 a(1) = 5
  !$acc loop seq
210 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, negative branch', all(a == [1, 2, 3, 4]))

  ! 12. Positive branch, k > 0: the second conditional branch reaches the loop
  !     construct for a non-positive value, and the assignment otherwise.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br %{{.*}}, ^[[ASSIGN12:bb[0-9]+]], ^[[SECOND12:bb[0-9]+]]
  ! CHECK:       ^[[SECOND12]]:
  ! CHECK:         cf.cond_br %{{.*}}, ^[[LOOP12:bb[0-9]+]], ^[[ASSIGN12]]
  ! CHECK:       ^[[ASSIGN12]]:
  ! CHECK:         cf.br ^[[LOOP12]]
  ! CHECK:       ^[[LOOP12]]:
  ! CHECK:         acc.loop
  a = 0
  k = 1
  !$acc serial copy(a) copyin(k)
  if (k) 221, 221, 220
221 a(1) = 5
  !$acc loop seq
220 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, positive branch', all(a == [1, 2, 3, 4]))

  if (nfail == 0) then
    print *, 'PASS'
  else
    print *, nfail, 'check(s) failed'
    stop 1
  end if

contains
  subroutine check(name, ok)
    character(*), intent(in) :: name
    logical, intent(in) :: ok
    if (.not. ok) then
      nfail = nfail + 1
      print *, 'FAIL: ', name
    end if
  end subroutine
end program
