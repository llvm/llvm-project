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
  integer :: tl10, tl11, tl12, tl13, tl14, tl15, tl16
  integer :: tl17, tl18, tl19, tl20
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

  ! 8. Combined construct: an internal branch restarts the loop.
  ! CHECK:       acc.serial combined(loop)
  ! CHECK:         acc.loop combined(serial)
  ! CHECK:           cf.br ^[[HEAD8:bb[0-9]+]]
  ! CHECK:         ^[[HEAD8]]:{{.*}}2 preds
  ! CHECK:           cf.br ^[[HEAD8]]
  a = 0
  n = 0
  !$acc serial loop seq copy(a, n)
80 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto 80
    end if
  end do
  call check('combined construct, internal branch', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 9. Only the outermost DO of a collapsed nest is the loop construct's entry.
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

  ! 10. Assigned GOTO to the DO of a `loop seq`: the ASSIGNed label dispatches
  !     to the loop construct.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [95, ^[[LOOP10:bb[0-9]+]], unit, ^[[ERR10:bb[0-9]+]]]
  ! CHECK:       ^[[ERR10]]:
  ! CHECK:         fir.call @_FortranAReportFatalUserError
  ! CHECK:       ^[[LOOP10]]:
  ! CHECK:         acc.loop
  a = 0
  !$acc serial copy(a)
  assign 95 to tl10
  goto tl10
  a(1) = 5
  !$acc loop seq
95 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('assigned goto', all(a == [1, 2, 3, 4]))

  ! 11-16. Assigned GOTO to the DO of a `loop seq`, as a matrix. (Each region
  ! uses its own variable: an assigned GOTO may branch to every label ASSIGNed
  ! to its variable in the program unit.) The GOTO is
  ! either outer (before the loop, so it enters the loop construct) or inner
  ! (in the loop body, so it restarts the loop); the ASSIGN is outside the
  ! compute region, inside it before the loop, or inside the loop body.

  ! 11. Outer GOTO, ASSIGN outside the compute region.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [110, ^[[LOOP11:bb[0-9]+]], unit, ^[[ERR11:bb[0-9]+]]]
  ! CHECK:       ^[[ERR11]]:
  ! CHECK:         fir.call @_FortranAReportFatalUserError
  ! CHECK:       ^[[LOOP11]]:
  ! CHECK:         acc.loop
  a = 0
  assign 110 to tl11
  !$acc serial copy(a) copyin(tl11)
  goto tl11
  a(1) = 5
  !$acc loop seq
110 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('assigned goto, outer, assigned outside region', all(a == [1, 2, 3, 4]))

  ! 12. Outer GOTO, ASSIGN inside the region before the GOTO and again inside
  !     the loop body.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [120, ^[[LOOP12:bb[0-9]+]], unit, ^[[ERR12:bb[0-9]+]]]
  ! CHECK:       ^[[ERR12]]:
  ! CHECK:         fir.call @_FortranAReportFatalUserError
  ! CHECK:       ^[[LOOP12]]:
  ! CHECK:         acc.loop
  a = 0
  !$acc serial copy(a)
  assign 120 to tl12
  goto tl12
  a(1) = 5
  !$acc loop seq
120 do i = 1, 4
    assign 120 to tl12
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('assigned goto, outer, assigned before and in loop', all(a == [1, 2, 3, 4]))

  ! 13. Inner GOTO, ASSIGN outside the compute region.
  ! CHECK:       acc.serial
  ! CHECK:         acc.loop
  ! CHECK:           fir.select %{{.*}} : i32 [130, ^[[HEAD13:bb[0-9]+]], unit, ^[[ERR13:bb[0-9]+]]]
  ! CHECK:           ^[[ERR13]]:
  ! CHECK:             fir.call @_FortranAReportFatalUserError
  a = 0
  n = 0
  assign 130 to tl13
  !$acc serial copy(a, n) copyin(tl13)
  !$acc loop seq
130 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto tl13
    end if
  end do
  !$acc end serial
  call check('assigned goto, inner, assigned outside region', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 14. Inner GOTO, ASSIGN inside the region before the loop.
  ! CHECK:       acc.serial
  ! CHECK:         acc.loop
  ! CHECK:           fir.select %{{.*}} : i32 [140, ^[[HEAD14:bb[0-9]+]], unit, ^[[ERR14:bb[0-9]+]]]
  ! CHECK:           ^[[ERR14]]:
  ! CHECK:             fir.call @_FortranAReportFatalUserError
  a = 0
  n = 0
  !$acc serial copy(a, n)
  assign 140 to tl14
  !$acc loop seq
140 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto tl14
    end if
  end do
  !$acc end serial
  call check('assigned goto, inner, assigned before loop', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 15. Inner GOTO, ASSIGN inside the loop body.
  ! CHECK:       acc.serial
  ! CHECK:         acc.loop
  ! CHECK:           fir.select %{{.*}} : i32 [150, ^[[HEAD15:bb[0-9]+]], unit, ^[[ERR15:bb[0-9]+]]]
  ! CHECK:           ^[[ERR15]]:
  ! CHECK:             fir.call @_FortranAReportFatalUserError
  a = 0
  n = 0
  !$acc serial copy(a, n)
  !$acc loop seq
150 do i = 1, 4
    assign 150 to tl15
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto tl15
    end if
  end do
  !$acc end serial
  call check('assigned goto, inner, assigned in loop', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 16. Both GOTOs on one variable: the outer GOTO enters the loop construct
  !     and the inner GOTO restarts the loop. The ASSIGN is in the loop body.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [160, ^[[LOOP16:bb[0-9]+]], unit, ^[[ERR16:bb[0-9]+]]]
  ! CHECK:       ^[[ERR16]]:
  ! CHECK:         fir.call @_FortranAReportFatalUserError
  ! CHECK:       ^[[LOOP16]]:
  ! CHECK:         acc.loop
  ! CHECK:           fir.select %{{.*}} : i32 [160, ^[[HEAD16:bb[0-9]+]], unit, ^[[ERR16B:bb[0-9]+]]]
  a = 0
  n = 0
  assign 160 to tl16
  !$acc serial copy(a, n) copyin(tl16)
  goto tl16
  a(1) = 5
  !$acc loop seq
160 do i = 1, 4
    assign 160 to tl16
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto tl16
    end if
  end do
  !$acc end serial
  call check('assigned goto, outer and inner', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 17-20. More assigned GOTO forms.

  ! 17. Outer GOTO written with a label list, ASSIGN inside the region.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [170, ^[[LOOP17:bb[0-9]+]], unit, ^[[ERR17:bb[0-9]+]]]
  ! CHECK:       ^[[ERR17]]:
  ! CHECK:         fir.call @_FortranAReportFatalUserError
  ! CHECK:       ^[[LOOP17]]:
  ! CHECK:         acc.loop
  a = 0
  !$acc serial copy(a)
  assign 170 to tl17
  goto tl17, (170)
  a(1) = 5
  !$acc loop seq
170 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('assigned goto with list, outer', all(a == [1, 2, 3, 4]))

  ! 18. Inner GOTO written with a label list, ASSIGN inside the region.
  ! CHECK:       acc.serial
  ! CHECK:         acc.loop
  ! CHECK:           fir.select %{{.*}} : i32 [180, ^[[HEAD18:bb[0-9]+]], unit, ^[[ERR18:bb[0-9]+]]]
  ! CHECK:           ^[[ERR18]]:
  ! CHECK:             fir.call @_FortranAReportFatalUserError
  a = 0
  n = 0
  !$acc serial copy(a, n)
  assign 180 to tl18
  !$acc loop seq
180 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto tl18, (180)
    end if
  end do
  !$acc end serial
  call check('assigned goto with list, inner', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 19. Control: the label of an assigned GOTO is not a DO statement.
  ! CHECK:       acc.serial
  ! CHECK:         fir.select %{{.*}} : i32 [190, ^[[TARGET19:bb[0-9]+]], unit, ^[[ERR19:bb[0-9]+]]]
  ! CHECK:       ^[[ERR19]]:
  ! CHECK:         fir.call @_FortranAReportFatalUserError
  a = 0
  !$acc serial copy(a)
  assign 190 to tl19
  goto tl19
  a(1) = 5
190 a(2) = 2
  !$acc end serial
  call check('assigned goto, plain label', all(a == [0, 2, 0, 0]))

  ! 20. Combined construct: an inner assigned GOTO restarts the loop.
  ! CHECK:       acc.serial combined(loop)
  ! CHECK:         acc.loop combined(serial)
  ! CHECK:           fir.select %{{.*}} : i32 [200, ^[[HEAD20:bb[0-9]+]], unit, ^[[ERR20:bb[0-9]+]]]
  a = 0
  n = 0
  assign 200 to tl20
  !$acc serial loop seq copy(a, n) copyin(tl20)
200 do i = 1, 4
    a(i) = a(i) + i
    if (i == 3 .and. n == 0) then
      n = 1
      goto tl20
    end if
  end do
  call check('assigned goto, combined construct', all(a == [2, 4, 6, 4]) .and. n == 1)

  ! 21-24. Arithmetic IF with the label of the DO statement as the negative,
  ! zero or positive branch.

  ! 21. Zero branch, k == 0: enters the loop construct.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop
  a = 0
  k = 0
  !$acc serial copy(a) copyin(k)
  if (k) 211, 210, 211
211 a(1) = 5
  !$acc loop seq
210 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, zero branch taken', all(a == [1, 2, 3, 4]))

  ! 22. Zero branch, k /= 0: executes the assignment first.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop
  a = 0
  k = 1
  !$acc serial copy(a) copyin(k)
  if (k) 221, 220, 221
221 a(1) = 5
  !$acc loop seq
220 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, zero branch not taken', all(a == [6, 2, 3, 4]))

  ! 23. Negative branch, k < 0.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop
  a = 0
  k = -1
  !$acc serial copy(a) copyin(k)
  if (k) 230, 231, 231
231 a(1) = 5
  !$acc loop seq
230 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, negative branch', all(a == [1, 2, 3, 4]))

  ! 24. Positive branch, k > 0.
  ! CHECK:       acc.serial
  ! CHECK:         cf.cond_br
  ! CHECK:         acc.loop
  a = 0
  k = 1
  !$acc serial copy(a) copyin(k)
  if (k) 241, 241, 240
241 a(1) = 5
  !$acc loop seq
240 do i = 1, 4
    a(i) = a(i) + i
  end do
  !$acc end serial
  call check('arithmetic if, positive branch', all(a == [1, 2, 3, 4]))

  ! Not covered here: an assigned GOTO whose variable is ASSIGNed labels in more
  ! than one compute construct. An assigned GOTO may reach every label ASSIGNed
  ! to its variable in the program unit, and that currently makes the compiler
  ! abort when those labels are in other compute constructs.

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
