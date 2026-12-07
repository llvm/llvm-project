! RUN: %flang_fc1 -fopenmp -fopenmp-version=52 -emit-hlfir %s -o - | \
! RUN:   FileCheck %s --implicit-check-not=omp.taskyield \
! RUN:   --implicit-check-not='fir.call @_QMloop_depthPdo_value'

module selected_context
contains
  pure integer function in_parallel(n)
    integer, intent(in) :: n
    in_parallel = n + 1
  end function

  pure integer function in_do(n)
    integer, intent(in) :: n
    in_do = n + 2
  end function

  pure integer function in_simd(n)
    integer, intent(in) :: n
    in_simd = n + 3
  end function

  pure integer function value(n)
    integer, intent(in) :: n
    !$omp declare variant(in_parallel) match(construct={parallel})
    !$omp declare variant(in_do) match(construct={do})
    !$omp declare variant(in_simd) match(construct={simd})
    value = n
  end function

  ! NUM_THREADS is evaluated outside PARALLEL for either spelling. The body
  ! sees PARALLEL, and leaving the region restores the enclosing context.
  ! CHECK-LABEL: func.func @_QMselected_contextPdirect_parallel(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.parallel
  ! CHECK: fir.call @_QMselected_contextPin_parallel(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine direct_parallel(n, a)
    integer :: n, a(n)
    !$omp parallel num_threads(value(n))
      a(1) = value(n)
    !$omp end parallel
    a(n) = value(n)
  end subroutine

  ! CHECK-LABEL: func.func @_QMselected_contextPstatic_parallel(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.parallel
  ! CHECK: fir.call @_QMselected_contextPin_parallel(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine static_parallel(n, a)
    integer :: n, a(n)
    !$omp begin metadirective &
    !$omp& when(implementation={vendor(llvm)}: parallel num_threads(value(n))) &
    !$omp& otherwise(nothing)
      a(1) = value(n)
    !$omp end metadirective
    a(n) = value(n)
  end subroutine

  ! Each runtime arm uses its own context. NOTHING adds no construct.
  ! CHECK-LABEL: func.func @_QMselected_contextPruntime_parallel(
  ! CHECK: fir.if
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.parallel
  ! CHECK: fir.call @_QMselected_contextPin_parallel(
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine runtime_parallel(flag, n, a)
    logical :: flag
    integer :: n, a(n)
    !$omp begin metadirective &
    !$omp& when(user={condition(flag)}: parallel num_threads(value(n))) &
    !$omp& otherwise(nothing)
      a(1) = value(n)
    !$omp end metadirective
    a(n) = value(n)
  end subroutine

  ! The second arm's clauses are lowered after the first arm's body, but they
  ! are still evaluated outside its PARALLEL.
  ! CHECK-LABEL: func.func @_QMselected_contextPruntime_parallels(
  ! CHECK: fir.if
  ! CHECK: omp.parallel
  ! CHECK: fir.call @_QMselected_contextPin_parallel(
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.parallel
  ! CHECK: fir.call @_QMselected_contextPin_parallel(
  ! CHECK: return
  subroutine runtime_parallels(flag, n, a)
    logical :: flag
    integer :: n, a(n)
    !$omp begin metadirective &
    !$omp& when(user={condition(flag)}: parallel) &
    !$omp& otherwise(parallel num_threads(value(n)))
      a(1) = value(n)
    !$omp end metadirective
  end subroutine

  ! The following DO remains a sibling of the standalone metadirective in
  ! the source tree, but its body must still see the selected construct.
  ! CHECK-LABEL: func.func @_QMselected_contextPstatic_do(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMselected_contextPin_do(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine static_do(n, a)
    integer :: n, a(n), i
    !$omp metadirective when(implementation={vendor(llvm)}: do) &
    !$omp& otherwise(nothing)
    do i = 1, value(n)
      a(i) = value(n)
    end do
    a(n) = value(n)
  end subroutine

  ! CHECK-LABEL: func.func @_QMselected_contextPruntime_do(
  ! CHECK: fir.if
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMselected_contextPin_do(
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine runtime_do(flag, n, a)
    logical :: flag
    integer :: n, a(n), i
    !$omp metadirective when(user={condition(flag)}: do) otherwise(nothing)
    do i = 1, value(n)
      a(i) = value(n)
    end do
    a(n) = value(n)
  end subroutine

  ! The delimited form owns the loop in the source tree.
  ! CHECK-LABEL: func.func @_QMselected_contextPdelimited_do(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMselected_contextPin_do(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine delimited_do(n, a)
    integer :: n, a(n), i
    !$omp begin metadirective &
    !$omp& when(implementation={vendor(llvm)}: do) otherwise(nothing)
    do i = 1, value(n)
      a(i) = value(n)
    end do
    !$omp end metadirective
    a(n) = value(n)
  end subroutine

  ! A parent construct can lower code after its nested evaluations. The ELSE IF
  ! condition is outside the PARALLEL DO that ends the previous block.
  ! CHECK-LABEL: func.func @_QMselected_contextPelseif_after_loop(
  ! CHECK: omp.wsloop
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: return
  subroutine elseif_after_loop(flag, n, a)
    logical :: flag
    integer :: n, a(n), i
    if (flag) then
      !$omp parallel do
      do i = 1, n
        a(i) = i
      end do
    else if (value(n) > 0) then
      a(1) = 7
    end if
  end subroutine

  ! The TARGET SIMD that ends the previous block does not hide the enclosing
  ! PARALLEL from the ELSE IF condition.
  ! CHECK-LABEL: func.func @_QMselected_contextPelseif_hides_parallel(
  ! CHECK: omp.parallel
  ! CHECK: omp.simd
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPin_parallel(
  ! CHECK: return
  subroutine elseif_hides_parallel(flag, n, a)
    logical :: flag
    integer :: n, a(n), i
    !$omp parallel
    if (flag) then
      !$omp target simd map(tofrom: a)
      do i = 1, n
        a(i) = i
      end do
    else if (value(n) > 0) then
      a(1) = 9
    end if
    !$omp end parallel
  end subroutine

  ! A runtime arm is lowered after the previous arm's loop body, but its
  ! clauses and loop bounds are still evaluated outside its own DO.
  ! CHECK-LABEL: func.func @_QMselected_contextPdelimited_runtime_dos(
  ! CHECK: fir.if
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMselected_contextPin_do(
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMselected_contextPin_do(
  ! CHECK: return
  subroutine delimited_runtime_dos(flag, n, a)
    logical :: flag
    integer :: n, a(n), i
    !$omp begin metadirective &
    !$omp& when(user={condition(flag)}: do) &
    !$omp& otherwise(do schedule(static, value(n)))
    do i = 1, value(n)
      a(i) = value(n)
    end do
    !$omp end metadirective
  end subroutine

  ! The same holds when the arms select different loop constructs.
  ! CHECK-LABEL: func.func @_QMselected_contextPdelimited_runtime_do_simd(
  ! CHECK: fir.if
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMselected_contextPin_do(
  ! CHECK: } else {
  ! CHECK: fir.call @_QMselected_contextPvalue(
  ! CHECK: omp.simd
  ! CHECK: fir.call @_QMselected_contextPin_simd(
  ! CHECK: return
  subroutine delimited_runtime_do_simd(flag, n, a)
    logical :: flag
    integer :: n, a(n), i
    !$omp begin metadirective &
    !$omp& when(user={condition(flag)}: do) otherwise(simd)
    do i = 1, value(n)
      a(i) = value(n)
    end do
    !$omp end metadirective
  end subroutine
end module

! Construct depth must agree for calls and metadirective replacements.
module loop_depth
contains
  integer function do_value()
    do_value = 1
  end function

  integer function scored_value()
    scored_value = 2
  end function

  integer function value()
    !$omp declare variant(do_value) match(construct={do})
    !$omp declare variant(scored_value) &
    !$omp& match(implementation={vendor(score(3): llvm)})
    value = 0
  end function

  integer function requiring_do()
    !$omp declare variant(do_value) match(construct={do})
    requiring_do = 0
  end function

  ! At depth one HOST scores 3, below the user selector's score of 4, so
  ! counting the DO twice would select TASKYIELD. The second METADIRECTIVE
  ! requires the DO.
  ! CHECK-LABEL: func.func @_QMloop_depthPbare_do(
  ! CHECK: omp.wsloop
  ! CHECK: omp.taskwait
  ! CHECK: omp.taskwait
  ! CHECK: return
  subroutine bare_do(n)
    integer :: n, i
    !$omp do
    do i = 1, n
      !$omp metadirective when(device={kind(host)}: taskyield) &
      !$omp& when(user={condition(score(3): .true.)}: taskwait)
      !$omp metadirective when(construct={do}: taskwait) otherwise(taskyield)
    end do
  end subroutine

  ! DO at position two scores 3, below the vendor selector's score of 4. The
  ! second METADIRECTIVE requires PARALLEL before DO. The same context must be
  ! used for both kinds of variant selection.
  ! CHECK-LABEL: func.func @_QMloop_depthPcombined(
  ! CHECK: omp.parallel
  ! CHECK: omp.wsloop
  ! CHECK: omp.taskwait
  ! CHECK: omp.taskwait
  ! CHECK: fir.call @_QMloop_depthPscored_value()
  ! CHECK: return
  subroutine combined(n, a)
    integer :: n, i, a(n)
    !$omp parallel do
    do i = 1, n
      !$omp metadirective when(construct={do}: taskyield) &
      !$omp& when(implementation={vendor(score(3): llvm)}: taskwait)
      !$omp metadirective when(construct={parallel, do}: taskwait) &
      !$omp& otherwise(taskyield)
      a(i) = value()
    end do
  end subroutine

  ! Intervening code is outside the innermost DO evaluation, but shares the
  ! same OpenMP construct context as the collapsed loop body. The competing
  ! call rejects a duplicated DO; the DO-only call rejects a missing DO.
  ! CHECK-LABEL: func.func @_QMloop_depthPcollapsed(
  ! CHECK: omp.parallel
  ! CHECK: omp.wsloop
  ! CHECK: fir.call @_QMloop_depthPscored_value()
  ! CHECK: fir.call @_QMloop_depthPdo_value()
  ! CHECK: fir.call @_QMloop_depthPscored_value()
  ! CHECK: fir.call @_QMloop_depthPdo_value()
  ! CHECK: fir.call @_QMloop_depthPscored_value()
  ! CHECK: fir.call @_QMloop_depthPdo_value()
  ! CHECK: return
  subroutine collapsed(n, a)
    integer :: n, i, j, a(n, n)
    !$omp parallel do collapse(2)
    do i = 1, n
      a(i, 1) = value() + requiring_do()
      do j = 1, n
        a(i, j) = value() + requiring_do()
      end do
      a(i, n) = value() + requiring_do()
    end do
  end subroutine

  ! TARGET hides the outer PARALLEL. TARGET, PARALLEL, DO give depth three:
  ! HOST scores 9, below the first user selector's score of 10 and above the
  ! second one's score of 7.
  ! CHECK-LABEL: func.func @_QMloop_depthPtarget_depth(
  ! CHECK: omp.parallel
  ! CHECK: omp.target
  ! CHECK: omp.parallel
  ! CHECK: omp.wsloop
  ! CHECK: omp.taskwait
  ! CHECK: omp.taskwait
  ! CHECK: return
  subroutine target_depth(n)
    integer :: n, i
    !$omp parallel
      !$omp target
        !$omp parallel do
        do i = 1, n
          !$omp metadirective when(device={kind(host)}: taskyield) &
          !$omp& when(user={condition(score(9): .true.)}: taskwait)
          !$omp metadirective when(device={kind(host)}: taskwait) &
          !$omp& when(user={condition(score(6): .true.)}: taskyield)
        end do
      !$omp end target
    !$omp end parallel
  end subroutine
end module
