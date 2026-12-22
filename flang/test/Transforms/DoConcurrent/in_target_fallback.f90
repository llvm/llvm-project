! Tests the conversion of a `do concurrent` loop inside a user-written
! `!$omp target` region when a `teams distribute parallel do` nest is NOT
! possible there. The decision is made by `canEmitTeamsInTarget` in
! flang/lib/Optimizer/OpenMP/DoConcurrentConversion.cpp; its comment lists
! the conditions and the reasons for them.
!
! OpenMP requires a teams construct nested in a target to be the only thing
! in it, and code outside the teams region would run on every thread of every
! team (the pass emits an SPMD kernel). So whenever the loop is not directly
! in the target's body, or the target
! contains other code that must not be repeated (a store, another loop), or
! the loop's bounds (or the shapes of the arrays it uses) read memory that the
! loop may write (re-reading a bound in every thread could observe a write
! made by an iteration, while Fortran evaluates the bounds once before the
! loop), or the bound cannot be computed on the host before the target, the
! pass falls back to a `parallel do` nest inside the target:
!   - no new (nested) omp.target and no omp.teams / omp.distribute;
!   - omp.parallel (marked omp.combined) + omp.wsloop, as for
!     -fdo-concurrent-to-openmp=host;
!   - the user's target is left unchanged. In particular it is not marked
!     omp.combined: the pass marks the user's target only when it emits the
!     teams nest there (see in_target_teams.f90). Each case below checks this:
!     the line right after the target's omp.terminator must be a closing
!     brace with nothing after it, so no attribute dictionary such as
!     `{omp.combined}` may follow the target.
!
! The host module and the device module must agree, so both are checked
! with the same prefix.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -fdo-concurrent-to-openmp=device %s -o - \
! RUN: | FileCheck %s

! RUN: %flang_fc1 -triple amdgcn-amd-amdhsa -emit-hlfir -fopenmp \
! RUN:   -fopenmp-is-target-device -fdo-concurrent-to-openmp=device %s -o - \
! RUN: | FileCheck %s

! A store (`x = 2.0`) precedes the loop: it must not run on every thread.
subroutine stmt_before_loop(a, x)
  implicit none
  integer :: i
  real :: a(100), x
  !$omp target map(tofrom: a, x)
  x = 2.0
  do concurrent (i = 1:100)
    a(i) = a(i) + x
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPstmt_before_loop
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:       omp.target
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK-NOT:         omp.distribute
! CHECK:             omp.wsloop {
! CHECK-NEXT:          omp.loop_nest
! CHECK:           } {omp.combined}
! CHECK-NOT:       fir.do_concurrent
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! Two loops in one target: a target may contain at most one teams region.
subroutine two_loops(a, b)
  implicit none
  integer :: i
  real :: a(100), b(100)
  !$omp target map(tofrom: a, b)
  do concurrent (i = 1:100)
    a(i) = 1
  end do
  do concurrent (i = 1:100)
    b(i) = a(i) + 1
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPtwo_loops
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:       omp.target
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK-NOT:         omp.distribute
! CHECK:             omp.wsloop {
! CHECK-NEXT:          omp.loop_nest
! CHECK:           } {omp.combined}
! CHECK-NOT:       omp.target
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK-NOT:         omp.distribute
! CHECK:             omp.wsloop {
! CHECK-NEXT:          omp.loop_nest
! CHECK:           } {omp.combined}
! CHECK-NOT:       fir.do_concurrent
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! The loop is inside an `if`: a teams region there would be illegal.
subroutine loop_inside_if(a, flag)
  implicit none
  integer :: i
  real :: a(100)
  logical :: flag
  !$omp target map(tofrom: a) map(to: flag)
  if (flag) then
    do concurrent (i = 1:100)
      a(i) = 3
    end do
  end if
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPloop_inside_if
! CHECK:         omp.target kernel_type(generic)
! CHECK:           fir.if
! CHECK-NOT:       omp.target
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK-NOT:         omp.distribute
! CHECK:             omp.wsloop {
! CHECK-NEXT:          omp.loop_nest
! CHECK:           } {omp.combined}
! CHECK-NOT:       fir.do_concurrent
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! The loop is inside a sequential loop in the target.
subroutine loop_inside_sequential_do(a)
  implicit none
  integer :: i, k
  real :: a(100)
  !$omp target map(tofrom: a)
  do k = 1, 3
    do concurrent (i = 1:100)
      a(i) = a(i) + 1
    end do
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPloop_inside_sequential_do
! CHECK:         omp.target kernel_type(generic)
! CHECK:           fir.do_loop
! CHECK-NOT:       omp.target
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK-NOT:         omp.distribute
! CHECK:             omp.wsloop {
! CHECK-NEXT:          omp.loop_nest
! CHECK:           } {omp.combined}
! CHECK-NOT:       fir.do_concurrent
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! The upper bound is read from a mapped variable that one iteration writes.
! Re-reading it in every thread could observe that write, so the pass falls
! back; the fallback reads it once, in the target body, before omp.parallel.
subroutine bound_written_in_loop(a, n)
  implicit none
  integer :: n, i
  real :: a(100)
  !$omp target map(tofrom: a, n)
  do concurrent (i = 1:n)
    if (i == 1) n = 10
    a(i) = a(i) + 1
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPbound_written_in_loop
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:     host_eval
! CHECK-SAME:    map_entries(
! CHECK:           %[[N_DECL:.*]]:2 = hlfir.declare %{{.*}} {{.*}}uniq_name("_QFbound_written_in_loopEn")
! CHECK:           %[[N:.*]] = fir.load %[[N_DECL]]#0 : !fir.ref<i32>
! CHECK:           %[[UB:.*]] = fir.convert %[[N]] : (i32) -> index
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK:             omp.wsloop {
! CHECK-NEXT:          omp.loop_nest (%{{.*}}) : index = (%{{.*}}) to (%[[UB]]) inclusive step (%{{.*}}) {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! The upper bound is `size(b)` of an allocatable `b`, read from `b`'s
! descriptor, and an iteration reallocates `b`, which writes the descriptor.
subroutine allocatable_reallocated(b)
  implicit none
  real, allocatable :: b(:)
  integer :: i
  !$omp target map(tofrom: b)
  do concurrent (i = 1:size(b))
    if (i == 1) b = [1.0, 2.0]
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPallocatable_reallocated
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:     host_eval
! CHECK-SAME:    map_entries(
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK:             omp.wsloop {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! The upper bound `n` is read from a mapped variable the body never writes,
! but the body writes the loop's private copy of the LOCAL variable `t`.
! fir::AliasAnalysis does not classify the loop's LOCAL region arguments as
! separate storage here, so a store to the copy may alias `n`, and the pass
! falls back.
! TODO: this gets the teams nest once the alias analysis classifies the
! loop's LOCAL copies as separate storage (as allocations).
subroutine bound_with_local(a, n, t)
  implicit none
  integer :: n, i
  real :: a(100), t
  !$omp target map(tofrom: a) map(to: n, t)
  do concurrent (i = 1:n) local(t)
    t = a(i) * 2.0
    a(i) = t + 1.0
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPbound_with_local
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:     host_eval
! CHECK-SAME:    map_entries(
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK:             omp.wsloop private(
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! Same with a REDUCE variable: the body writes the loop's copy of `s`, which
! fir::AliasAnalysis does not classify as separate storage either.
! TODO: this gets the teams nest once the alias analysis treats REDUCE
! copies like LOCAL copies.
subroutine bound_with_reduce(a, n, s)
  implicit none
  integer :: n, i
  real :: a(100), s
  !$omp target map(to: a, n) map(tofrom: s)
  do concurrent (i = 1:n) reduce(+:s)
    s = s + a(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPbound_with_reduce
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:     host_eval
! CHECK-SAME:    map_entries(
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK:             omp.wsloop reduction(
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}

! The upper bound is `size(a)` of an assumed-shape dummy, read from the
! declaration of `a` in the target body. On the host, the bound would be
! computed from the host's declaration of `a`, found through the map's
! `var_ptr`; but for an assumed-shape dummy the map points at a temporary
! holding the descriptor, not at a declaration, so the bound cannot be
! computed on the host and the pass falls back.
! TODO: follow the stores into that temporary.
subroutine assumed_shape_size(a)
  implicit none
  real :: a(:)
  integer :: i
  !$omp target map(tofrom: a)
  do concurrent (i = 1:size(a))
    a(i) = real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPassumed_shape_size
! CHECK:         omp.target kernel_type(generic)
! CHECK-NOT:     host_eval
! CHECK-SAME:    map_entries(
! CHECK-NOT:       omp.teams
! CHECK:           omp.parallel {
! CHECK:             omp.wsloop {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    {{^ *}}}{{$}}
