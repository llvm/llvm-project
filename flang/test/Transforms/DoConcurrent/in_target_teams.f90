! Tests the conversion of a `do concurrent` loop that is already inside a
! user-written `!$omp target` region, when apart from the loop the region
! only contains variable declarations (and the code computing their shapes)
! and constants, and neither the loop's bounds nor the shapes of the arrays it
! uses read memory that the loop may write. (Reads of by-copy snapshots, e.g.
! the extents of explicit-shape dummies, and of variables the body provably
! does not write, e.g. a mapped `n`, are fine. A bound the loop may write
! gets the `parallel do` fallback; see in_target_fallback.f90.)
!
! With -fdo-concurrent-to-openmp=device, the pass must not create a new
! (nested) omp.target. Instead it emits the `teams distribute parallel do`
! nest inside the user's target region:
!   - no new omp.target and no new map_entries;
!   - the user's target becomes an SPMD kernel (`kernel_type(spmd)`) and is
!     marked omp.combined, as lowering does for `!$omp target` + nested
!     `!$omp teams distribute parallel do`, so that the target captures the
!     teams construct;
!   - privates go on omp.parallel, reductions on omp.teams and omp.wsloop,
!     where the wsloop reduces into the teams reduction block argument.
!
! The two modules differ only in where the loop bounds are computed, again
! as lowering does for the hand-written construct:
!   - host module (HOST): the bound computations are cloned before the
!     target and passed in as `host_eval` operands, which omp.loop_nest uses
!     directly (the kernel launch's trip count is computed from them);
!   - device module (DEVICE): no `host_eval`; the bound computations are
!     re-evaluated inside omp.parallel, before omp.distribute.
! Everything else is checked with the shared CHECK prefix.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -fdo-concurrent-to-openmp=device %s -o - \
! RUN: | FileCheck %s --check-prefixes=CHECK,HOST

! RUN: %flang_fc1 -triple amdgcn-amd-amdhsa -emit-hlfir -fopenmp \
! RUN:   -fopenmp-is-target-device -fdo-concurrent-to-openmp=device %s -o - \
! RUN: | FileCheck %s --check-prefixes=CHECK,DEVICE

! Constant bounds: the bound computations (converts of constants) are
! cloned before the target (host) or into omp.parallel, before
! omp.distribute (device), and the originals are erased, so only constants,
! shapes and declarations precede omp.teams.
subroutine constant_bounds(a)
  implicit none
  integer :: i
  real :: a(1000)
  !$omp target map(tofrom: a)
  do concurrent (i = 1:1000)
    a(i) = a(i) + 1
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPconstant_bounds
! HOST:          %[[C1:.*]] = arith.constant 1 : i32
! HOST-NEXT:     %[[H_LB:.*]] = fir.convert %[[C1]] : (i32) -> index
! HOST-NEXT:     %[[C1000:.*]] = arith.constant 1000 : i32
! HOST-NEXT:     %[[H_UB:.*]] = fir.convert %[[C1000]] : (i32) -> index
! HOST-NEXT:     %[[H_ST:.*]] = arith.constant 1 : index
! HOST-NEXT:     omp.target kernel_type(spmd) host_eval(%[[H_LB]] -> %[[LB:.*]], %[[H_UB]] -> %[[UB:.*]], %[[H_ST]] -> %[[ST:.*]] : index, index, index) map_entries(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK-SAME:    {
! CHECK:           hlfir.declare %{{.*}} {{.*}}uniq_name("_QFconstant_boundsEa")
! CHECK-NOT:       fir.load
! CHECK-NOT:       fir.alloca
! CHECK-NOT:       fir.convert
! CHECK-NOT:       omp.target
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! HOST-NOT:            fir.convert
! DEVICE:              %[[LB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[UB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[ST:.*]] = arith.constant 1 : index
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop {
! CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
! CHECK-NOT:       fir.do_concurrent
! CHECK:                 } {omp.composite}
! CHECK-NEXT:          } {omp.composite}
! CHECK:             } {omp.composite}
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! LOCAL and REDUCE inside the user's target.
subroutine with_local_and_reduce(a, s, t)
  implicit none
  integer :: i
  real :: a(100), s, t
  !$omp target map(to: a) map(tofrom: s) map(to: t)
  do concurrent (i = 1:100) local(t) reduce(+:s)
    t = a(i) * 2
    s = s + t
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPwith_local_and_reduce
! HOST:          omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %{{.*}} -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index) map_entries(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           %[[S:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFwith_local_and_reduceEs")
! CHECK:           %[[T:.*]]:2 = hlfir.declare %{{.*}} uniq_name("_QFwith_local_and_reduceEt")
! CHECK-NOT:       omp.target
! CHECK:           omp.teams reduction(@[[RED:.*]] %[[S]]#0 -> %[[TEAMS_S:.*]] : !fir.ref<f32>) {
! CHECK-NEXT:        omp.parallel private(@{{.*}}Et_private_f32.omp %[[T]]#0 -> %[[PRIV_T:.*]] : !fir.ref<f32>) {
! DEVICE:              %[[LB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[UB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[ST:.*]] = arith.constant 1 : index
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop reduction(@[[RED]] %[[TEAMS_S]] -> %[[WS_S:.*]] : !fir.ref<f32>) {
! CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
! CHECK:                     hlfir.declare %[[PRIV_T]] uniq_name("_QFwith_local_and_reduceEt")
! CHECK:                     hlfir.declare %[[WS_S]] uniq_name("_QFwith_local_and_reduceEs")
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! Explicit-shape dummy array `b(n)` that the loop does not use: the extent `n`
! is loaded in the target body only to build the shape of `b`'s declaration,
! and the load stays before omp.teams. (The loop would get the teams nest
! even if it used `b`; see explicit_shape_const_bounds.) `n` itself is not
! mapped: the region does not refer to it, and lowering passes the extent of
! `b` in as an implicit by-copy map.
subroutine explicit_shape_unused_by_loop(a, b, n)
  implicit none
  integer :: n, i
  real :: a(100), b(n)
  !$omp target map(tofrom: a, b)
  do concurrent (i = 1:100)
    a(i) = a(i) + real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPexplicit_shape_unused_by_loop
! HOST:          omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %{{.*}} -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index) map_entries(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           fir.load %arg{{[0-9]+}} : !fir.ref<i32>
! CHECK:           hlfir.declare %{{.*}}(%{{.*}}) {{.*}}uniq_name("_QFexplicit_shape_unused_by_loopEb")
! CHECK-NOT:       fir.load
! CHECK-NOT:       omp.target
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! DEVICE:              %[[LB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[UB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[ST:.*]] = arith.constant 1 : index
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop {
! CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}


! Explicit-shape dummy array with constant loop bounds, used by the loop. The
! extent of `a` is loaded in the target body to build its declaration, which
! stays before omp.teams. `n` is not mapped, as a user would write it: the
! region does not refer to `n`. Lowering passes the extent (the value of `n`
! taken on entry to the subroutine) into the region as an implicit by-copy
! map, and the target body loads it from that block argument. Nothing can
! write that snapshot, so every thread may read it, and the loop gets the
! teams nest. The load, the shape and the declaration stay before omp.teams;
! the bounds are handled as for constant_bounds.
subroutine explicit_shape_const_bounds(a, n)
  implicit none
  integer :: n, i
  real :: a(n)
  !$omp target map(tofrom: a)
  do concurrent (i = 1:100)
    a(i) = a(i) + real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPexplicit_shape_const_bounds
! CHECK:         %[[SNAP:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy)
! HOST:          omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %{{.*}} -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index) map_entries(%{{.*}} -> %[[A_ARG:.*]], %[[SNAP]] -> %[[SNAP_ARG:.*]] : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
! DEVICE:        omp.target kernel_type(spmd) map_entries(%{{.*}} -> %[[A_ARG:.*]], %[[SNAP]] -> %[[SNAP_ARG:.*]] : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
! CHECK-NEXT:      %[[EXT:.*]] = fir.load %[[SNAP_ARG]] : !fir.ref<i32>
! CHECK:           %[[SHAPE:.*]] = fir.shape %{{.*}} : (index) -> !fir.shape<1>
! CHECK-NEXT:      %[[A:.*]]:2 = hlfir.declare %[[A_ARG]](%[[SHAPE]]) uniq_name("_QFexplicit_shape_const_boundsEa")
! CHECK-NEXT:      omp.teams {
! CHECK-NEXT:        omp.parallel {
! DEVICE:              %[[LB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[UB:.*]] = fir.convert %{{.*}} : (i32) -> index
! DEVICE:              %[[ST:.*]] = arith.constant 1 : index
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop {
! CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%[[LB]]) to (%[[UB]]) inclusive step (%[[ST]]) {
! CHECK:                     hlfir.designate %[[A]]#0
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}


! The upper bound is `size(a)` of an explicit-shape dummy `a(n)`. Lowering
! computes it from the extent of `a`, which is read from the by-copy snapshot
! of `n` taken on entry to the subroutine (an implicit `capture(ByCopy)` map),
! not from `n` itself. The loop cannot write the snapshot, so the bound may be
! re-evaluated by every thread, and the loop gets the teams nest:
!   - host: the bound computation is cloned before the target, reading the
!     host-side snapshot, and passed in as `host_eval`;
!   - device: every thread reloads the snapshot inside omp.parallel.
subroutine explicit_shape_size_bound(a, n)
  implicit none
  integer :: n, i
  real :: a(n)
  !$omp target map(tofrom: a)
  do concurrent (i = 1:size(a))
    a(i) = real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPexplicit_shape_size_bound
! CHECK:         %[[SNAP:.*]] = omp.map.info var_ptr(%[[SNAP_TMP:.*]] : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy)
! HOST-NEXT:     fir.load %[[SNAP_TMP]] : !fir.ref<i32>
! HOST:          fir.convert %{{.*}} : (i64) -> i32
! HOST-NEXT:     %[[H_UB:.*]] = fir.convert %{{.*}} : (i32) -> index
! HOST-NEXT:     %{{.*}} = arith.constant 1 : index
! HOST-NEXT:     omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %[[H_UB]] -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index) map_entries(%{{.*}} -> %[[A_ARG:.*]], %[[SNAP]] -> %[[SNAP_ARG:.*]] : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
! DEVICE-NEXT:   omp.target kernel_type(spmd) map_entries(%{{.*}} -> %[[A_ARG:.*]], %[[SNAP]] -> %[[SNAP_ARG:.*]] : !fir.ref<!fir.array<?xf32>>, !fir.ref<i32>) {
! CHECK-NEXT:      fir.load %[[SNAP_ARG]] : !fir.ref<i32>
! CHECK:           hlfir.declare %[[A_ARG]](%{{.*}}) uniq_name("_QFexplicit_shape_size_boundEa")
! CHECK-NEXT:      omp.teams {
! CHECK-NEXT:        omp.parallel {
! HOST-NOT:            fir.load %[[SNAP_ARG]]
! DEVICE:              fir.load %[[SNAP_ARG]] : !fir.ref<i32>
! DEVICE:              fir.convert %{{.*}} : (i64) -> i32
! DEVICE-NEXT:         %[[UB:.*]] = fir.convert %{{.*}} : (i32) -> index
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop {
! CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%{{.*}}) to (%[[UB]]) inclusive step (%{{.*}}) {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! Same with `ubound(a, 1)`, which lowering also computes from the extent.
subroutine explicit_shape_ubound_bound(a, n)
  implicit none
  integer :: n, i
  real :: a(n)
  !$omp target map(tofrom: a)
  do concurrent (i = 1:ubound(a, 1))
    a(i) = real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPexplicit_shape_ubound_bound
! HOST:          omp.target kernel_type(spmd) host_eval(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! CHECK:               omp.distribute {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! The upper bound is read from a mapped variable `n` that the body never
! writes. The alias analysis proves that the body's stores (to elements of
! `a`) cannot modify `n`, so every thread may re-read it:
!   - host: the bound is computed before the target from the host's own
!     declaration of `n` (the op defining the map's `var_ptr`), and passed in
!     as `host_eval`;
!   - device: every thread loads `n` inside omp.parallel, through the
!     target-side declaration.
subroutine bound_from_mapped_var(a, n)
  implicit none
  integer :: n, i
  real :: a(100)
  !$omp target map(tofrom: a) map(to: n)
  do concurrent (i = 1:n)
    a(i) = a(i) + 1
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPbound_from_mapped_var
! CHECK:         %[[H_N:.*]]:2 = hlfir.declare %{{.*}}uniq_name("_QFbound_from_mapped_varEn")
! CHECK:         %[[N_MAP:.*]] = omp.map.info var_ptr(%[[H_N]]#1 : !fir.ref<i32>, i32) map_clauses(to) capture(ByRef) name("n")
! HOST:          %[[H_NV:.*]] = fir.load %[[H_N]]#0 : !fir.ref<i32>
! HOST-NEXT:     %[[H_UB:.*]] = fir.convert %[[H_NV]] : (i32) -> index
! HOST:          omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[LB:.*]], %[[H_UB]] -> %[[UB:.*]], %{{.*}} -> %[[ST:.*]] : index, index, index)
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! CHECK-SAME:    %[[N_MAP]] -> %[[N_ARG:[a-z0-9]+]]
! CHECK:           %[[D_N:.*]]:2 = hlfir.declare %[[N_ARG]] uniq_name("_QFbound_from_mapped_varEn")
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! HOST-NOT:            fir.load %[[D_N]]
! DEVICE:              %[[NV:.*]] = fir.load %[[D_N]]#0 : !fir.ref<i32>
! DEVICE-NEXT:         %[[UB:.*]] = fir.convert %[[NV]] : (i32) -> index
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop {
! CHECK-NEXT:              omp.loop_nest (%{{.*}}) : index = (%{{.*}}) to (%[[UB]]) inclusive step (%{{.*}}) {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! Same, with `n` not mapped by the user: lowering maps it implicitly, by copy.
! The bound is still read through `n`'s declaration in the target, and the
! body does not write `n`.
subroutine implicit_bound(a, n)
  implicit none
  integer :: n, i
  real :: a(100)
  !$omp target map(tofrom: a)
  do concurrent (i = 1:n)
    a(i) = real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPimplicit_bound
! CHECK:         %[[H_N:.*]]:2 = hlfir.declare %{{.*}}uniq_name("_QFimplicit_boundEn")
! CHECK:         omp.map.info var_ptr(%[[H_N]]#1 : !fir.ref<i32>, i32) map_clauses(implicit) capture(ByCopy) name("n")
! HOST:          fir.load %[[H_N]]#0 : !fir.ref<i32>
! HOST:          omp.target kernel_type(spmd) host_eval(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! DEVICE:              fir.load %{{.*}}#0 : !fir.ref<i32>
! CHECK:               omp.distribute {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! An explicit-shape dummy `a(n)` with the bound read from the mapped `n`.
! The extent of `a` comes from the by-copy snapshot of `n`, the bound from
! `n` itself; the body writes only elements of `a`.
subroutine explicit_shape_dummy(a, n)
  implicit none
  integer :: n, i
  real :: a(n)
  !$omp target map(tofrom: a) map(to: n)
  do concurrent (i = 1:n)
    a(i) = a(i) + real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPexplicit_shape_dummy
! HOST:          omp.target kernel_type(spmd) host_eval(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           hlfir.declare %{{.*}}uniq_name("_QFexplicit_shape_dummyEa")
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! CHECK:               omp.distribute {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! The upper bound is `size(b)` of an allocatable `b`, read from `b`'s
! descriptor. The body writes elements of `b`, which the alias analysis
! distinguishes from the descriptor, so the loop gets the teams nest. On the
! host, the bound is computed from the host's descriptor of `b`.
subroutine allocatable_size(b)
  implicit none
  real, allocatable :: b(:)
  integer :: i
  !$omp target map(tofrom: b)
  do concurrent (i = 1:size(b))
    b(i) = real(i)
  end do
  !$omp end target
end subroutine

! CHECK-LABEL: func.func @_QPallocatable_size
! CHECK:         %[[H_B:.*]]:2 = hlfir.declare %{{.*}}uniq_name("_QFallocatable_sizeEb") fortran_attrs<allocatable>
! HOST:          fir.load %[[H_B]]#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
! HOST:          omp.target kernel_type(spmd) host_eval(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel {
! DEVICE:              %[[BOX:.*]] = fir.load %{{.*}}#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<?xf32>>>>
! DEVICE:              fir.box_dims %[[BOX]], %{{.*}}
! CHECK:               omp.distribute {
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}

! The upper bound `n` is read from a mapped variable the body never writes,
! and the body writes the loop's private copy of the LOCAL variable `t`. The
! alias analysis classifies LOCAL copies as separate storage (allocations),
! so the store to `t` does not alias `n` and the loop gets the teams nest,
! with `t` privatized on omp.parallel.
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
! HOST:          omp.target kernel_type(spmd) host_eval(
! DEVICE:        omp.target kernel_type(spmd)
! DEVICE-NOT:    host_eval
! DEVICE-SAME:   map_entries(
! CHECK:           omp.teams {
! CHECK-NEXT:        omp.parallel private(@{{.*}}Et_private_f32.omp %{{.*}} -> %{{.*}} : !fir.ref<f32>) {
! DEVICE:              fir.load %{{.*}}#0 : !fir.ref<i32>
! CHECK:               omp.distribute {
! CHECK-NEXT:            omp.wsloop {
! CHECK-NEXT:              omp.loop_nest
! CHECK:           } {omp.combined}
! CHECK:           omp.terminator
! CHECK-NEXT:    } {omp.combined}
