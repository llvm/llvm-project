! The implicit data-mapping rules apply to the variables referenced in a target
! region. The clauses of the target construct itself are not part of the
! region: they are evaluated on the host when the target task is created, or
! name list items that the clause maps or privatizes itself. A variable that
! appears only there is not implicitly mapped. The clauses that a combined
! construct carries for its other leaf constructs are evaluated in the region.

!RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=52 %s -o - | FileCheck %s
!RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=52 -fopenmp-is-target-device %s -o - | FileCheck %s

!CHECK-LABEL: func.func @_QPdepend_only(
!CHECK-NOT:     omp.map.info {{.*}}name("q")
!CHECK-NOT:     omp.map.info {{.*}}name("s")
!CHECK-NOT:     omp.map.info {{.*}}name("j")
!CHECK:         omp.target {{.*}}depend(taskdependinout
!CHECK-NOT:     omp.map.info {{.*}}name("q")
!CHECK-NOT:     omp.map.info {{.*}}name("s")
!CHECK-NOT:     omp.map.info {{.*}}name("j")
!CHECK:         omp.target {{.*}}depend(taskdependinout
subroutine depend_only(a, n, j)
  integer :: n, i, j
  real(8) :: a(n)
  integer :: q(4), s
  !$omp target teams loop nowait depend(inout: q(j)) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp target teams loop nowait depend(inout: s) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + 1
  end do
  !$omp taskwait
end subroutine

!CHECK-LABEL: func.func @_QPhost_clauses(
!CHECK-NOT:     omp.map.info {{.*}}name("c")
!CHECK-NOT:     omp.map.info {{.*}}name("d")
!CHECK-NOT:     omp.map.info {{.*}}name("t")
!CHECK:         omp.target {{.*}}device({{.*}}) if({{.*}}) thread_limit(
subroutine host_clauses(a, c, d, t)
  real(8) :: a(8)
  logical :: c
  integer :: d, t
  !$omp target if(c) device(d) thread_limit(t) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target
end subroutine

! Still mapped when the region references the variable.
!CHECK-LABEL: func.func @_QPused_in_region(
!CHECK-DAG:     omp.map.info {{.*}}map_clauses(implicit, tofrom) capture(ByRef) {{.*}}name("q")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("d")
!CHECK:         omp.target {{.*}}depend(taskdependinout
subroutine used_in_region(a, n, d)
  integer :: n, i, d
  real(8) :: a(n)
  integer :: q(4)
  q = 1
  !$omp target teams loop nowait depend(inout: q(2)) device(d) map(tofrom: a)
  do i = 1, n
    a(i) = a(i) + q(2) + d
  end do
  !$omp taskwait
end subroutine

! An if clause with a directive-name-modifier applies to the construct it
! names: only the one for target is evaluated on the host.
!CHECK-LABEL: func.func @_QPif_modifiers(
!CHECK-NOT:     omp.map.info {{.*}}name("c1")
!CHECK:         omp.map.info {{.*}}capture(ByCopy) {{.*}}name("c2")
!CHECK-NOT:     omp.map.info {{.*}}name("c1")
!CHECK:         omp.target {{.*}}if(
!CHECK:           omp.parallel if(
subroutine if_modifiers(a, c1, c2)
  real(8) :: a(8)
  logical :: c1, c2
  !$omp target parallel if(target: c1) if(parallel: c2) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target parallel
end subroutine

! A clause of a combined construct that also applies to another leaf construct
! is evaluated in the region as well, so its variables are still mapped.
!CHECK-LABEL: func.func @_QPshared_with_leaf(
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("c")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("t")
!CHECK:         omp.target
subroutine shared_with_leaf(a, c, t)
  real(8) :: a(8)
  logical :: c
  integer :: t
  !$omp target teams if(c) thread_limit(t) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target teams
end subroutine

! So are the variables in the clauses of a construct nested in the region.
!CHECK-LABEL: func.func @_QPnested_task(
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("x")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("c")
!CHECK:         omp.target
!CHECK:           omp.task depend(taskdependinout
subroutine nested_task(a, n, c)
  integer :: n
  real(8) :: a(n)
  integer :: x
  logical :: c
  !$omp target map(tofrom: a)
  !$omp task depend(inout: x) if(c)
  a(1) = a(1) + 1
  !$omp end task
  !$omp end target
end subroutine

! The defaultmap clause governs the variables referenced in the region. It does
! not apply to these: defaultmap(none) does not require them to be mapped, and
! defaultmap(present) does not require them to be present on the device.
!CHECK-LABEL: func.func @_QPdefaultmap_none(
!CHECK-NOT:     omp.map.info {{.*}}name("c")
!CHECK-NOT:     omp.map.info {{.*}}name("d")
!CHECK-NOT:     omp.map.info {{.*}}name("q")
!CHECK:         omp.target {{.*}}depend(taskdependinout
subroutine defaultmap_none(a, c, d, q)
  real(8) :: a(8)
  logical :: c
  integer :: d, q(4)
  !$omp target if(c) device(d) depend(inout: q) defaultmap(none) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target
end subroutine

!CHECK-LABEL: func.func @_QPdefaultmap_present(
!CHECK-NOT:     omp.map.info {{.*}}name("q")
!CHECK:         omp.target {{.*}}depend(taskdependinout
subroutine defaultmap_present(a, q)
  real(8) :: a(8)
  integer :: q(4)
  !$omp target depend(inout: q) defaultmap(present: aggregate) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target
end subroutine

! The bounds of an array section in a map or has_device_addr clause are
! evaluated on the host too.
!CHECK-LABEL: func.func @_QPsection_bounds(
!CHECK-NOT:     omp.map.info {{.*}}name("lo")
!CHECK-NOT:     omp.map.info {{.*}}name("hi")
!CHECK-NOT:     omp.map.info {{.*}}name("k")
!CHECK:         omp.map.info {{.*}}map_clauses(tofrom) {{.*}}name("a(lo:hi)")
!CHECK-NOT:     omp.map.info {{.*}}name("lo")
!CHECK-NOT:     omp.map.info {{.*}}name("hi")
!CHECK-NOT:     omp.map.info {{.*}}name("k")
!CHECK:         omp.target
subroutine section_bounds(a, b, lo, hi, k)
  real(8) :: a(100)
  real(8), target :: b(100)
  integer :: lo, hi, k
  !$omp target map(tofrom: a(lo:hi)) has_device_addr(b(k))
  a(2) = a(2) + b(2)
  !$omp end target
end subroutine

! Still mapped when the region references the variable.
!CHECK-LABEL: func.func @_QPsection_bounds_used(
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("lo")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("hi")
!CHECK:         omp.target
subroutine section_bounds_used(a, lo, hi)
  real(8) :: a(100)
  integer :: lo, hi, i
  !$omp target map(tofrom: a(lo:hi))
  do i = lo, hi
    a(i) = a(i) + 1
  end do
  !$omp end target
end subroutine

! The privatization clauses of the target construct still take effect: they do
! not depend on the walk that collects the variables to map implicitly.
!CHECK-LABEL: func.func @_QPprivatized(
!CHECK:         omp.map.info {{.*}}capture(ByCopy) {{.*}}name("v")
!CHECK-NOT:     omp.map.info {{.*}}name("w")
!CHECK:         omp.target {{.*}}private(@{{.*}}v_firstprivate_i32 {{.*}}, @{{.*}}w_private_i32
subroutine privatized(a, v, w)
  real(8) :: a(8)
  integer :: v, w
  !$omp target map(tofrom: a) firstprivate(v) private(w)
  w = v
  a(1) = a(1) + w
  !$omp end target
end subroutine

! This holds when the region does not reference the privatized variable either.
!CHECK-LABEL: func.func @_QPprivatized_unused(
!CHECK-DAG:     omp.map.info {{.*}}map_clauses(to) capture(ByCopy) {{.*}}name("v")
!CHECK-DAG:     omp.map.info {{.*}}name("w")
!CHECK:         omp.target {{.*}}private(@{{.*}}v_firstprivate_i32 {{.*}}, @{{.*}}w_private_
subroutine privatized_unused(a, n, v, w)
  integer :: n, v
  real(8) :: a(8), w(n)
  !$omp target map(tofrom: a) firstprivate(v) private(w)
  a(1) = a(1) + 1
  !$omp end target
end subroutine

! With no scalar variable to map implicitly, defaultmap(firstprivate) has
! nothing to act on.
!CHECK-LABEL: func.func @_QPdefaultmap_firstprivate(
!CHECK-NOT:     omp.map.info {{.*}}name("c")
!CHECK-NOT:     omp.map.info {{.*}}name("d")
!CHECK:         omp.target {{.*}}device({{.*}}) if(
subroutine defaultmap_firstprivate(a, c, d)
  real(8) :: a(8)
  logical :: c
  integer :: d
  !$omp target if(c) device(d) defaultmap(firstprivate: scalar) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target
end subroutine

! A clause that a combined construct carries for another leaf construct only
! is evaluated in the region.
!CHECK-LABEL: func.func @_QPother_leaf(
!CHECK:         omp.map.info {{.*}}capture(ByCopy) {{.*}}name("n")
!CHECK:         omp.target
subroutine other_leaf(a, n)
  real(8) :: a(8)
  integer :: n
  !$omp target parallel num_threads(n) map(tofrom: a)
  a(1) = a(1) + 1
  !$omp end target parallel
end subroutine

! That includes the clauses and loop bounds that are evaluated on the host for
! the benefit of the other leaf constructs: the region still refers to them.
!CHECK-LABEL: func.func @_QPhost_evaluated(
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("nt")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("nth")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("lb")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("ub")
!CHECK-DAG:     omp.map.info {{.*}}capture(ByCopy) {{.*}}name("st")
!CHECK:         omp.target
subroutine host_evaluated(a, nt, nth, lb, ub, st)
  real(8) :: a(100)
  integer :: nt, nth, lb, ub, st, i
  !$omp target teams distribute parallel do num_teams(nt) num_threads(nth) map(tofrom: a)
  do i = lb, ub, st
    a(i) = a(i) + 1
  end do
end subroutine
