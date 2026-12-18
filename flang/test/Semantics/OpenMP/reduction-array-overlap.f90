! RUN: %python %S/../test_errors.py %s %flang_fc1 -fopenmp -fopenmp-version=50
! RUN: not %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=50 %s 2>&1 | FileCheck %s

subroutine partial_joined(a)
  integer :: a(4)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(4),a(1:2),a(2:3))
  !CHECK: reduction-array-overlap.f90:[[#@LINE-1]]:35: Previous selection is here
  !$omp end parallel
end subroutine

subroutine partial_split(a)
  integer :: a(3)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(1:2)) reduction(+:a(2:3))
  !$omp end parallel
end subroutine

subroutine partial_joined_reverse(a)
  integer :: a(3)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(2:3),a(1:2))
  !$omp end parallel
end subroutine

subroutine partial_split_reverse(a)
  integer :: a(3)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(2:3)) reduction(+:a(1:2))
  !$omp end parallel
end subroutine

subroutine full_joined(a)
  integer :: a(2)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(:),a(:))
  !$omp end parallel
end subroutine

subroutine full_split(a)
  integer :: a(2)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(:)) reduction(+:a(:))
  !$omp end parallel
end subroutine

subroutine whole_then_section(a)
  integer :: a(2)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a,a(:))
  !$omp end parallel
end subroutine

subroutine section_then_whole(a)
  integer :: a(2)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(:),a)
  !$omp end parallel
end subroutine

subroutine scalar_duplicate(x)
  integer :: x
  !ERROR: 'x' appears in more than one data-sharing clause on the same OpenMP directive
  !$omp parallel reduction(+:x,x)
  !$omp end parallel
end subroutine

subroutine distinct_arrays(a,b)
  integer :: a(2), b(2)
  !$omp parallel reduction(+:a(:),b(:))
  !$omp end parallel
end subroutine

subroutine disjoint_sections(a)
  integer :: a(4)
  !$omp parallel reduction(+:a(1:2),a(3:4))
  !$omp end parallel
end subroutine

subroutine rank_two_overlap(a)
  integer :: a(2,4)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(1:2,2:3),a(1:2,3:4))
  !$omp end parallel
end subroutine

subroutine rank_two_disjoint(a)
  integer :: a(2,4)
  !$omp parallel reduction(+:a(1:2,1:2),a(1:2,3:4))
  !$omp end parallel
end subroutine

subroutine omitted_overlap(a)
  integer :: a(5:8)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(:),a(7:8))
  !$omp end parallel
end subroutine

subroutine omitted_disjoint(a)
  integer :: a(5:8)
  !$omp parallel reduction(+:a(:6),a(7:))
  !$omp end parallel
end subroutine

subroutine dynamic_unknown(a,l,u,v,w)
  integer :: a(:), l, u, v, w
  !$omp parallel reduction(+:a(l:u),a(v:w))
  !$omp end parallel
end subroutine

subroutine possible_pointer_alias(p,q)
  integer, pointer :: p(:), q(:)
  !$omp parallel reduction(+:p(:),q(:))
  !$omp end parallel
end subroutine

subroutine assumed_shape(a)
  integer :: a(:)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a,a(1))
  !$omp end parallel
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(1:2),a)
  !$omp end parallel
end subroutine

subroutine element_and_section(a)
  integer :: a(3)
  !ERROR: REDUCTION list item selects storage already selected by another REDUCTION list item
  !$omp parallel reduction(+:a(2),a(1:2))
  !$omp end parallel
  !$omp parallel reduction(+:a(3),a(1:2))
  !$omp end parallel
end subroutine

subroutine whole_duplicate(a)
  integer :: a(2)
  !ERROR: 'a' appears in more than one data-sharing clause on the same OpenMP directive
  !$omp parallel reduction(+:a,a)
  !$omp end parallel
end subroutine

subroutine task_sections(a)
  integer :: a(4)
  !ERROR: TASK_REDUCTION list item selects storage already selected by another TASK_REDUCTION list item
  !$omp taskgroup task_reduction(+:a(1:2),a(2:3))
  !$omp end taskgroup
  !$omp taskgroup task_reduction(+:a(1:2),a(3:4))
  !ERROR: IN_REDUCTION list item selects storage already selected by another IN_REDUCTION list item
  !$omp task in_reduction(+:a(1:2)) in_reduction(+:a(2))
  !$omp end task
  !$omp task in_reduction(+:a(1:2),a(3:4))
  !$omp end task
  !$omp end taskgroup
end subroutine
