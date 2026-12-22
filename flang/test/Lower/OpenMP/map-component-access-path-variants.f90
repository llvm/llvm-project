! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=52 %s -o - | FileCheck %s
! RUN: bbc -emit-hlfir -fopenmp -fopenmp-version=52 %s -o - | FileCheck %s

module component_path_variants
  type :: pointer_item
    integer :: before
    real, pointer :: p(:)
  end type
  type :: arrays
    integer :: before
    real, allocatable :: a(:), b(:), c(:)
  end type
  type :: wrapper
    integer :: before
    type(arrays) :: b
  end type
contains
  ! A pointer array element must name the component's persistent storage,
  ! just like an allocatable array element or a scalar dummy argument.
  ! CHECK-LABEL: func.func @_QMcomponent_path_variantsPmap_pointer(
  ! CHECK-NOT: omp.map.info{{.*}}!fir.box<!fir.ptr<!fir.array<?x!fir.type
  ! CHECK: %[[P_ENTER:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<!fir.type<_QMcomponent_path_variantsTpointer_item
  ! CHECK-SAME: map_clauses(storage)
  ! CHECK-SAME: members({{.*}} : [1], [1, 0] :
  ! CHECK-SAME: partial_map(true)
  ! CHECK: omp.target_enter_data map_entries(%[[P_ENTER]]
  ! CHECK-NOT: omp.map.info{{.*}}!fir.box<!fir.ptr<!fir.array<?x!fir.type
  ! CHECK: %[[P_EXIT:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<!fir.type<_QMcomponent_path_variantsTpointer_item
  ! CHECK-SAME: map_clauses(storage)
  ! CHECK-SAME: members({{.*}} : [1], [1, 0] :
  ! CHECK-SAME: partial_map(true)
  ! CHECK: omp.target_exit_data map_entries(%[[P_EXIT]]
  subroutine map_pointer(w, i)
    type(pointer_item), pointer :: w(:)
    integer :: i
    !$omp target enter data map(to: w(i)%p)
    !$omp target exit data map(delete: w(i)%p)
  end subroutine

  ! Nested component indices must still be relative to the scalar record.
  ! CHECK-LABEL: func.func @_QMcomponent_path_variantsPmap_nested(
  ! CHECK-NOT: omp.map.info{{.*}}!fir.box<!fir.heap<!fir.array<?x!fir.type
  ! CHECK: %[[N_ENTER:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<!fir.type<_QMcomponent_path_variantsTwrapper
  ! CHECK-SAME: map_clauses(storage)
  ! CHECK-SAME: members({{.*}} : [1, 1], [1, 1, 0] :
  ! CHECK-SAME: partial_map(true)
  ! CHECK: omp.target_enter_data map_entries(%[[N_ENTER]]
  ! CHECK-NOT: omp.map.info{{.*}}!fir.box<!fir.heap<!fir.array<?x!fir.type
  ! CHECK: %[[N_EXIT:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<!fir.type<_QMcomponent_path_variantsTwrapper
  ! CHECK-SAME: map_clauses(storage)
  ! CHECK-SAME: members({{.*}} : [1, 1], [1, 1, 0] :
  ! CHECK-SAME: partial_map(true)
  ! CHECK: omp.target_exit_data map_entries(%[[N_EXIT]]
  subroutine map_nested(w, i)
    type(wrapper), allocatable :: w(:)
    integer :: i
    !$omp target enter data map(to: w(i)%b%a)
    !$omp target exit data map(delete: w(i)%b%a)
  end subroutine

  ! Several components of the same element share one partial parent map.
  ! CHECK-LABEL: func.func @_QMcomponent_path_variantsPmap_three(
  ! CHECK-NOT: omp.map.info{{.*}}!fir.box<!fir.heap<!fir.array<?x!fir.type
  ! CHECK: %[[T_ENTER:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<!fir.type<_QMcomponent_path_variantsTarrays
  ! CHECK-SAME: map_clauses(storage)
  ! CHECK-SAME: members({{.*}} : [1], [1, 0], [2], [2, 0], [3], [3, 0] :
  ! CHECK-SAME: partial_map(true)
  ! CHECK: omp.target_enter_data map_entries(%[[T_ENTER]]
  ! CHECK-NOT: omp.map.info{{.*}}!fir.box<!fir.heap<!fir.array<?x!fir.type
  ! CHECK: %[[T_EXIT:.*]] = omp.map.info var_ptr(%{{.*}} : !fir.ref<!fir.type<_QMcomponent_path_variantsTarrays
  ! CHECK-SAME: map_clauses(storage)
  ! CHECK-SAME: members({{.*}} : [1], [1, 0], [2], [2, 0], [3], [3, 0] :
  ! CHECK-SAME: partial_map(true)
  ! CHECK: omp.target_exit_data map_entries(%[[T_EXIT]]
  subroutine map_three(w, i)
    type(arrays), allocatable :: w(:)
    integer :: i
    !$omp target enter data map(to: w(i)%a, w(i)%b, w(i)%c)
    !$omp target exit data map(delete: w(i)%a, w(i)%b, w(i)%c)
  end subroutine
end module
