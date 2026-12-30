! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s

module acc_reduction_derived
  type :: single_real
    real :: value
  end type

  type :: mixed_t
    integer :: n
    real :: r
  end type

  type :: inner_t
    real :: x
  end type

  type :: outer_t
    type(inner_t) :: inner
    integer :: count
  end type

  type :: base_t
    real :: a
  end type

  type, extends(base_t) :: child_t
    integer :: b
  end type

  type :: array_member_t
    real :: arr(4)
  end type
contains
  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedPsingle_member
  subroutine single_member(s)
    type(single_real), intent(inout) :: s
    integer :: i
    ! CHECK: %[[COPYIN:.*]] = acc.copyin varPtr(%{{.*}} : !fir.ref<!fir.type<_QMacc_reduction_derivedTsingle_real{value:f32}>>) dataClause(acc_reduction) implicit(true) name("s")
    ! CHECK: acc.parallel combined(loop) dataOperands(%[[COPYIN]]
    ! CHECK: %[[SDECL:.*]]:2 = hlfir.declare %[[COPYIN]]
    ! CHECK: %[[DES:.*]] = hlfir.designate %[[SDECL]]#0{"value"}
    ! CHECK: %[[RED:.*]] = acc.reduction varPtr(%[[DES]] : !fir.ref<f32>) recipe(@reduction_add_ref_f32) name("s%value") -> !fir.ref<f32>
    ! CHECK: acc.loop combined(parallel) {{.*}} reduction(%[[RED]] : !fir.ref<f32>)
    ! CHECK: %[[MDECL:.*]]:2 = hlfir.declare %[[RED]] uniq_name("s%value")
    ! CHECK: fir.load %[[MDECL]]#0
    ! CHECK: hlfir.assign %{{.*}} to %[[MDECL]]#0
    !$acc parallel loop reduction(+:s)
    do i = 1, 100
      s%value = s%value + 1.0
    end do
  end subroutine

  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedPmixed_max
  subroutine mixed_max(m)
    type(mixed_t), intent(inout) :: m
    integer :: i
    ! CHECK: %[[DN:.*]] = hlfir.designate %{{.*}}#0{"n"}
    ! CHECK: %[[RN:.*]] = acc.reduction varPtr(%[[DN]] : !fir.ref<i32>) recipe(@reduction_maxs_ref_i32) name("m%n") -> !fir.ref<i32>
    ! CHECK: %[[DR:.*]] = hlfir.designate %{{.*}}#0{"r"}
    ! CHECK: %[[RR:.*]] = acc.reduction varPtr(%[[DR]] : !fir.ref<f32>) recipe(@reduction_max_ref_f32) name("m%r") -> !fir.ref<f32>
    ! CHECK: acc.loop combined(parallel) {{.*}} reduction(%[[RN]], %[[RR]] : !fir.ref<i32>, !fir.ref<f32>)
    !$acc parallel loop reduction(max:m)
    do i = 1, 10
      m%n = max(m%n, i)
      m%r = max(m%r, real(i))
    end do
  end subroutine

  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedPnested_type
  subroutine nested_type(o)
    type(outer_t), intent(inout) :: o
    integer :: i
    ! CHECK: %[[DINNER:.*]] = hlfir.designate %{{.*}}#0{"inner"}
    ! CHECK: %[[DX:.*]] = hlfir.designate %[[DINNER]]{"x"}
    ! CHECK: %[[RX:.*]] = acc.reduction varPtr(%[[DX]] : !fir.ref<f32>) recipe(@reduction_add_ref_f32) name("o%inner%x") -> !fir.ref<f32>
    ! CHECK: %[[DC:.*]] = hlfir.designate %{{.*}}#0{"count"}
    ! CHECK: %[[RC:.*]] = acc.reduction varPtr(%[[DC]] : !fir.ref<i32>) recipe(@reduction_add_ref_i32) name("o%count") -> !fir.ref<i32>
    ! CHECK: acc.loop combined(parallel) {{.*}} reduction(%[[RX]], %[[RC]] : !fir.ref<f32>, !fir.ref<i32>)
    !$acc parallel loop reduction(+:o)
    do i = 1, 10
      o%inner%x = o%inner%x + 1.0
      o%count = o%count + 1
    end do
  end subroutine

  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedPextended_type
  subroutine extended_type(c)
    type(child_t), intent(inout) :: c
    integer :: i
    ! CHECK: %[[DBASE:.*]] = hlfir.designate %{{.*}}#0{"base_t"}
    ! CHECK: %[[DA:.*]] = hlfir.designate %[[DBASE]]{"a"}
    ! CHECK: %[[RA:.*]] = acc.reduction varPtr(%[[DA]] : !fir.ref<f32>) recipe(@reduction_add_ref_f32) name("c%base_t%a") -> !fir.ref<f32>
    ! CHECK: %[[DB:.*]] = hlfir.designate %{{.*}}#0{"b"}
    ! CHECK: %[[RB:.*]] = acc.reduction varPtr(%[[DB]] : !fir.ref<i32>) recipe(@reduction_add_ref_i32) name("c%b") -> !fir.ref<i32>
    ! CHECK: acc.loop combined(parallel) {{.*}} reduction(%[[RA]], %[[RB]] : !fir.ref<f32>, !fir.ref<i32>)
    !$acc parallel loop reduction(+:c)
    do i = 1, 10
      c%a = c%a + 1.0
      c%b = c%b + 1
    end do
  end subroutine

  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedParray_member
  subroutine array_member(a)
    type(array_member_t), intent(inout) :: a
    integer :: i
    ! CHECK: %[[DARR:.*]] = hlfir.designate %{{.*}}#0{"arr"}
    ! CHECK: %[[RARR:.*]] = acc.reduction varPtr(%[[DARR]] : !fir.ref<!fir.array<4xf32>>) recipe(@reduction_add_ref_4xf32) name("a%arr") -> !fir.ref<!fir.array<4xf32>>
    ! CHECK: acc.loop combined(parallel) {{.*}} reduction(%[[RARR]] : !fir.ref<!fir.array<4xf32>>)
    !$acc parallel loop reduction(+:a)
    do i = 1, 10
      a%arr(1) = a%arr(1) + 1.0
    end do
  end subroutine

  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedPnested_constructs
  subroutine nested_constructs(s)
    type(single_real), intent(inout) :: s
    integer :: i
    ! CHECK: %[[D1:.*]] = hlfir.designate %{{.*}}#0{"value"}
    ! CHECK: %[[R1:.*]] = acc.reduction varPtr(%[[D1]] : !fir.ref<f32>) recipe(@reduction_add_ref_f32) name("s%value") -> !fir.ref<f32>
    ! CHECK: acc.parallel reduction(%[[R1]] : !fir.ref<f32>)
    ! CHECK: %[[PDECL:.*]]:2 = hlfir.declare %[[R1]] uniq_name("s%value")
    ! CHECK: %[[R2:.*]] = acc.reduction varPtr(%[[PDECL]]#0 : !fir.ref<f32>) recipe(@reduction_add_ref_f32) name("s%value") -> !fir.ref<f32>
    ! CHECK: acc.loop {{.*}} reduction(%[[R2]] : !fir.ref<f32>)
    ! CHECK: %[[LDECL:.*]]:2 = hlfir.declare %[[R2]] uniq_name("s%value")
    ! CHECK: fir.load %[[LDECL]]#0
    !$acc parallel reduction(+:s)
    !$acc loop reduction(+:s)
    do i = 1, 10
      s%value = s%value + 1.0
    end do
    !$acc end parallel
  end subroutine

  ! CHECK-LABEL: func.func @_QMacc_reduction_derivedPserial_construct
  subroutine serial_construct(s)
    type(single_real), intent(inout) :: s
    ! CHECK: %[[DS:.*]] = hlfir.designate %{{.*}}#0{"value"}
    ! CHECK: %[[RS:.*]] = acc.reduction varPtr(%[[DS]] : !fir.ref<f32>) recipe(@reduction_add_ref_f32) name("s%value") -> !fir.ref<f32>
    ! CHECK: acc.serial reduction(%[[RS]] : !fir.ref<f32>)
    !$acc serial reduction(+:s)
      s%value = s%value + 1.0
    !$acc end serial
  end subroutine
end module
