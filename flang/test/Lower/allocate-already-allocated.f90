! RUN: bbc -emit-hlfir %s -o - | FileCheck %s --check-prefixes=ALL,OFF
! RUN: bbc -emit-hlfir -fcheck-already-allocated %s -o - | FileCheck %s --check-prefixes=ALL,ON
! RUN: bbc -emit-hlfir -fcheck-already-allocated=false %s -o - | FileCheck %s --check-prefixes=ALL,OFF
! RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s --check-prefixes=ALL,OFF
! RUN: %flang_fc1 -emit-hlfir -fcheck-already-allocated %s -o - | FileCheck %s --check-prefixes=ALL,ON
! RUN: %flang_fc1 -emit-hlfir -fno-check-already-allocated %s -o - | FileCheck %s --check-prefixes=ALL,OFF

! Verify that the inlined allocation path checks the allocation status before
! allocating when -fcheck-already-allocated is given. The check is off by
! default, which is also what -fno-check-already-allocated selects.

! ALL-LABEL: func.func @_QPallocate_twice()
subroutine allocate_twice()
  integer, allocatable :: array(:)

  ! ON: %[[IS_NOT_ALLOCATED_1:.*]] = arith.cmpi eq
  ! ON: fir.assert %[[IS_NOT_ALLOCATED_1]], status, "The object 'array' is already allocated"
  ! OFF-NOT: fir.assert
  ! ALL: fir.allocmem
  allocate(array(5))

  ! ON: %[[IS_NOT_ALLOCATED_2:.*]] = arith.cmpi eq
  ! ON: fir.assert %[[IS_NOT_ALLOCATED_2]], status, "The object 'array' is already allocated"
  ! OFF-NOT: fir.assert
  ! ALL: fir.allocmem
  allocate(array(8))
  ! OFF-NOT: fir.assert
end subroutine

! For an allocatable component, the message names the component.
! ALL-LABEL: func.func @_QPallocate_component()
subroutine allocate_component()
  type t
    integer, allocatable :: comp(:)
  end type
  type(t) :: x

  ! ON: %[[IS_NOT_ALLOCATED_3:.*]] = arith.cmpi eq
  ! ON: fir.assert %[[IS_NOT_ALLOCATED_3]], status, "The component 'comp' is already allocated"
  ! OFF-NOT: fir.assert
  ! ALL: fir.allocmem
  allocate(x%comp(5))
  ! OFF-NOT: fir.assert
end subroutine
