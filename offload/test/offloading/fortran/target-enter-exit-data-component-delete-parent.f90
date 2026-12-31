! REQUIRES: flang, amdgpu
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=52 -O0
! RUN: env HSA_XNACK=0 %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=52 -O2
! RUN: env HSA_XNACK=0 %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=60 -O0
! RUN: env HSA_XNACK=0 %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=60 -O2
! RUN: env HSA_XNACK=0 %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"

! Disable automatic zero-copy on AMD APUs so the no-copy-back check uses
! distinct host and device storage.

! The component descriptor occupies the entire one-element array's record
! storage. Deleting the whole array therefore does not extend a partial map.
! Its implicit mapper must also delete the separate component allocation.
module delete_component_parent
  use omp_lib, only: omp_is_initial_device
  implicit none
  type :: item
    real, allocatable :: a(:)
  end type
contains
  subroutine enter_item(x)
    type(item) :: x
    !$omp target enter data map(to: x%a)
  end subroutine
end module

program test_delete_component_parent
  use delete_component_parent
  implicit none
  type(item), allocatable :: w(:)
  integer :: i
  logical :: on_host
  interface
    subroutine ompx_dump_mapping_tables() bind(c)
    end subroutine
  end interface

  allocate(w(1))
  allocate(w(1)%a(8))
  w(1)%a = 1.0
  call enter_item(w(1))
  !$omp target enter data map(to: w(1)%a)

  !$omp target map(present, tofrom: w(1)%a) map(from: on_host)
    on_host = omp_is_initial_device()
    do i = 1, 8
      w(1)%a(i) = 2.0
    end do
  !$omp end target
  if (on_host) stop 1

  ! Delete must remove both references without copying the allocation back.
  ! In 6.0 DELETE is a modifier, but its default map type is still STORAGE.
  !$omp target exit data map(delete: w)
  if (any(w(1)%a /= 1.0)) stop 2
  call ompx_dump_mapping_tables()
  deallocate(w)

  ! A larger array may also be deleted as a whole when its complete storage
  ! was mapped before the additional component entry.
  allocate(w(3))
  do i = 1, 3
    allocate(w(i)%a(8))
    w(i)%a = 1.0
  end do
  !$omp target enter data map(to: w)
  call enter_item(w(2))
  !$omp target exit data map(delete: w)
  call ompx_dump_mapping_tables()
  deallocate(w)
end program

! CHECK-COUNT-2: omptarget device {{[0-9]+}} info: OpenMP Host-Device pointer mappings table empty
