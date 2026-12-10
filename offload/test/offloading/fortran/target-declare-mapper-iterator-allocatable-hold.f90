! Offloading test checking ompx_hold on elements of an ALLOCATABLE component
! that a declare mapper maps with an iterator modifier. The storage block that
! groups the elements uses the hold reference count, as the elements do, so a
! dynamic delete inside the region does not unmap them.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_allocatable_hold
  use iso_c_binding, only: c_loc
  use omp_lib, only: omp_get_default_device, omp_target_is_present
  implicit none

  type :: vec_t
    integer, allocatable :: a(:)
    integer :: n
  end type vec_t

  !$omp declare mapper(m: vec_t :: v) &
  !$omp&  map(iterator(i = 1:v%n), ompx_hold, tofrom: v%a(i))

  type(vec_t), target :: x
  integer :: dev
  logical :: ok

  dev = omp_get_default_device()
  allocate(x%a(8))
  x%a = 1
  x%n = 4

  !$omp target data map(mapper(m), tofrom: x)
  !$omp target exit data map(delete: x%a(1:4))
  ok = omp_target_is_present(c_loc(x%a(1)), dev) /= 0
  ok = ok .and. (omp_target_is_present(c_loc(x%a(4)), dev) /= 0)
  !$omp end target data
  ok = ok .and. (omp_target_is_present(c_loc(x%a(1)), dev) == 0)

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
  end if
end program target_declare_mapper_iterator_allocatable_hold

! CHECK: Test passed!
