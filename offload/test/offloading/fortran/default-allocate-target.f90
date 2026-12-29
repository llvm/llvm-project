! Check that with -fopenmp-default-allocate=target, the storage of an
! ALLOCATABLE that is allocated by host code is placed in OpenMP device memory:
! it is written through a device pointer in a TARGET region and read back with
! omp_target_memcpy.
! REQUIRES: flang, amdgcn-amd-amdhsa

! RUN: %libomptarget-compile-fortran-generic -fopenmp-default-allocate=target
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

module kernels
  implicit none
contains
  subroutine fill(dptr, n)
    use iso_c_binding, only: c_ptr, c_f_pointer
    type(c_ptr) :: dptr
    integer :: n
    integer, pointer :: b(:)
    integer :: i

    !$omp target is_device_ptr(dptr)
      call c_f_pointer(dptr, b, [n])
      do i = 1, n
        b(i) = i
      end do
    !$omp end target
  end subroutine fill
end module kernels

program default_allocate_target
  use iso_c_binding, only: c_loc, c_size_t, c_sizeof
  use omp_lib, only: omp_target_memcpy, omp_get_initial_device, &
                     omp_get_default_device
  use kernels, only: fill
  implicit none
  integer, parameter :: n = 100
  integer, allocatable, target :: a(:)
  integer, target :: h(n)
  integer :: rc

  allocate(a(n))
  call fill(c_loc(a), n)
  rc = omp_target_memcpy(c_loc(h), c_loc(a), n * c_sizeof(h(1)), &
                         0_c_size_t, 0_c_size_t, omp_get_initial_device(), &
                         omp_get_default_device())
  deallocate(a)

  if (rc == 0 .and. sum(h) == n * (n + 1) / 2) then
    print '("PASS")'
  else
    print '("FAIL ", I0, 1X, I0)', rc, sum(h)
  end if
end program default_allocate_target

! CHECK: PASS
