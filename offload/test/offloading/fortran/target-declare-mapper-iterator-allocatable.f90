! Offloading test checking a declare mapper whose iterator modifier maps a
! section of the ALLOCATABLE component of each iterated element of an array
! component. Each iteration selects another descriptor, as OpenMP requires of
! list items that use an iterator; the section is mapped as the descriptor's
! pointee, and the descriptor, mapped with the variable, is attached to it. A
! kernel then reaches the elements through the descriptors. Rows outside the
! iterator's range and elements outside the section stay unmapped, and an
! empty range maps nothing.
! REQUIRES: flang, amdgpu

! RUN: %libomptarget-compile-fortran-run-and-check-generic

program target_declare_mapper_iterator_allocatable
  use iso_c_binding, only: c_loc
  use omp_lib, only: omp_get_default_device, omp_target_is_present
  implicit none

  type :: row_t
    integer, allocatable :: a(:)
  end type row_t
  type :: mat_t
    integer :: n
    type(row_t) :: r(4)
  end type mat_t

  !$omp declare mapper(m: mat_t :: v) map(to: v) &
  !$omp&  map(iterator(i = 1:v%n), tofrom: v%r(i)%a(1:3))

  type(mat_t), target :: x
  integer :: i, j, dev
  logical :: ok

  dev = omp_get_default_device()
  do i = 1, 4
    allocate(x%r(i)%a(5))
    x%r(i)%a = 0
  end do

  ! Rows 1:2: the kernel writes a(1:3) of each through its device descriptor.
  x%n = 2
  !$omp target map(mapper(m): x)
    do i = 1, x%n
      do j = 1, 3
        x%r(i)%a(j) = 10 * i + j
      end do
    end do
  !$omp end target

  ok = .true.
  do i = 1, 4
    do j = 1, 5
      if (i <= 2 .and. j <= 3) then
        if (x%r(i)%a(j) /= 10 * i + j) ok = .false.
      else
        if (x%r(i)%a(j) /= 0) ok = .false.
      end if
    end do
  end do

  ! enter/exit data: the mapped sections are device-present until released,
  ! the rest of the rows never are.
  !$omp target enter data map(mapper(m), to: x)
  ok = ok .and. (omp_target_is_present(c_loc(x%r(1)%a(1)), dev) /= 0)
  ok = ok .and. (omp_target_is_present(c_loc(x%r(2)%a(3)), dev) /= 0)
  ok = ok .and. (omp_target_is_present(c_loc(x%r(2)%a(4)), dev) == 0)
  ok = ok .and. (omp_target_is_present(c_loc(x%r(3)%a(1)), dev) == 0)
  !$omp target exit data map(mapper(m), release: x)
  ok = ok .and. (omp_target_is_present(c_loc(x%r(1)%a(1)), dev) == 0)

  ! Empty range: no section is mapped.
  x%n = 0
  !$omp target enter data map(mapper(m), to: x)
  ok = ok .and. (omp_target_is_present(c_loc(x%r(1)%a(1)), dev) == 0)
  !$omp target exit data map(mapper(m), release: x)

  if (ok) then
    print *, "Test passed!"
  else
    print *, "Test failed!"
    do i = 1, 4
      print *, x%r(i)%a
    end do
  end if
end program target_declare_mapper_iterator_allocatable

! CHECK: Test passed!
