! REQUIRES: flang, amdgpu
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=52 -O0
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=52 -O2
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"

! Test nested component paths and several components of one array element.
! All siblings are entered together before any is used on the device.
module nested_component_mapping
  use omp_lib, only: omp_is_initial_device
  implicit none
  type :: arrays
    integer :: before = 123
    real, allocatable :: a(:), b(:), c(:)
    integer :: after = 456
  end type
  type :: wrapper
    integer :: before = 789
    type(arrays) :: b
    integer :: after = 987
  end type
contains
  subroutine enter_nested(x)
    type(wrapper) :: x
    !$omp target enter data map(to: x%b%a)
  end subroutine

  subroutine exit_nested(x)
    type(wrapper) :: x
    !$omp target exit data map(from: x%b%a)
  end subroutine

  subroutine enter_three(x)
    type(arrays) :: x
    !$omp target enter data map(to: x%a, x%b, x%c)
  end subroutine

  subroutine exit_three(x)
    type(arrays) :: x
    !$omp target exit data map(from: x%a, x%b, x%c)
  end subroutine
end module

program test_nested_components
  use nested_component_mapping
  implicit none
  type(wrapper), allocatable :: w(:)
  type(arrays), allocatable :: v(:)
  integer :: i, mode
  logical :: on_host
  interface
    subroutine ompx_dump_mapping_tables() bind(c)
    end subroutine
  end interface

  allocate(w(2), v(2))
  allocate(w(2)%b%a(8), v(2)%a(8), v(2)%b(8), v(2)%c(8))
  w(2)%b%a = 1.0
  v(2)%a = 1.0
  v(2)%b = 2.0
  v(2)%c = 3.0

  do mode = 1, 2
    if (mode == 1) then
      call enter_nested(w(2))
    else
      !$omp target enter data map(to: w(2)%b%a)
    end if
    !$omp target map(present, tofrom: w(2)%b%a) map(from: on_host)
      on_host = omp_is_initial_device()
      do i = 1, 8
        w(2)%b%a(i) = w(2)%b%a(i) + 1.0
      end do
    !$omp end target
    if (on_host) stop 1
    if (mode == 1) then
      !$omp target exit data map(from: w(2)%b%a)
    else
      call exit_nested(w(2))
    end if
    if (any(w(2)%b%a /= real(mode + 1))) stop 2
    call ompx_dump_mapping_tables()
  end do

  do mode = 1, 2
    if (mode == 1) then
      call enter_three(v(2))
    else
      !$omp target enter data map(to: v(2)%a, v(2)%b, v(2)%c)
    end if
    !$omp target map(present, tofrom: v(2)%a, v(2)%b, v(2)%c) map(from: on_host)
      on_host = omp_is_initial_device()
      do i = 1, 8
        v(2)%a(i) = v(2)%a(i) + 1.0
        v(2)%b(i) = v(2)%b(i) + 2.0
        v(2)%c(i) = v(2)%c(i) + 3.0
      end do
    !$omp end target
    if (on_host) stop 3
    if (mode == 1) then
      !$omp target exit data map(from: v(2)%a, v(2)%b, v(2)%c)
    else
      call exit_three(v(2))
    end if
    if (any(v(2)%a /= real(mode + 1))) stop 4
    if (any(v(2)%b /= real(2 * (mode + 1)))) stop 5
    if (any(v(2)%c /= real(3 * (mode + 1)))) stop 6
    call ompx_dump_mapping_tables()
  end do

  if (w(2)%before /= 789 .or. w(2)%after /= 987) stop 7
  if (w(2)%b%before /= 123 .or. w(2)%b%after /= 456) stop 8
  if (v(2)%before /= 123 .or. v(2)%after /= 456) stop 9
  deallocate(w, v)
end program

! CHECK-COUNT-4: omptarget device {{[0-9]+}} info: OpenMP Host-Device pointer mappings table empty
