! REQUIRES: flang, amdgpu
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=52 -O0
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"
! RUN: %libomptarget-compile-fortran-generic -fopenmp-version=52 -O2
! RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic --implicit-check-not="Host Ptr"

! Rank remapping changes the parent descriptor, but not component storage.
! Exercise both enter/exit directions for allocatable and pointer components.
module pointer_component_mapping
  use omp_lib, only: omp_is_initial_device
  implicit none
  type :: item
    integer :: before = 123
    real, allocatable :: a(:)
    real, pointer :: p(:) => null()
    integer :: after = 456
  end type
contains
  subroutine enter_allocatable(x)
    type(item) :: x
    !$omp target enter data map(to: x%a)
  end subroutine

  subroutine exit_allocatable(x)
    type(item) :: x
    !$omp target exit data map(from: x%a)
  end subroutine

  subroutine enter_pointer(x)
    type(item) :: x
    !$omp target enter data map(to: x%p)
  end subroutine

  subroutine exit_pointer(x)
    type(item) :: x
    !$omp target exit data map(from: x%p)
  end subroutine
end module

program test_pointer_components
  use pointer_component_mapping
  implicit none
  type(item), allocatable, target :: storage(:, :)
  type(item), pointer :: w(:)
  integer :: i, mode
  logical :: on_host
  interface
    subroutine ompx_dump_mapping_tables() bind(c)
    end subroutine
  end interface

  allocate(storage(-1:0, 3:4))
  w(-2:1) => storage
  allocate(w(0)%a(-3:4), w(1)%p(-3:4))
  w(0)%a = 1.0
  w(1)%p = 1.0

  do mode = 1, 2
    if (mode == 1) then
      call enter_allocatable(storage(-1, 4))
    else
      !$omp target enter data map(to: w(0)%a)
    end if
    !$omp target map(present, tofrom: w(0)%a) map(from: on_host)
      on_host = omp_is_initial_device()
      do i = -3, 4
        w(0)%a(i) = w(0)%a(i) + 1.0
      end do
    !$omp end target
    if (on_host) stop 1
    if (mode == 1) then
      !$omp target exit data map(from: w(0)%a)
    else
      call exit_allocatable(storage(-1, 4))
    end if
    if (any(w(0)%a /= real(mode + 1))) stop 2
    call ompx_dump_mapping_tables()
  end do

  do mode = 1, 2
    if (mode == 1) then
      call enter_pointer(storage(0, 4))
    else
      !$omp target enter data map(to: w(1)%p)
    end if
    !$omp target map(present, tofrom: w(1)%p) map(from: on_host)
      on_host = omp_is_initial_device()
      do i = -3, 4
        w(1)%p(i) = w(1)%p(i) + 1.0
      end do
    !$omp end target
    if (on_host) stop 3
    if (mode == 1) then
      !$omp target exit data map(from: w(1)%p)
    else
      call exit_pointer(storage(0, 4))
    end if
    if (.not. associated(w(1)%p)) stop 4
    if (any(w(1)%p /= real(mode + 1))) stop 5
    call ompx_dump_mapping_tables()
  end do

  if (any(w%before /= 123) .or. any(w%after /= 456)) stop 6
  deallocate(w(0)%a, w(1)%p, storage)
end program

! CHECK-COUNT-4: omptarget device {{[0-9]+}} info: OpenMP Host-Device pointer mappings table empty
