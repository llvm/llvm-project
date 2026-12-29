! REQUIRES: fortran-modules
! UNSUPPORTED: offload-cuda, system-windows
! RUN: split-file %s %t
! RUN: %clang %isysroot -std=c++17 -I"%include" -I"%S/../../include" -c %t/count.cpp -o %t/count.o
! RUN: %flang %isysroot -L"%libdir" %t/test.f90 %t/count.o -o %t/test
! RUN: %t/test scope
! RUN: %t/test assign
! RUN: %t/test control

! The first element needs no recursive destruction. The second and fourth
! have an allocation owned by the extension. Leave the third unallocated.
! Check the inner deallocations, not just the outer descriptor.
! https://github.com/llvm/llvm-project/issues/237012

!--- test.f90
program test
  implicit none
  type :: base
    integer :: tag = 0
  end type
  type :: payload
    integer, allocatable :: values(:)
  end type
  type, extends(base) :: child
    type(payload) :: p
  end type
  type :: holder
    class(base), allocatable :: item
  end type
  interface
    subroutine track(p) bind(c)
      type(*), intent(inout) :: p
    end subroutine
    subroutine check_frees() bind(c)
    end subroutine
  end interface
  character(8) :: mode

  call get_command_argument(1, mode)
  call exercise()
  call check_frees()
contains
  subroutine exercise()
    type(holder) :: a(4), empty(4)
    integer :: j
    allocate(base :: a(1)%item)
    do j = 2, 4, 2
      allocate(child :: a(j)%item)
      select type (x => a(j)%item)
      type is (child)
        allocate(x%p%values(8))
        call track(x%p)
      class default
        error stop 1
      end select
    end do
    select case (mode)
    case ('scope')
      return
    case ('assign')
      a = empty
    case ('control')
      deallocate(a(1)%item, a(2)%item, a(4)%item)
    case default
      error stop 2
    end select
    call check_frees()
  end subroutine
end program

!--- count.cpp
#include "flang-rt/runtime/descriptor.h"
#include <cstdio>
#include <cstdlib>

using namespace Fortran::runtime;

static int tracked;
static int released;

static void release(void *p) {
  ++released;
  std::free(p);
}

// The payload contains only the descriptor of its allocatable array.
extern "C" void track(Descriptor &values) {
  constexpr int slot{MAX_ALLOCATOR - 1};
  if (!values.IsAllocated() || values.rank() != 1 || values.Elements() != 8)
    std::abort();
  if (tracked++ == 0)
    allocatorRegistry.Register(slot, {MallocWrapper, release});
  values.SetAllocIdx(slot);
}

extern "C" void check_frees() {
  if (tracked != 2 || released != 2) {
    std::fprintf(stderr, "tracked=%d released=%d\n", tracked, released);
    std::exit(1);
  }
}
