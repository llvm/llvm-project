! RUN: split-file %s %t
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/external-array.f90 2>&1 | \
! RUN:   FileCheck %t/external-array.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/external-member.f90 2>&1 | \
! RUN:   FileCheck %t/external-member.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/object-type.f90 2>&1 | \
! RUN:   FileCheck %t/object-type.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/section-parent.f90 2>&1 | \
! RUN:   FileCheck %t/section-parent.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/array-parent.f90 2>&1 | \
! RUN:   FileCheck %t/array-parent.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/nested-parent.f90 2>&1 | \
! RUN:   FileCheck %t/nested-parent.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/unreferenced-parent.f90 2>&1 | \
! RUN:   FileCheck %t/unreferenced-parent.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/unreferenced-external.f90 2>&1 | \
! RUN:   FileCheck %t/unreferenced-external.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/host-subscript.f90 2>&1 | \
! RUN:   FileCheck %t/host-subscript.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/host-range.f90 2>&1 | \
! RUN:   FileCheck %t/host-range.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/procedure-pointer.f90 2>&1 | \
! RUN:   FileCheck %t/procedure-pointer.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/parameter-subscript.f90 2>&1 | \
! RUN:   FileCheck %t/parameter-subscript.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/control-flow.f90 2>&1 | \
! RUN:   FileCheck %t/control-flow.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/intrinsic-range.f90 2>&1 | \
! RUN:   FileCheck %t/intrinsic-range.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/later-clause-external.f90 2>&1 | \
! RUN:   FileCheck %t/later-clause-external.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -o - %t/pointer-parent.f90 2>&1 | \
! RUN:   FileCheck %t/pointer-parent.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -o - %t/character-member.f90 2>&1 | \
! RUN:   FileCheck %t/character-member.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -o - %t/iterated-element-allocatable.f90 2>&1 | \
! RUN:   FileCheck %t/iterated-element-allocatable.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -o - %t/iterated-element-allocatable.f90 2>&1 | \
! RUN:   FileCheck %t/iterated-element-allocatable.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -fopenmp-is-target-device \
! RUN:   -o - %t/iterated-element-allocatable.f90 2>&1 | \
! RUN:   FileCheck %t/iterated-element-allocatable.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -o - %t/two-locators.f90 2>&1 | \
! RUN:   FileCheck %t/two-locators.f90
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fopenmp \
! RUN:   -fopenmp-version=52 -fopenmp-targets=amdgcn-amd-amdhsa \
! RUN:   -o - %t/polymorphic-component.f90 2>&1 | \
! RUN:   FileCheck %t/polymorphic-component.f90

! Unsupported iterator locators inside declare mapper.

!--- external-array.f90
! CHECK: not yet implemented: iterator modifier with locator outside
! CHECK-SAME: declare mapper variable

module declare_mapper_external_array
  integer :: tbl(100)
  type :: t
    real :: a(100)
  end type

  !$omp declare mapper(mm: t :: v) &
  !$omp& map(iterator(i = 1:100): v%a(i), tbl(i))
end module

!--- external-member.f90
! CHECK: not yet implemented: iterator modifier with derived type member map

module declare_mapper_external_member
  type :: t
    integer :: a(10)
  end type
  type(t) :: w

  !$omp declare mapper(m: t :: v) map(iterator(i = 1:10): w%a(i))
end module

!--- object-type.f90
! CHECK: not yet implemented: object type not supported by iterator modifier

module declare_mapper_iterator_object_type
  type :: t
    complex :: c(10)
  end type

  !$omp declare mapper(mm: t :: v) map(iterator(i = 1:10): v%c(i)%re)
end module

!--- section-parent.f90
! CHECK: not yet implemented: iterator modifier with array-valued parent

module declare_mapper_iterator_section_parent
  type :: inner_t
    integer :: a(2)
  end type
  type :: outer_t
    type(inner_t) :: p(1)
  end type

  !$omp declare mapper(m: outer_t :: v) map(iterator(i=1:1), to: v%p(1:1)%a(i))
end module

!--- array-parent.f90
! CHECK: not yet implemented: iterator modifier with array-valued parent

module declare_mapper_iterator_array_parent
  type :: inner_t
    integer :: a(2)
  end type
  type :: outer_t
    type(inner_t) :: p(1)
  end type

  !$omp declare mapper(m: outer_t :: v) map(iterator(i=1:1), to: v%p%a(i))
end module

!--- nested-parent.f90
! CHECK: not yet implemented: iterator modifier with array-valued parent

module declare_mapper_iterator_nested_parent
  type :: inner_t
    integer :: a(2)
  end type
  type :: middle_t
    type(inner_t) :: p(1)
  end type
  type :: outer_t
    type(middle_t) :: q(1)
  end type

  !$omp declare mapper(m: outer_t :: v) &
  !$omp& map(iterator(i=1:1), to: v%q(1:1)%p(1)%a(i))
end module

!--- unreferenced-parent.f90
! CHECK: not yet implemented: iterator modifier with array-valued parent

module declare_mapper_iterator_unreferenced_parent
  type :: inner_t
    integer :: a(2)
  end type
  type :: outer_t
    type(inner_t) :: p(1)
  end type

  !$omp declare mapper(m: outer_t :: v) map(iterator(i=1:1), to: v%p(1:1)%a(1))
end module

!--- unreferenced-external.f90
! CHECK: not yet implemented: iterator modifier with locator outside
! CHECK-SAME: declare mapper variable

module declare_mapper_iterator_unreferenced_external
  integer :: tbl(1)
  type :: t
    integer :: a(1)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:1), to: v%a(i), tbl(1))
end module

!--- host-subscript.f90
! CHECK: not yet implemented: iterator modifier with reference outside
! CHECK-SAME: declare mapper variable

subroutine declare_mapper_iterator_host_subscript(idx)
  integer, intent(in) :: idx(1)
  type :: t
    integer :: a(2)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:1), to: v%a(idx(i)))
end subroutine

!--- host-range.f90
! CHECK: not yet implemented: iterator modifier with reference outside
! CHECK-SAME: declare mapper variable

subroutine declare_mapper_iterator_host_range(n)
  integer, intent(in) :: n
  type :: t
    integer :: a(2)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=n:n), to: v%a(1+0*i))
end subroutine

!--- procedure-pointer.f90
! CHECK: not yet implemented: iterator modifier with reference outside
! CHECK-SAME: declare mapper variable

module declare_mapper_iterator_procedure_pointer
  abstract interface
    integer function ifn()
    end function
  end interface
  procedure(ifn), pointer :: pp
  type :: t
    integer :: a(4)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:pp()), to: v%a(i))
end module

!--- parameter-subscript.f90
! CHECK: not yet implemented: declare mapper using a value from outside the
! CHECK-SAME: mapper region

subroutine declare_mapper_iterator_parameter_subscript
  integer, parameter :: p(4) = [4, 3, 2, 1]
  type :: t
    integer :: a(4)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:2), to: v%a(p(i)))
end subroutine

!--- control-flow.f90
! CHECK: not yet implemented: declare mapper with control flow

subroutine declare_mapper_iterator_control_flow
  interface
    function extent() result(r)
      integer, allocatable :: r
    end function
  end interface
  type :: t
    integer :: a(4)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:extent()), to: v%a(i))
end subroutine

!--- intrinsic-range.f90
! CHECK: not yet implemented: declare mapper with control flow

subroutine declare_mapper_iterator_intrinsic_range
  type :: t
    integer :: b(4)
    integer :: a(10)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:maxval(v%b)), to: v%a(i))
end subroutine

!--- later-clause-external.f90
! CHECK: not yet implemented: iterator modifier with locator outside
! CHECK-SAME: declare mapper variable

module declare_mapper_iterator_later_clause_external
  integer :: tbl(1)
  type :: t
    integer :: a(1)
  end type

  !$omp declare mapper(m: t :: v) &
  !$omp& map(iterator(i=1:1), to: v%a(i)) map(to: tbl(1))
end module

!--- pointer-parent.f90
! A POINTER higher up the component path needs its own descriptor map and
! attach entry, with the elements attached through it.
! CHECK: not yet implemented: iterator modifier with ALLOCATABLE or POINTER
! CHECK-SAME: parent component in declare mapper

subroutine declare_mapper_iterator_pointer_parent
  type :: inner
    integer :: a(4)
  end type
  type :: t
    type(inner), pointer :: p
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:4), tofrom: v%p%a(i))
end subroutine

!--- character-member.f90
! Element offsets of CHARACTER arrays are computed without the character
! length, so the elements would map at the wrong addresses.
! CHECK: not yet implemented: iterator modifier with CHARACTER component in
! CHECK-SAME: declare mapper

subroutine declare_mapper_iterator_character_member
  type :: t
    character(len=5) :: c(4)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:4), tofrom: v%c(i))
end subroutine

!--- iterated-element-allocatable.f90
! Each iteration selects another element of v%s, and so another descriptor
! of a; the descriptor map and its attachment are made once for all
! iterations.
! CHECK: not yet implemented: iterator modifier with ALLOCATABLE or POINTER
! CHECK-SAME: component of an iterated array element in declare mapper

subroutine declare_mapper_iterator_iterated_element_allocatable
  type :: inner
    integer, allocatable :: a(:)
  end type
  type :: t
    type(inner) :: s(4)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:4), tofrom: v%s(i)%a(1:2))
end subroutine

!--- two-locators.f90
! The elements of each iterated locator get a parent and an attachment of
! their own, and the descriptor can point at one of them only.
! CHECK: not yet implemented: iterator modifier with more than one iterated
! CHECK-SAME: locator of an ALLOCATABLE or POINTER component in declare mapper

subroutine declare_mapper_iterator_two_locators
  type :: t
    integer, allocatable :: a(:)
  end type

  !$omp declare mapper(m: t :: v) &
  !$omp& map(iterator(i=1:2), tofrom: v%a(i)) map(iterator(j=5:6), to: v%a(j))
end subroutine

!--- polymorphic-component.f90
! The elements would be mapped with the size of the declared type, leaving out
! the components an extension of it adds.
! CHECK: not yet implemented: iterator modifier with polymorphic component in
! CHECK-SAME: declare mapper

subroutine declare_mapper_iterator_polymorphic_component
  type :: e
    integer :: k
  end type
  type :: t
    class(e), allocatable :: c(:)
  end type

  !$omp declare mapper(m: t :: v) map(iterator(i=1:4), tofrom: v%c(i))
end subroutine
