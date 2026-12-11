! RUN: bbc -emit-hlfir -o - %s | FileCheck %s
! A copy that stands in for an array with a !DIR$ ALIGN directive at a call
! site is aligned the same way: the copy made for a parenthesized variable,
! for a VALUE dummy argument and for a vector-subscripted section. The copy
! is a temporary declared with hlfir.declare (its shape and length may be
! dynamic), and the value is stored into it as into any uninitialized
! temporary, not with an ordinary assignment.

module align_arg_copies
  interface
    subroutine f(x, m)
      integer :: m
      real :: x(m)
    end subroutine
    subroutine g(x)
      real, value :: x(100)
    end subroutine
    subroutine h(x)
      real, value :: x(3)
    end subroutine
    subroutine chars(x)
      character(*) :: x(10)
    end subroutine
  end interface
  type t
    integer, allocatable :: p(:)
  end type
contains

subroutine test_parenthesized()
  !dir$ align(64) :: a
  real :: a(100)
  call f((a), 100)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_parenthesized
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<100xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs : !hlfir.expr<100xf32>, !fir.heap<!fir.array<100xf32>>
! CHECK: fir.call @_QPf(
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

! A VALUE dummy argument receives a copy of the actual argument.
subroutine test_value()
  !dir$ align(64) :: a
  real :: a(100)
  call g(a)
  call h(a(1:5:2))
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_value
! CHECK: %[[WHOLE:.*]] = fir.allocmem !fir.array<100xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[WHOLE_DECL:.*]]:2 = hlfir.declare %[[WHOLE]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[WHOLE_DECL]]#0 temporary_lhs : !fir.ref<!fir.array<100xf32>>, !fir.heap<!fir.array<100xf32>>
! CHECK: fir.call @_QPg(
! CHECK: hlfir.end_associate %[[WHOLE_DECL]]#0, %true
! CHECK: %[[SECTION:.*]] = fir.allocmem !fir.array<3xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[SECTION_DECL:.*]]:2 = hlfir.declare %[[SECTION]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[SECTION_DECL]]#0 temporary_lhs : !fir.box<!fir.array<3xf32>>, !fir.heap<!fir.array<3xf32>>
! CHECK: fir.call @_QPh(
! CHECK: hlfir.end_associate %[[SECTION_DECL]]#0, %true

! A vector-subscripted section is an expression value, and it stands in for
! the array as well, with or without the VALUE attribute.
subroutine test_vector_subscript()
  !dir$ align(64) :: a
  real :: a(100)
  call f(a([1, 3, 5]), 3)
  call h(a([1, 3, 5]))
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_vector_subscript
! CHECK: %[[COPY1:.*]] = fir.allocmem !fir.array<3xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY1_DECL:.*]]:2 = hlfir.declare %[[COPY1]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY1_DECL]]#0 temporary_lhs : !hlfir.expr<3xf32>, !fir.heap<!fir.array<3xf32>>
! CHECK: fir.call @_QPf(
! CHECK: hlfir.end_associate %[[COPY1_DECL]]#0, %true
! CHECK: %[[COPY2:.*]] = fir.allocmem !fir.array<3xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY2_DECL:.*]]:2 = hlfir.declare %[[COPY2]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY2_DECL]]#0 temporary_lhs : !hlfir.expr<3xf32>, !fir.heap<!fir.array<3xf32>>
! CHECK: fir.call @_QPh(
! CHECK: hlfir.end_associate %[[COPY2_DECL]]#0, %true

subroutine test_dynamic_extent(n)
  integer :: n
  !dir$ align(64) :: b
  real :: b(n)
  call f((b), n)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_dynamic_extent
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<?xf32>, %{{.*}} <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) uniq_name(".tmp") : {{.*}} -> (!fir.box<!fir.array<?xf32>>, !fir.heap<!fir.array<?xf32>>)
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs : !hlfir.expr<?xf32>, !fir.box<!fir.array<?xf32>>
! CHECK: fir.call @_QPf(
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

subroutine test_dynamic_length(n)
  integer :: n
  !dir$ align(64) :: c
  character(n) :: c(10)
  call chars((c))
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_dynamic_length
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<10x!fir.char<1,?>>(%{{.*}} : i32) <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) typeparams %{{.*}} uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs : !hlfir.expr<10x!fir.char<1,?>>, !fir.box<!fir.array<10x!fir.char<1,?>>>
! CHECK: fir.call @_QPchars(
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

! A derived type with an allocatable component: an ordinary assignment into
! the uninitialized copy would be wrong.
subroutine test_derived()
  !dir$ align(64) :: d
  type(t) :: d(2)
  interface
    subroutine take(x)
      import :: t
      type(t), value :: x(2)
    end subroutine
  end interface
  call take(d)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_derived
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<2x!fir.type<_QMalign_arg_copiesTt{{.*}}>> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs :
! CHECK: fir.call @_QPtake(
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

! The value of any other expression makes no alignment promise.
subroutine test_expression()
  !dir$ align(64) :: a
  real :: a(100)
  call f(a + 1.0, 100)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_expression
! CHECK: hlfir.declare %{{.*}}uniq_name("_QMalign_arg_copiesFtest_expressionEa")
! CHECK-NOT: alignment
! CHECK: hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<100xf32>
! CHECK-NOT: alignment
! CHECK: fir.call @_QPf(

end module
