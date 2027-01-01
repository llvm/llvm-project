! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s
! The copy that a VALUE dummy argument receives of an array with a !DIR$ ALIGN
! directive, or of a section of it, is aligned the same way. The copy is a
! temporary declared with hlfir.declare (its shape and length may be
! dynamic), and the value is stored into it as into any uninitialized
! temporary, not with an ordinary assignment. No other copy made for an
! argument is aligned: not the value of a parenthesized variable, of a
! vector-subscripted section or of any other expression.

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
    subroutine shape(x)
      real, value :: x(:)
    end subroutine
    subroutine chars(x)
      character(*), value :: x(10)
    end subroutine
    subroutine vc(x)
      character(2), value :: x(10)
    end subroutine
    subroutine vr(x)
      real, value :: x(20)
    end subroutine
  end interface
  type t
    integer, allocatable :: p(:)
  end type
contains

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
! CHECK: %[[WHOLE_ARG:.*]] = fir.convert %[[WHOLE_DECL]]#0
! CHECK: fir.call @_QPg(%[[WHOLE_ARG]])
! CHECK: hlfir.end_associate %[[WHOLE_DECL]]#0, %true
! CHECK: %[[SECTION:.*]] = fir.allocmem !fir.array<3xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[SECTION_DECL:.*]]:2 = hlfir.declare %[[SECTION]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[SECTION_DECL]]#0 temporary_lhs : !fir.box<!fir.array<3xf32>>, !fir.heap<!fir.array<3xf32>>
! CHECK: %[[SECTION_ARG:.*]] = fir.convert %[[SECTION_DECL]]#0
! CHECK: fir.call @_QPh(%[[SECTION_ARG]])
! CHECK: hlfir.end_associate %[[SECTION_DECL]]#0, %true

! An ASSOCIATE name of the whole array designates the array.
subroutine test_associate()
  !dir$ align(64) :: a
  real :: a(100)
  associate (b => a)
    call g(b)
  end associate
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_associate
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<100xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs : !fir.ref<!fir.array<100xf32>>, !fir.heap<!fir.array<100xf32>>
! CHECK: %[[COPY_ARG:.*]] = fir.convert %[[COPY_DECL]]#0
! CHECK: fir.call @_QPg(%[[COPY_ARG]])
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

! A section that ends in a substring range or a complex part is a section of
! the array.
subroutine test_substring_and_complex_part()
  !dir$ align(64) :: c, z
  character(8) :: c(10)
  complex :: z(20)
  call vc(c(:)(2:3))
  call vr(z%re)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_substring_and_complex_part
! CHECK: %[[CHARS:.*]] = fir.allocmem !fir.array<10x!fir.char<1,2>> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[CHARS_DECL:.*]]:2 = hlfir.declare %[[CHARS]](%{{.*}}) typeparams %{{.*}} uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[CHARS_DECL]]#0 temporary_lhs : !fir.box<!fir.array<10x!fir.char<1,2>>>, !fir.heap<!fir.array<10x!fir.char<1,2>>>
! CHECK: %[[CHARS_ADDR:.*]] = fir.convert %[[CHARS_DECL]]#0
! CHECK: %[[CHARS_ARG:.*]] = fir.emboxchar %[[CHARS_ADDR]],
! CHECK: fir.call @_QPvc(%[[CHARS_ARG]])
! CHECK: hlfir.end_associate %[[CHARS_DECL]]#0, %true
! CHECK: %[[PART:.*]] = fir.allocmem !fir.array<20xf32> <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[PART_DECL:.*]]:2 = hlfir.declare %[[PART]](%{{.*}}) uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[PART_DECL]]#0 temporary_lhs : !fir.box<!fir.array<20xf32>>, !fir.heap<!fir.array<20xf32>>
! CHECK: %[[PART_ARG:.*]] = fir.convert %[[PART_DECL]]#0
! CHECK: fir.call @_QPvr(%[[PART_ARG]])
! CHECK: hlfir.end_associate %[[PART_DECL]]#0, %true

subroutine test_dynamic_extent(n)
  integer :: n
  !dir$ align(64) :: b
  real :: b(n)
  call shape(b)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_dynamic_extent
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<?xf32>, %{{.*}} <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) uniq_name(".tmp") : {{.*}} -> (!fir.box<!fir.array<?xf32>>, !fir.heap<!fir.array<?xf32>>)
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs : !fir.box<!fir.array<?xf32>>, !fir.box<!fir.array<?xf32>>
! CHECK: fir.call @_QPshape(%[[COPY_DECL]]#0)
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

subroutine test_dynamic_length(n)
  integer :: n
  !dir$ align(64) :: c
  character(n) :: c(10)
  call chars(c)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_dynamic_length
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<10x!fir.char<1,?>>(%{{.*}} : i32) <{alignment = 64 : i64, bindc_name = ".tmp"
! CHECK: %[[COPY_DECL:.*]]:2 = hlfir.declare %[[COPY]](%{{.*}}) typeparams %{{.*}} uniq_name(".tmp")
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]]#0 temporary_lhs : !fir.box<!fir.array<10x!fir.char<1,?>>>, !fir.box<!fir.array<10x!fir.char<1,?>>>
! CHECK: %[[COPY_ADDR:.*]] = fir.convert %[[COPY_DECL]]#1
! CHECK: %[[COPY_ARG:.*]] = fir.emboxchar %[[COPY_ADDR]],
! CHECK: fir.call @_QPchars(%[[COPY_ARG]])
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
! CHECK: %[[COPY_ARG:.*]] = fir.convert %[[COPY_DECL]]#0
! CHECK: fir.call @_QPtake(%[[COPY_ARG]])
! CHECK: hlfir.end_associate %[[COPY_DECL]]#0, %true

! The copy of a scalar makes no alignment promise.
subroutine test_scalar()
  !dir$ align(64) :: s
  type(t) :: s
  interface
    subroutine take_scalar(x)
      import :: t
      type(t), value :: x
    end subroutine
  end interface
  call take_scalar(s)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_scalar
! CHECK: hlfir.declare %{{.*}}uniq_name("_QMalign_arg_copiesFtest_scalarEs")
! CHECK-NOT: alignment
! CHECK: %[[TEMP1:.*]]:3 = hlfir.associate %{{.*}} {adapt.valuebyref}
! CHECK-NOT: alignment
! CHECK: fir.call @_QPtake_scalar(%[[TEMP1]]#0)

! The value of a parenthesized variable is an expression value like any
! other: its temporary is not aligned, with or without the VALUE attribute.
subroutine test_parenthesized()
  !dir$ align(64) :: a
  real :: a(100)
  call f((a), 100)
  call g((a))
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_parenthesized
! CHECK: hlfir.declare %{{.*}}uniq_name("_QMalign_arg_copiesFtest_parenthesizedEa")
! CHECK-NOT: alignment
! CHECK: %[[TEMP1:.*]]:3 = hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<100xf32>
! CHECK-NOT: alignment
! CHECK: %[[TEMP1_ARG:.*]] = fir.convert %[[TEMP1]]#0
! CHECK: fir.call @_QPf(%[[TEMP1_ARG]],
! CHECK-NOT: alignment
! CHECK: %[[TEMP2:.*]]:3 = hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<100xf32>
! CHECK-NOT: alignment
! CHECK: fir.call @_QPg(%[[TEMP2]]#0)

! So is a vector-subscripted section.
subroutine test_vector_subscript()
  !dir$ align(64) :: a
  real :: a(100)
  call f(a([1, 3, 5]), 3)
  call h(a([1, 3, 5]))
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_vector_subscript
! CHECK: hlfir.declare %{{.*}}uniq_name("_QMalign_arg_copiesFtest_vector_subscriptEa")
! CHECK-NOT: alignment
! CHECK: %[[TEMP1:.*]]:3 = hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<3xf32>
! CHECK-NOT: alignment
! CHECK: %[[TEMP1_ARG:.*]] = fir.convert %[[TEMP1]]#0
! CHECK: fir.call @_QPf(%[[TEMP1_ARG]],
! CHECK-NOT: alignment
! CHECK: %[[TEMP2:.*]]:3 = hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<3xf32>
! CHECK-NOT: alignment
! CHECK: fir.call @_QPh(%[[TEMP2]]#0)

subroutine test_expression()
  !dir$ align(64) :: a
  real :: a(100)
  call f(a + 1.0, 100)
end subroutine
! CHECK-LABEL: func.func @_QMalign_arg_copiesPtest_expression
! CHECK: hlfir.declare %{{.*}}uniq_name("_QMalign_arg_copiesFtest_expressionEa")
! CHECK-NOT: alignment
! CHECK: %[[TEMP1:.*]]:3 = hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<100xf32>
! CHECK-NOT: alignment
! CHECK: %[[TEMP1_ARG:.*]] = fir.convert %[[TEMP1]]#0
! CHECK: fir.call @_QPf(%[[TEMP1_ARG]],

end module
