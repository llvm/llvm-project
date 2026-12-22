! RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s
! Default initializers of components of a parameterized derived type that use
! a derived type with constant type parameters, in a structure constructor and
! in an array constructor's type-spec, are lowered with their values.
module m
  type inner(k)
    integer, kind :: k
    integer(kind=k) :: n
  end type
  type outer(k)
    integer, kind :: k
    type(inner(2)) :: c = inner(2)(20)
    type(inner(2)) :: f(2) = [inner(2) :: inner(2)(50), inner(2)(60)]
  end type
  type(outer(4)) :: x
end module

! CHECK-LABEL: fir.global @_QMmEx : !fir.type<_QMmTouterK4{c:!fir.type<_QMmTinnerK2{n:i16}>,f:!fir.array<2x!fir.type<_QMmTinnerK2{n:i16}>>}> {
! CHECK: arith.constant 20 : i16
! CHECK: fir.field_index c,
! CHECK: arith.constant 50 : i16
! CHECK: arith.constant 60 : i16
! CHECK: fir.field_index f,
