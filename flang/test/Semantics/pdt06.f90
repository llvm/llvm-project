!RUN: %flang_fc1 -fdebug-dump-symbols %s 2>&1 | FileCheck %s
! A default initializer of a component in a parameterized derived type is
! analyzed again for each instantiation. A derived type with constant type
! parameters in a structure constructor or in an array constructor's type-spec
! must use its instantiation, so that the component values are kept.
module m
  type inner(k)
    integer, kind :: k
    integer(kind=k) :: n
  end type
  type wrap
    type(inner(2)) :: w
  end type
  type outer(k)
    integer, kind :: k
    type(inner(2)) :: c = inner(2)(20)
    type(inner(k)) :: d = inner(k)(30)
    type(wrap) :: e = wrap(inner(2)(40))
    type(inner(2)) :: f(2) = [inner(2) :: inner(2)(50), inner(2)(60)]
  end type
  type, extends(outer) :: child(j)
    integer, kind :: j
    type(inner(j)) :: g = inner(j)(70)
    type(inner(2)) :: h = inner(2)(80)
  end type
  type(child(4, 8)) :: x
end module

!CHECK: DerivedType scope: size=32 alignment=8 instantiation of child(j=8_4,k=4_4)
!CHECK: g size=8 offset=16: ObjectEntity type: TYPE(inner(k=8_4)) init:inner(k=8_4)(n=70_8)
!CHECK: h size=2 offset=24: ObjectEntity type: TYPE(inner(k=2_4)) init:inner(k=2_4)(n=80_2)
!CHECK: DerivedType scope: size=16 alignment=4 instantiation of outer(k=4_4)
!CHECK: c size=2 offset=0: ObjectEntity type: TYPE(inner(k=2_4)) init:inner(k=2_4)(n=20_2)
!CHECK: d size=4 offset=4: ObjectEntity type: TYPE(inner(k=4_4)) init:inner(k=4_4)(n=30_4)
!CHECK: e size=2 offset=8: ObjectEntity type: TYPE(wrap) init:wrap(w=inner(k=2_4)(n=40_2))
!CHECK: f size=4 offset=10: ObjectEntity type: TYPE(inner(k=2_4)) shape: 1_8:2_8 init:[inner(k=2_4)::inner(k=2_4)(n=50_2),inner(k=2_4)(n=60_2)]
