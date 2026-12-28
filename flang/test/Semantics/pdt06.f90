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

! A structure constructor without a type parameter list is parsed as a
! function reference; its type must also be instantiated in the instance.
module m2
  type leaf(k)
    integer, kind :: k
    integer(kind=k) :: v
  end type
  type mid(j)
    integer, kind :: j = 1
    type(leaf(2)) :: w = leaf(2)(7)
  end type
  type top(k)
    integer, kind :: k
    type(leaf(2)) :: q
    integer :: s = storage_size(mid())
  end type
  type(top(4)) :: y
end module

! An enclosing instantiation that is reached again through a POINTER
! component has been laid out and can be used.
module m3
  type a(k)
    integer, kind :: k
    integer(kind=k) :: v = 3
    type(b(k)), pointer :: p => null()
  end type
  type b(k)
    integer, kind :: k
    type(a(k)) :: q = a(k)(7)
    integer :: n = storage_size(a(k)(8))
  end type
  type(a(4)) :: z
end module

! A type named in a component's KIND expression is instantiated in the
! instance even when no instantiation of it exists yet, so that the KIND
! does not depend on earlier declarations.
module m4
  type leaf(k)
    integer, kind :: k
    integer(kind=k) :: v
  end type
  type sholder(k)
    integer, kind :: k
    integer(kind=merge(8, 4, storage_size(leaf(k)(1)) > 32)) :: n
  end type
  type aholder(k)
    integer, kind :: k
    integer(kind=merge(8, 4, storage_size([leaf(k)::]) > 32)) :: m
  end type
  type(sholder(8)) :: hs
  type(aholder(8)) :: ha
end module

!CHECK: DerivedType scope: size=32 alignment=8 instantiation of child(j=8_4,k=4_4)
!CHECK: g size=8 offset=16: ObjectEntity type: TYPE(inner(k=8_4)) init:inner(k=8_4)(n=70_8)
!CHECK: h size=2 offset=24: ObjectEntity type: TYPE(inner(k=2_4)) init:inner(k=2_4)(n=80_2)
!CHECK: DerivedType scope: size=16 alignment=4 instantiation of outer(k=4_4)
!CHECK: c size=2 offset=0: ObjectEntity type: TYPE(inner(k=2_4)) init:inner(k=2_4)(n=20_2)
!CHECK: d size=4 offset=4: ObjectEntity type: TYPE(inner(k=4_4)) init:inner(k=4_4)(n=30_4)
!CHECK: e size=2 offset=8: ObjectEntity type: TYPE(wrap) init:wrap(w=inner(k=2_4)(n=40_2))
!CHECK: f size=4 offset=10: ObjectEntity type: TYPE(inner(k=2_4)) shape: 1_8:2_8 init:[inner(k=2_4)::inner(k=2_4)(n=50_2),inner(k=2_4)(n=60_2)]
!CHECK: .di.mid.1.w, SAVE, TARGET (CompilerCreated, ReadOnly): ObjectEntity type: TYPE(leaf(k=2_4)) init:leaf(k=2_4)(v=7_2)
!CHECK: instantiation of top(k=4_4)
!CHECK: s size=4 offset=4: ObjectEntity type: INTEGER(4) init:16_4
!CHECK: instantiation of mid(j=1_4)
!CHECK: w size=2 offset=0: ObjectEntity type: TYPE(leaf(k=2_4)) init:leaf(k=2_4)(v=7_2)
!CHECK: instantiation of b(k=4_4)
!CHECK: n size=4 offset={{[0-9]+}}: ObjectEntity type: INTEGER(4) init:{{[1-9][0-9]*}}_4
!CHECK: q size={{[0-9]+}} offset=0: ObjectEntity type: TYPE(a(k=4_4)) init:a(k=4_4)(v=7_4,p=NULL())
!CHECK: instantiation of sholder(k=8_4)
!CHECK: n size=8 offset=0: ObjectEntity type: INTEGER(8)
!CHECK: instantiation of aholder(k=8_4)
!CHECK: m size=8 offset=0: ObjectEntity type: INTEGER(8)
