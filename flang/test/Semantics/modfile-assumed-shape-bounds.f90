! RUN: %python %S/test_modfile.py %s %flang_fc1
! Test mod-file generation for F2023 assumed-shape lower bounds using rank-1
! integer arrays (AssumedShapeBoundsSpec / RankOneBoundElement).
!
! An assumed-shape array has only lower bounds; its upper bounds are assumed
! and written as a bare `:`.  A constant bounds array is folded into
! per-dimension constant lower bounds when the entity is declared; a
! non-constant one is stored per dimension as a RankOneBoundElement.  Either
! way the writer writes the declared whole-array form back (`a(base:)`), so the
! declaration is read back as an AssumedShapeBoundsSpec and the synthetic %ROBE
! debug spelling never reaches a mod file.
!
! No inquiry on such an array carries a raw element into another entity's
! declaration either: the upper bounds are assumed, so UBOUND, SIZE and SHAPE
! come from the descriptor, and LBOUND(a,dim) folds only when the declared
! lower bound is the constant 1.  LBOUND is 1 for an empty dimension and an
! assumed-shape dimension can never be proven nonempty, so any other lower
! bound leaves the inquiry intact.

! Rank-1 dummy as assumed-shape lower bounds
module m1
contains
subroutine sub1(lbs, a)
  integer, intent(in) :: lbs(3)
  real :: a(lbs:)
end subroutine
end module

!Expect: m1.mod
!module m1
!contains
!subroutine sub1(lbs,a)
!integer(4),intent(in)::lbs(1_8:3_8)
!real(4)::a(__builtin_int(lbs,kind=8):)
!end
!end

! Elementwise arithmetic (multiply) lower bounds -> 2_4*lbs stays inside the
! conversion
module m2
contains
subroutine sub2(lbs, a)
  integer, intent(in) :: lbs(2)
  real :: a(2*lbs:)
end subroutine
end module

!Expect: m2.mod
!module m2
!contains
!subroutine sub2(lbs,a)
!integer(4),intent(in)::lbs(1_8:2_8)
!real(4)::a(__builtin_int(2_4*lbs,kind=8):)
!end
!end

! PARAMETER rank-1 array lower bounds -> folds to a constant array constructor
module mparam
  integer, parameter :: dims(3) = [5, 10, 15]
contains
  subroutine s(a)
    real :: a(dims:)
  end subroutine
end module

!Expect: mparam.mod
!module mparam
!integer(4),parameter::dims(1_8:3_8)=[INTEGER(4)::5_4,10_4,15_4]
!contains
!subroutine s(a)
!real(4)::a([INTEGER(8)::5_8,10_8,15_8]:)
!end
!end

! Elementwise arithmetic (add) lower bounds -> reduces to n+1_4
module marith_add
contains
  subroutine s(n, a)
    integer, intent(in) :: n(2)
    real :: a(n+1:)
  end subroutine
end module

!Expect: marith_add.mod
!module marith_add
!contains
!subroutine s(n,a)
!integer(4),intent(in)::n(1_8:2_8)
!real(4)::a(__builtin_int(n+1_4,kind=8):)
!end
!end

! Explicit kind conversion base int(n,4) -> nested conversion
module mkindconv
contains
  subroutine s(n, a)
    integer(8), intent(in) :: n(2)
    real :: a(int(n,4):)
  end subroutine
end module

!Expect: mkindconv.mod
!module mkindconv
!contains
!subroutine s(n,a)
!integer(8),intent(in)::n(1_8:2_8)
!real(4)::a(__builtin_int(__builtin_int(n,kind=4),kind=8):)
!end
!end

! Array SECTION base n(1:2) -> section survives as a subscript triplet
module msection
contains
  subroutine s(n, a)
    integer, intent(in) :: n(4)
    real :: a(n(1:2):)
  end subroutine
end module

!Expect: msection.mod
!module msection
!contains
!subroutine s(n,a)
!integer(4),intent(in)::n(1_8:4_8)
!real(4)::a(__builtin_int(n(1_8:2_8:1_8),kind=8):)
!end
!end

! Vector-subscripted array base n(idx)
module mvecsub
contains
  subroutine s(n, idx, a)
    integer, intent(in) :: n(4)
    integer, intent(in) :: idx(2)
    real :: a(n(idx):)
  end subroutine
end module

!Expect: mvecsub.mod
!module mvecsub
!contains
!subroutine s(n,idx,a)
!integer(4),intent(in)::n(1_8:4_8)
!integer(4),intent(in)::idx(1_8:2_8)
!real(4)::a(__builtin_int(n(__builtin_int(idx,kind=8)),kind=8):)
!end
!end

! Array CONSTRUCTOR base [n(1),n(2)]
module marrcons
contains
  subroutine s(n, a)
    integer, intent(in) :: n(2)
    real :: a([n(1), n(2)]:)
  end subroutine
end module

!Expect: marrcons.mod
!module marrcons
!contains
!subroutine s(n,a)
!integer(4),intent(in)::n(1_8:2_8)
!real(4)::a([INTEGER(8)::__builtin_int(n(1_8),kind=8),__builtin_int(n(2_8),kind=8)]:)
!end
!end

! Elemental INTRINSIC base abs(n)
module melemintrin
contains
  subroutine s(n, a)
    integer, intent(in) :: n(2)
    real :: a(abs(n):)
  end subroutine
end module

!Expect: melemintrin.mod
!module melemintrin
!contains
!subroutine s(n,a)
!integer(4),intent(in)::n(1_8:2_8)
!real(4)::a(__builtin_int(abs(n),kind=8):)
!end
!end

! Array CONSTRUCTOR with an IMPLIED-DO base [(n(i),i=1,2)]
module mimplieddo
contains
  subroutine s(n, a)
    integer, intent(in) :: n(4)
    real :: a([(n(i), i=1,2)]:)
  end subroutine
end module

!Expect: mimplieddo.mod
!module mimplieddo
!contains
!subroutine s(n,a)
!integer(4),intent(in)::n(1_8:4_8)
!real(4)::a(__builtin_int([INTEGER(4)::(n(__builtin_int(__builtin_int(i,kind=4),kind=8)),INTEGER(8)::i=1_8,2_8,1_8)],kind=8):)
!end
!end

! Elemental intrinsic with a non-integer array arg -> merge(n,m,c)
module mmerge
contains
  subroutine s(n, m, c, a)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real :: a(merge(n, m, c):)
  end subroutine
end module

!Expect: mmerge.mod
!module mmerge
!contains
!subroutine s(n,m,c,a)
!integer(4),intent(in)::n(1_8:2_8)
!integer(4),intent(in)::m(1_8:2_8)
!logical(4),intent(in)::c(1_8:2_8)
!real(4)::a(__builtin_int(merge(n,m,c),kind=8):)
!end
!end

! User/specification FUNCTION result base gb()
module muserfunc
contains
  pure function gb() result(r)
    integer :: r(2)
    r = [3, 4]
  end function
  subroutine s(a)
    real :: a(gb():)
  end subroutine
end module

!Expect: muserfunc.mod
!module muserfunc
!contains
!pure function gb() result(r)
!integer(4)::r(1_8:2_8)
!end
!subroutine s(a)
!real(4)::a(__builtin_int(gb(),kind=8):)
!end
!end

! Whole array COMPONENT base x%c
module mcomp
  type t
    integer :: c(2)
  end type
contains
  subroutine s(x, a)
    type(t), intent(in) :: x
    real :: a(x%c:)
  end subroutine
end module

!Expect: mcomp.mod
!module mcomp
!type::t
!integer(4)::c(1_8:2_8)
!end type
!contains
!subroutine s(x,a)
!type(t),intent(in)::x
!real(4)::a(__builtin_int(x%c,kind=8):)
!end
!end

! Scalar COMPONENT of an array parent base x%c (parent x(2))
module mcompparent
  type t
    integer :: c
  end type
contains
  subroutine s(x, a)
    type(t), intent(in) :: x(2)
    real :: a(x%c:)
  end subroutine
end module

!Expect: mcompparent.mod
!module mcompparent
!type::t
!integer(4)::c
!end type
!contains
!subroutine s(x,a)
!type(t),intent(in)::x(1_8:2_8)
!real(4)::a(__builtin_int(x%c,kind=8):)
!end
!end

! Zero-size bounds array in an entity-decl declares a scalar, overriding the
! DIMENSION attribute's array-spec.
module mzero
contains
  subroutine s(z)
    integer, dimension(5) :: z([integer ::]:)
  end subroutine
end module

!Expect: mzero.mod
!module mzero
!contains
!subroutine s(z)
!integer(4)::z
!end
!end

! The lower bounds may come from a DIMENSION attribute, shared by every
! entity-decl, or from a DIMENSION statement.
module mdimattr
contains
  subroutine s(n, a, b, c)
    integer, intent(in) :: n(2)
    real, dimension(n:) :: a, b
    real :: c
    dimension c([3, 4]:)
  end subroutine
end module

!Expect: mdimattr.mod
!module mdimattr
!contains
!subroutine s(n,a,b,c)
!integer(4),intent(in)::n(1_8:2_8)
!real(4)::a(__builtin_int(n,kind=8):)
!real(4)::b(__builtin_int(n,kind=8):)
!real(4)::c([INTEGER(8)::3_8,4_8]:)
!end
!end

! A PARAMETER base is folded and written back as a constant array; a module
! variable or a dummy base is written back as the base itself.
module mfold
  integer, parameter :: lbs_fold(2) = [0, 3]
  integer :: lbs(2) = [0, 3]
contains
  subroutine s(n, a_fold, a_modvar, a_dummy)
    integer, intent(in) :: n(2)
    real, intent(inout) :: a_fold(lbs_fold:)
    real, intent(inout) :: a_modvar(lbs:)
    real, intent(inout) :: a_dummy(n:)
  end subroutine
end module

!Expect: mfold.mod
!module mfold
!integer(4),parameter::lbs_fold(1_8:2_8)=[INTEGER(4)::0_4,3_4]
!integer(4)::lbs(1_8:2_8)
!contains
!subroutine s(n,a_fold,a_modvar,a_dummy)
!integer(4),intent(in)::n(1_8:2_8)
!real(4),intent(inout)::a_fold([INTEGER(8)::0_8,3_8]:)
!real(4),intent(inout)::a_modvar(__builtin_int(lbs,kind=8):)
!real(4),intent(inout)::a_dummy(__builtin_int(n,kind=8):)
!end
!end

! A polymorphic dummy and an unlimited polymorphic dummy.
module mpoly
  type t
    integer :: lb(2)
  end type
contains
  subroutine s(x, a, u)
    type(t), intent(in) :: x
    class(t), intent(in) :: a(x%lb:)
    class(*), intent(in) :: u(x%lb+1:)
  end subroutine
end module

!Expect: mpoly.mod
!module mpoly
!type::t
!integer(4)::lb(1_8:2_8)
!end type
!contains
!subroutine s(x,a,u)
!type(t),intent(in)::x
!class(t),intent(in)::a(__builtin_int(x%lb,kind=8):)
!class(*),intent(in)::u(__builtin_int(x%lb+1_4,kind=8):)
!end
!end

! An interface body.
module miface
  interface
    subroutine ext(n, a)
      integer, intent(in) :: n(3)
      real :: a(n:)
    end subroutine
  end interface
end module

!Expect: miface.mod
!module miface
!interface
!subroutine ext(n,a)
!integer(4),intent(in)::n(1_8:3_8)
!real(4)::a(__builtin_int(n,kind=8):)
!end
!end interface
!end

! Inquiry-valued base, constant: lbound() WITHOUT dim= is rank-1, so it is a
! bounds base (with dim= it would be scalar, i.e. an ordinary lower-bound-spec
! that never reaches this feature at all).  Here it folds to the constant [1],
! so the subsequent lbound(a,1) folds to 1 -- see mlbconstfold for why a
! declared lower bound of exactly 1 folds without proving the dimension
! nonempty.
module minqconst
contains
  subroutine s(a, b)
    real :: a(lbound([1,2]):)
    real :: b(lbound(a,1):)
    b(1) = 1.0
  end subroutine
end module

!Expect: minqconst.mod
!module minqconst
!contains
!subroutine s(a,b)
!real(4)::a([INTEGER(8)::1_8]:)
!real(4)::b(1_8:)
!end
!end

! Same base spelling, but not constant: lbound(x) on an assumed-shape x folds
! to an array constructor of per-dimension descriptor inquiries rather than to
! constants, so nothing about a's lower bound is known at compile time and the
! subsequent lbound(a,1) stays a live inquiry.
module minqdyn
contains
  subroutine s(x, a, b)
    real :: x(:,:)
    real :: a(lbound(x):)
    real :: b(lbound(a,1):)
    b(1) = 1.0
  end subroutine
end module

!Expect: minqdyn.mod
!module minqdyn
!contains
!subroutine s(x,a,b)
!real(4)::x(:,:)
!real(4)::a([INTEGER(8)::lbound(x,dim=1,kind=8),lbound(x,dim=2,kind=8)]:)
!real(4)::b(__builtin_int(lbound(a,1_4),kind=8):)
!end
!end

! An inquiry into a non-constant assumed-shape lower bound: lbound(a,dim) stays
! an inquiry, so no raw rank-1 bound element is embedded in b's bound (contrast
! ubound() of an explicit-shape array, which folds to the declared bound).
module mlbinquiry
contains
  subroutine s(lbs, a, b)
    integer, intent(in) :: lbs(2)
    real :: a(lbs:)
    real :: b(lbound(a,2):)
    b(1) = 1.0
  end subroutine
end module

!Expect: mlbinquiry.mod
!module mlbinquiry
!contains
!subroutine s(lbs,a,b)
!integer(4),intent(in)::lbs(1_8:2_8)
!real(4)::a(__builtin_int(lbs,kind=8):)
!real(4)::b(__builtin_int(lbound(a,2_4),kind=8):)
!end
!end

! The same inquiries with a PARAMETER (compile-time constant) base whose first
! element is 1.  The constant base is folded into per-dimension constant lower
! bounds at declaration, so lbound(a,1) folds to 1 exactly as it would for
! a(1:,5:).  lbound(a,2) does not fold: the dimension cannot be proven nonempty
! and LBOUND is 1, not 5, for an empty dimension.
!
! b and c declare the same two lower bounds by the two routes and agree on
! which of them folds.  b is an assumed-shape-spec-list, written one dimension
! at a time.  c is a rank-1 array constructor, written back whole with the
! folded element in place.
!
! d is the whole-array inquiry.  Without DIM= every dimension must fold for
! the result to fold, so lbound(a) stays an inquiry and is written back as the
! base.  e is its counterpart: every lower bound of a2 is 1, so lbound(a2)
! folds to [1,1].
module mlbconstfold
contains
  subroutine s(a, a2, b, c, d, e)
    integer, parameter :: lbs(2) = [1, 5]
    integer, parameter :: lbs_1s(2) = [1,1]
    real :: a(lbs:)
    real :: a2(lbs_1s:)
    real :: b(lbound(a,1):, lbound(a,2):)
    real :: c([lbound(a,1), lbound(a,2)]:)
    real :: d(lbound(a):)
    real :: e(lbound(a2):)
    b(1,5) = 1.0
  end subroutine
end module

!Expect: mlbconstfold.mod
!module mlbconstfold
!contains
!subroutine s(a,a2,b,c,d,e)
!real(4)::a([INTEGER(8)::1_8,5_8]:)
!real(4)::a2([INTEGER(8)::1_8,1_8]:)
!real(4)::b(1_8:,__builtin_int(lbound(a,2_4),kind=8):)
!real(4)::c([INTEGER(8)::1_8,__builtin_int(lbound(a,2_4),kind=8)]:)
!real(4)::d(__builtin_int(lbound(a),kind=8):)
!real(4)::e([INTEGER(8)::1_8,1_8]:)
!end
!end

! An irreducible base (elemental merge() with a LOGICAL mask, which element
! extraction does not distribute into) plus a bound inquiry on the resulting
! array.  For an explicit-shape array, ubound(a,2) folds to the surviving
! element (see mmergefallback in modfile-explicit-shape-bounds.f90); here
! lbound(a,2) stays an inquiry.
module mmergefallback
contains
  subroutine s(n, m, c, a, b)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real :: a(merge(n, m, c):)
    real :: b(lbound(a,2):)
    b(1) = 1.0
  end subroutine
end module

!Expect: mmergefallback.mod
!module mmergefallback
!contains
!subroutine s(n,m,c,a,b)
!integer(4),intent(in)::n(1_8:2_8)
!integer(4),intent(in)::m(1_8:2_8)
!logical(4),intent(in)::c(1_8:2_8)
!real(4)::a(__builtin_int(merge(n,m,c),kind=8):)
!real(4)::b(__builtin_int(lbound(a,2_4),kind=8):)
!end
!end

!===============================================================================
! Inquiry functions WITHOUT a DIM argument
!
! lbound(a)/ubound(a) with no DIM are themselves rank-1 integer arrays, so they
! are assumed-shape lower-bounds bases in their own right: b and d become rank-2
! arrays.  Neither folds for a non-constant base, so each is written back as
! the inquiry.  size(a) with no DIM is a scalar, so e is an ordinary rank-1
! assumed-shape array with a plain scalar lower bound.
!===============================================================================
module mnodim
contains
  subroutine s(n, a, b, d, e)
    integer, intent(in) :: n(2)
    real :: a(n:)
    real :: b(lbound(a):)
    real :: d(ubound(a):)
    real :: e(size(a):)
  end subroutine
end module

!Expect: mnodim.mod
!module mnodim
!contains
!subroutine s(n,a,b,d,e)
!integer(4),intent(in)::n(1_8:2_8)
!real(4)::a(__builtin_int(n,kind=8):)
!real(4)::b(__builtin_int(lbound(a),kind=8):)
!real(4)::d(__builtin_int(ubound(a),kind=8):)
!real(4)::e(__builtin_int(__builtin_int(size(a,dim=1,kind=8)*size(a,dim=2,kind=8),kind=4),kind=8):)
!end
!end

!===============================================================================
! Extent-aggregating inquiries over an irreducible (merge) base
!
! The upper bounds of an assumed-shape array are assumed, so its extents come
! from the descriptor and never embed the declared lower bounds: shape(a),
! size(a), sizeof(a), and size(a,2) all fold to descriptor inquiries.
! ubound(a,2) is lbound(a,2)+size(a,2)-1, and lbound(a,2) does not fold, so it
! stays an inquiry.
!===============================================================================
module maggreg
contains
  subroutine s(n, m, c, a, bshape, bsizedim, bsize, bbytes, bub)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real :: a(merge(n, m, c):)
    real :: bshape(shape(a))
    real :: bsizedim(size(a, 2))
    real :: bsize(size(a))
    real :: bbytes(sizeof(a))
    real :: bub(ubound(a, 2))
  end subroutine
end module

!Expect: maggreg.mod
!module maggreg
!contains
!subroutine s(n,m,c,a,bshape,bsizedim,bsize,bbytes,bub)
!integer(4),intent(in)::n(1_8:2_8)
!integer(4),intent(in)::m(1_8:2_8)
!logical(4),intent(in)::c(1_8:2_8)
!real(4)::a(__builtin_int(merge(n,m,c),kind=8):)
!real(4)::bshape(1_8:[INTEGER(8)::size(a,dim=1,kind=8),size(a,dim=2,kind=8)])
!real(4)::bsizedim(1_8:size(a,dim=2,kind=8))
!real(4)::bsize(1_8:__builtin_int(__builtin_int(size(a,dim=1,kind=8)*size(a,dim=2,kind=8),kind=4),kind=8))
!real(4)::bbytes(1_8:4_8*size(a,dim=1,kind=8)*size(a,dim=2,kind=8))
!real(4)::bub(1_8:__builtin_int(ubound(a,2_4),kind=8))
!end
!end

! With a constant base of all ones the lower bounds are known to be 1 whatever
! the extents, so ubound(a,2) is size(a,2) and ubound(a) is shape(a).
module maggregones
contains
  subroutine s(a, bub, bubs)
    real :: a([1, 1]:)
    real :: bub(ubound(a, 2))
    real :: bubs(ubound(a))
  end subroutine
end module

!Expect: maggregones.mod
!module maggregones
!contains
!subroutine s(a,bub,bubs)
!real(4)::a([INTEGER(8)::1_8,1_8]:)
!real(4)::bub(1_8:size(a,dim=2,kind=8))
!real(4)::bubs(1_8:[INTEGER(8)::size(a,dim=1,kind=8),size(a,dim=2,kind=8)])
!end
!end

!===============================================================================
! UBOUND through the shape-derived path, and array sections
!
! ubound(transpose(a),DIM) and ubound((a)) take their bounds from the operand's
! shape, which for an assumed-shape array holds only descriptor inquiries.  A
! section with an omitted lower subscript starts at the declared lower bound,
! which is not known to be the actual one (the dimension may be empty), so
! inquiries on it stay intact.
!===============================================================================
module mshapepath
contains
  subroutine s(n, m, c, a, b, d, e, f, g)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real :: a(merge(n, m, c):)
    real :: b(ubound(transpose(a), 1))
    real :: d(ubound((a)))
    real :: e(size(a(:5, :5), 2))
    real :: f(ubound(a(:5, :5), 2))
    real :: g(shape(a(:5, :5)))
  end subroutine
end module

!Expect: mshapepath.mod
!module mshapepath
!contains
!subroutine s(n,m,c,a,b,d,e,f,g)
!integer(4),intent(in)::n(1_8:2_8)
!integer(4),intent(in)::m(1_8:2_8)
!logical(4),intent(in)::c(1_8:2_8)
!real(4)::a(__builtin_int(merge(n,m,c),kind=8):)
!real(4)::b(1_8:size(a,dim=2,kind=8))
!real(4)::d(1_8:[INTEGER(8)::size(a,dim=1,kind=8),size(a,dim=2,kind=8)])
!real(4)::e(1_8:__builtin_int(size(a(:5_8:1_8,:5_8:1_8),2_4),kind=8))
!real(4)::f(1_8:__builtin_int(ubound(a(:5_8:1_8,:5_8:1_8),2_4),kind=8))
!real(4)::g(1_8:__builtin_int(shape(a(:5_8:1_8,:5_8:1_8)),kind=8))
!end
!end

!===============================================================================
! Character lengths through the same paths
!
! The writer checks every expression it prints, not only array bounds.
!===============================================================================
module mcharlen
contains
  subroutine s(l, a, c, c2, c3)
    integer, intent(in) :: l(2)
    real, intent(inout) :: a(merge(l, l, [.true., .true.]):)
    character(len=ubound((a), 2)), intent(inout) :: c
    character(len=size(a(:5, :5), 2)), intent(inout) :: c2
    character(len=lbound(a, 2)), intent(inout) :: c3
  end subroutine
end module

!Expect: mcharlen.mod
!module mcharlen
!contains
!subroutine s(l,a,c,c2,c3)
!integer(4),intent(in)::l(1_8:2_8)
!real(4),intent(inout)::a(__builtin_int(merge(l,l,[LOGICAL(4)::.true._4,.true._4]),kind=8):)
!character(__builtin_int(size(a,dim=2,kind=8),kind=4),1),intent(inout)::c
!character(size(a(:5_8:1_8,:5_8:1_8),2_4),1),intent(inout)::c2
!character(lbound(a,2_4),1),intent(inout)::c3
!end
!end

!===============================================================================
! A function result whose bounds inquire an assumed-shape dummy
!===============================================================================
module mfuncres
contains
  function f(n, m, c, a) result(r)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real, intent(in) :: a(merge(n, m, c):)
    real :: r(size(a, 2), lbound(a, 1):ubound(a, 1))
    r = 0.0
  end function
end module

!Expect: mfuncres.mod
!module mfuncres
!contains
!function f(n,m,c,a) result(r)
!integer(4),intent(in)::n(1_8:2_8)
!integer(4),intent(in)::m(1_8:2_8)
!logical(4),intent(in)::c(1_8:2_8)
!real(4),intent(in)::a(__builtin_int(merge(n,m,c),kind=8):)
!real(4)::r(1_8:size(a,dim=2,kind=8),__builtin_int(lbound(a,1_4),kind=8):__builtin_int(ubound(a,1_4),kind=8))
!end
!end
