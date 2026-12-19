! Verify that an assumed-shape array declared with rank-1 integer array lower
! bounds round-trips through a mod file read back by a *separate* compilation.
! The mod file holds the declared whole-array form (`a(base:)`), which is read
! back as an assumed-shape-bounds-spec of the same rank.  The synthetic %ROBE
! debug marker must never appear in a mod file.
!
! The providers and consumers are compiled separately so that each USE genuinely
! reads the .mod from disk rather than reusing in-memory symbols.

! RUN: rm -rf %t && mkdir -p %t
! RUN: split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/provider.f90
! RUN: FileCheck %s --check-prefix=PROVIDER --input-file=%t/m_provider.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/submod_parent.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/submod_child.f90
! RUN: FileCheck %s --check-prefix=SUBMOD --input-file=%t/m_submod-child.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/consumer.f90

! `dyn` has an irreducible base (the elemental intrinsic merge() has a LOGICAL
! mask argument, which element extraction does not distribute into), so each
! lower bound survives as a rank-1 bound element and is written as the base.
! `const` has a constant base, folded into per-dimension constant lower bounds
! at declaration; it must be written back as a rank-1 array -- not as the scalar
! 5 that both dimensions happen to share -- so that it is read back with rank 2.
! The result of `f` inquires an assumed-shape dummy.
!--- provider.f90
module m_provider
contains
  subroutine dyn(n, m, c, a)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real, intent(inout) :: a(merge(n, m, c):)
    a = 0.0
  end subroutine
  subroutine const(a)
    real, intent(inout) :: a([5, 5]:)
    a = 0.0
  end subroutine
  function f(n, m, c, a) result(r)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real, intent(in) :: a(merge(n, m, c):)
    real :: r(size(a, 2), lbound(a, 1):ubound(a, 1))
    r = 0.0
  end function
end module
! PROVIDER-LABEL: subroutine dyn(n,m,c,a)
! PROVIDER: real(4),intent(inout)::a(__builtin_int(merge(n,m,c),kind=8):)
! PROVIDER-LABEL: subroutine const(a)
! PROVIDER: real(4),intent(inout)::a([INTEGER(8)::5_8,5_8]:)
! PROVIDER-LABEL: function f(n,m,c,a) result(r)
! PROVIDER: real(4),intent(in)::a(__builtin_int(merge(n,m,c),kind=8):)
! PROVIDER: real(4)::r(1_8:size(a,dim=2,kind=8),__builtin_int(lbound(a,1_4),kind=8):__builtin_int(ubound(a,1_4),kind=8))
! PROVIDER-NOT: {{[%][Rr][Oo][Bb][Ee]}}

!--- submod_parent.f90
module m_submod
  interface
    module subroutine sep(n, m, c, z)
      integer, intent(in) :: n(2), m(2)
      logical, intent(in) :: c(2)
      real, intent(inout) :: z(merge(n, m, c):)
    end subroutine
    module function g(n, m, c, z) result(r)
      integer, intent(in) :: n(2), m(2)
      logical, intent(in) :: c(2)
      real, intent(in) :: z(merge(n, m, c):)
      real :: r(lbound(z, 2):ubound(z, 2))
    end function
  end interface
end module

! A `module procedure` body inherits its dummies by copying the interface's
! symbols read from m_submod.mod; a separate module function redeclares them,
! and its result is compared structurally against the interface's.
!--- submod_child.f90
submodule(m_submod) child
contains
  module procedure sep
    z = 2.0
  end procedure
  module function g(n, m, c, z) result(r)
    integer, intent(in) :: n(2), m(2)
    logical, intent(in) :: c(2)
    real, intent(in) :: z(merge(n, m, c):)
    real :: r(lbound(z, 2):ubound(z, 2))
    r = 3.0
  end function
end submodule
! SUBMOD-LABEL: module subroutine sep(n,m,c,z)
! SUBMOD: real(4),intent(inout)::z(__builtin_int(merge(n,m,c),kind=8):)
! SUBMOD-LABEL: module function g(n,m,c,z) result(r)
! SUBMOD: real(4),intent(in)::z(__builtin_int(merge(n,m,c),kind=8):)
! SUBMOD: real(4)::r(__builtin_int(lbound(z,2_4),kind=8):__builtin_int(ubound(z,2_4),kind=8))
! SUBMOD-NOT: {{[%][Rr][Oo][Bb][Ee]}}

! No FileCheck: the assertion is that this compiles.  Each dummy read back from
! the mod files has rank 2, so the rank-2 actuals are accepted, and a procedure
! pointer whose interface is declared locally with the same bounds can be
! associated with the module procedure.
!--- consumer.f90
program consumer
  use m_provider, only: dyn, const, f
  use m_submod, only: sep, g
  interface
    subroutine consti(a)
      real, intent(inout) :: a([5, 5]:)
    end subroutine
  end interface
  procedure(consti), pointer :: pp
  real :: x(3, 4)
  real, allocatable :: y(:, :), w(:)
  pp => const
  call dyn([2, 3], [9, 9], [.true., .true.], x)
  call const(x)
  call sep([2, 3], [9, 9], [.true., .true.], x)
  y = f([2, 3], [9, 9], [.true., .true.], x)
  w = g([2, 3], [9, 9], [.true., .true.], x)
end program
