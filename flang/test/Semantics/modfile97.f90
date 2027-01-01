! Test that nested interface bodies in module files emit IMPORT statements for
! host entities referenced in specification expressions.

! RUN: rm -rf %t && split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/vars.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m.f90
! RUN: FileCheck --input-file=%t/mf97.mod %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/use.f90

! CHECK-LABEL: subroutine dummy(n,f)
! CHECK-NEXT: integer(4),intent(in)::n
! CHECK-NEXT: interface
! CHECK-NEXT: subroutine f(a,c)
! CHECK-NEXT: import::n
! CHECK-NEXT: real(4)::a(1_8:__builtin_int(n,kind=8))
! CHECK-NEXT: character(n,1)::c
! CHECK-LABEL: subroutine result(n,g)
! CHECK-NEXT: integer(4),intent(in)::n
! CHECK-NEXT: interface
! CHECK-NEXT: function g(x) result(r)
! CHECK-NEXT: import::n
! CHECK-LABEL: subroutine nested(n,f)
! CHECK-NEXT: integer(4),intent(in)::n
! CHECK-NEXT: interface
! CHECK-NEXT: subroutine f(g)
! CHECK-NEXT: import::n
! CHECK-NEXT: interface
! CHECK-NEXT: subroutine g(a)
! CHECK-NEXT: import::n
! CHECK-LABEL: subroutine usevar(f)
! CHECK-NEXT: use mf97_vars,only:nvar
! CHECK-NEXT: interface
! CHECK-NEXT: subroutine f(a)
! CHECK-NEXT: import::nvar

!--- vars.f90
module mf97_vars
  integer :: nvar = 3
end module

!--- m.f90
module mf97
contains
  subroutine dummy(n, f)
    integer, intent(in) :: n
    interface
      subroutine f(a, c)
        import
        real :: a(n)
        character(len=n) :: c
      end subroutine
    end interface
  end subroutine
  subroutine result(n, g)
    integer, intent(in) :: n
    interface
      function g(x) result(r)
        import :: n
        real :: x(:)
        real :: r(n)
      end function
    end interface
  end subroutine
  subroutine nested(n, f)
    integer, intent(in) :: n
    interface
      subroutine f(g)
        import
        interface
          subroutine g(a)
            import
            real :: a(n)
          end subroutine
        end interface
      end subroutine
    end interface
  end subroutine
  subroutine usevar(f)
    use mf97_vars, only: nvar
    interface
      subroutine f(a)
        import
        real :: a(nvar)
      end subroutine
    end interface
  end subroutine
end module

!--- use.f90
subroutine user
  use mf97
end subroutine
