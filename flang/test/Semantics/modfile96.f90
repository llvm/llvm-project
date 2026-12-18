! Test that module files keep USE statements for entities only referenced
! via IMPORT in a nested interface.

! RUN: rm -rf %t && split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/types.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m.f90
! RUN: FileCheck --input-file=%t/mf96.mod %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/use.f90

! CHECK-LABEL: subroutine dummy(f)
! CHECK-NEXT: use mf96_types,only:t
! CHECK-NEXT: interface
! CHECK-NEXT: function f(a)
! CHECK-NEXT: import::t
! CHECK-LABEL: subroutine procinterface(f)
! CHECK-NEXT: use mf96_types,only:t
! CHECK-LABEL: subroutine renamed(f)
! CHECK-NEXT: use mf96_types,only:tt=>t
! CHECK-NEXT: interface
! CHECK-NEXT: function f(a)
! CHECK-NEXT: import::tt
! CHECK-LABEL: subroutine nested(f)
! CHECK-NEXT: use mf96_types,only:t
! CHECK-NEXT: interface
! CHECK-NEXT: subroutine f(g)
! CHECK-NEXT: import::t
! CHECK-NEXT: interface
! CHECK-NEXT: function g(a)
! CHECK-NEXT: import::t

!--- types.f90
module mf96_types
  type :: t
    integer :: x
  end type
end module

!--- m.f90
module mf96
contains
  subroutine dummy(f)
    use mf96_types, only: t
    interface
      function f(a)
        import
        type(t), intent(in) :: a
        integer :: f
      end function
    end interface
  end subroutine
  subroutine procinterface(f)
    use mf96_types, only: t
    interface
      function iface(a)
        import :: t
        type(t), intent(in) :: a
        integer :: iface
      end function
    end interface
    procedure(iface) :: f
  end subroutine
  subroutine renamed(f)
    use mf96_types, only: tt => t
    interface
      function f(a)
        import
        type(tt), intent(in) :: a
        integer :: f
      end function
    end interface
  end subroutine
  subroutine nested(f)
    use mf96_types, only: t
    interface
      subroutine f(g)
        import
        interface
          function g(a)
            import
            type(t), intent(in) :: a
            integer :: g
          end function
        end interface
      end subroutine
    end interface
  end subroutine
end module

!--- use.f90
subroutine user
  use mf96
end subroutine
