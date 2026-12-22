! RUN: rm -rf %t && split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/tokens.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/bridge.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client.f90
! RUN: FileCheck %s --input-file=%t/bridge.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/bridge2.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client2.f90
! RUN: FileCheck %s --check-prefix=LOCAL --input-file=%t/bridge2.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/boxes.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/bridge3.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client3.f90
! RUN: FileCheck %s --check-prefix=UNREL --input-file=%t/bridge3.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/boxes5.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/bridge5.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client5.f90
! RUN: FileCheck %s --check-prefix=COMP --input-file=%t/bridge5.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/plain.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/bridge6.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client6.f90
! RUN: FileCheck %s --check-prefix=PLAIN --input-file=%t/bridge6.mod
! RUN: %flang_fc1 -fsyntax-only -J%t %t/bridge4.f90
! RUN: FileCheck %s --check-prefix=DUP --input-file=%t/bridge4.mod

! A derived type that is renamed on use-association, where the provider also
! has a generic interface of the same name, must still be IMPORTed into a
! nested interface body in the module file, so that a client sees the exact
! provider type.

! CHECK: function predicate(item)
! CHECK-NEXT: import::hidden_token
! CHECK-NEXT: type(hidden_token),intent(in)::item

! LOCAL: function predicate(item)
! LOCAL-NEXT: use tokens,only:hidden_token=>token
! LOCAL-NEXT: type(hidden_token),intent(in)::item

! A type with the same name as the renamed one, but unrelated to it, must not
! cause an IMPORT of the renamed generic.
! UNREL: subroutine cb(b,a)
! UNREL-NOT: import::hidden_token

! The component type of a type defined outside the interface body is not
! needed by the interface body, even if it is renamed like the one in the
! enclosing interface body.
! COMP: subroutine cb(b,a)
! COMP-NOT: import::hidden_token

! The same holds when the enclosing interface body renames an unrelated
! type that has no generic of the same name.
! PLAIN: subroutine cb(b,a)
! PLAIN-NOT: import::hidden_token

! The same USE is written once.
! DUP: subroutine outer(v)
! DUP-NEXT: use tokens,only:h=>token
! DUP-NOT: use tokens,only:h=>token
! DUP: end

!--- tokens.f90
module tokens
  private :: make_token
  type :: token
    integer :: code
  end type
  interface token
    module procedure make_token
  end interface
contains
  function make_token(s) result(t)
    character(*), intent(in) :: s
    type(token) :: t
    t%code = len(s)
  end function
end module

!--- bridge.f90
module bridge
  use tokens, only: hidden_token => token
  implicit none
  private
  public :: invoke
  interface
    module subroutine invoke(predicate)
      interface
        logical function predicate(item)
          import
          implicit none
          type(hidden_token), intent(in) :: item
        end function
      end interface
    end subroutine
  end interface
end module

!--- client.f90
module client
  use bridge, only: invoke
  use tokens, only: token
  implicit none
contains
  subroutine check()
    call invoke(predicate)
  end subroutine
  logical function predicate(item)
    type(token), intent(in) :: item
    predicate = item%code > 0
  end function
end module

!--- bridge2.f90
module bridge2
  implicit none
  private
  public :: invoke
  interface
    module subroutine invoke(predicate)
      interface
        logical function predicate(item)
          use tokens, only: hidden_token => token
          implicit none
          type(hidden_token), intent(in) :: item
        end function
      end interface
    end subroutine
  end interface
end module

!--- client2.f90
module client2
  use bridge2, only: invoke
  use tokens, only: token
  implicit none
contains
  subroutine check()
    call invoke(predicate)
  end subroutine
  logical function predicate(item)
    type(token), intent(in) :: item
    predicate = item%code > 0
  end function
end module

!--- boxes.f90
module boxes
  type hidden_token
    integer n
  end type
  type box
    type(hidden_token) x
  end type
end module

!--- bridge3.f90
module bridge3
  interface
    module subroutine outer(cb)
      use tokens, only: hidden_token => token
      interface
        subroutine cb(b, a)
          use boxes, only: box
          import
          type(box), intent(in) :: b
          real a(b%x%n)
        end subroutine
      end interface
    end subroutine
  end interface
end module

!--- client3.f90
module client3
  use bridge3, only: outer
  use boxes, only: box
contains
  subroutine caller()
    call outer(mycb)
  end subroutine
  subroutine mycb(b, a)
    type(box), intent(in) :: b
    real a(b%x%n)
  end subroutine
end module

!--- bridge4.f90
module bridge4
  interface
    subroutine outer(v)
      use tokens, only: h => token
      use tokens, only: h => token
      type(h) v
    end subroutine
  end interface
end module

!--- boxes5.f90
module boxes5
  use tokens, only: hidden_token => token
  type box
    type(hidden_token) x
  end type
end module

!--- bridge5.f90
module bridge5
  interface
    module subroutine outer(cb)
      use tokens, only: hidden_token => token
      interface
        subroutine cb(b, a)
          use boxes5, only: box
          import
          type(box), intent(in) :: b
          real a(b%x%code)
        end subroutine
      end interface
    end subroutine
  end interface
end module

!--- client5.f90
module client5
  use bridge5, only: outer
  use boxes5, only: box
contains
  subroutine caller()
    call outer(mycb)
  end subroutine
  subroutine mycb(b, a)
    type(box), intent(in) :: b
    real a(b%x%code)
  end subroutine
end module

!--- plain.f90
module plain
  type ptype
    integer code
  end type
end module

!--- bridge6.f90
module bridge6
  interface
    module subroutine outer(cb)
      use plain, only: hidden_token => ptype
      interface
        subroutine cb(b, a)
          use boxes, only: box
          import
          type(box), intent(in) :: b
          real a(b%x%n)
        end subroutine
      end interface
    end subroutine
  end interface
end module

!--- client6.f90
module client6
  use bridge6, only: outer
  use boxes, only: box
contains
  subroutine caller()
    call outer(mycb)
  end subroutine
  subroutine mycb(b, a)
    type(box), intent(in) :: b
    real a(b%x%n)
  end subroutine
end module
