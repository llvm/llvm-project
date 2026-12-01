! RUN: %python %S/test_errors.py %s %flang_fc1 -pedantic -Werror
! RUN: %python %S/test_errors.py %s %flang_fc1 -Wdefault-init-null-pointer -Werror
! RUN: %flang_fc1 -fsyntax-only -Werror %s
! A component may be omitted from a structure constructor when its type has
! default initialization.  Default initialization leaves a pointer subcomponent
! that has no initialization of its own undefined, and flang makes it NULL()
! instead.  That is reported only on request (or with -pedantic).
module m
  type t
    integer :: y = 3
    integer, pointer :: q
  end type
  type u
    type(t) :: c
  end type
  type v
    type(u) :: d
  end type
  type hasprocptr
    integer :: y = 3
    procedure(), pointer, nopass :: pp
  end type
  type w
    type(hasprocptr) :: e
  end type
  type hasinitptr
    integer :: y = 3
    integer, pointer :: p => null()
    integer, allocatable :: a
  end type
  type x
    type(hasinitptr) :: f
  end type
  type y2
    type(t) :: g
    type(t) :: h(2)
  end type
 contains
  subroutine s
    type(u) :: ou
    type(v) :: ov
    type(w) :: ow
    type(x) :: ox
    type(y2) :: oy
    integer, target :: n
    !WARNING: Default initialization of omitted component 'c' leaves pointer 'c%q' undefined, NULL() assumed [-Wdefault-init-null-pointer]
    ou = u()
    !WARNING: Default initialization of omitted component 'd' leaves pointer 'd%c%q' undefined, NULL() assumed [-Wdefault-init-null-pointer]
    ov = v()
    !WARNING: Default initialization of omitted component 'e' leaves pointer 'e%pp' undefined, NULL() assumed [-Wdefault-init-null-pointer]
    ow = w()
    ox = x() ! ok; p is initialized and a is unallocated
    !WARNING: Default initialization of omitted component 'g' leaves pointer 'g%q' undefined, NULL() assumed [-Wdefault-init-null-pointer]
    !WARNING: Default initialization of omitted component 'h' leaves pointer 'h%q' undefined, NULL() assumed [-Wdefault-init-null-pointer]
    oy = y2()
    ou = u(c=t(q=n)) ! ok; nothing is omitted
  end
end
