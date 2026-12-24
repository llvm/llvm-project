! RUN: %python %S/test_errors.py %s %flang_fc1
! DATA initialization of an object with a direct component whose size depends
! on a length type parameter is not yet supported.
module m
  type ut(n)
    integer, len :: n
    character(n) :: sar(2)
    integer :: i
    integer, pointer :: p
  end type
  type outer
    integer :: k
    type(ut(1)) :: in
  end type
  type, extends(ut) :: ext
    integer :: j
  end type
  type t1(k, l)
    integer, kind :: k = 4
    integer, len :: l = 1
    integer(k) :: j
    character(kind=1) :: c(2)
  end type
  type kt(k)
    integer, kind :: k
    integer(k) :: i
    character(2) :: c(2)
  end type
  integer, target :: tgt
end module

subroutine s1
  use m
  type(ut(1)) pdt
  !ERROR: not yet implemented: DATA statement initialization of 'pdt', which has a component whose size depends on a length type parameter
  data pdt%sar/'o','k'/
end subroutine

subroutine s2
  use m
  type(ut(1)) pdt
  !ERROR: not yet implemented: DATA statement initialization of 'pdt', which has a component whose size depends on a length type parameter
  data pdt%i/7/
  !ERROR: not yet implemented: DATA statement initialization of 'pdt', which has a component whose size depends on a length type parameter
  data pdt%p/tgt/
end subroutine

subroutine s3
  use m
  type(outer) o
  !ERROR: not yet implemented: DATA statement initialization of 'o', which has a component whose size depends on a length type parameter
  data o%in%i/7/
  !ERROR: not yet implemented: DATA statement initialization of 'o', which has a component whose size depends on a length type parameter
  data o%k/5/
end subroutine

subroutine s4
  use m
  type(ut(1)) pdt
  !ERROR: not yet implemented: DATA statement initialization of 'pdt', which has a component whose size depends on a length type parameter
  data pdt/ut(1)(['o','k'], 7, null())/
end subroutine

subroutine s5
  use m
  !ERROR: not yet implemented: DATA statement initialization of 'pdt', which has a component whose size depends on a length type parameter
  type(ut(1)) :: pdt /ut(1)(['o','k'], 7, null())/
end subroutine

subroutine s6
  use m
  type(ext(1)) e
  !ERROR: not yet implemented: DATA statement initialization of 'e', which has a component whose size depends on a length type parameter
  data e%j/3/
end subroutine

subroutine s7
  use m
  type(ut(1)) v(3)
  !ERROR: not yet implemented: DATA statement initialization of 'v', which has a component whose size depends on a length type parameter
  data (v(j)%i, j=1,3)/1,2,3/
end subroutine

! No direct component depends on a length type parameter, or the object is a
! pointer.
subroutine s8
  use m
  type(t1) d
  type(t1) w
  type(kt(4)) kd
  type(ut(1)), pointer :: q
  data d%j/1/, d%c(1:1)/'a'/
  data w/t1(4)(3, ['a','b'])/
  data kd%i/7/, kd%c/'a','b'/
  data q/null()/
end subroutine
