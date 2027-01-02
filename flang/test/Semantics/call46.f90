!RUN: %python %S/test_errors.py %s %flang_fc1 -pedantic
module m
  interface generic1 ! ok
    module procedure :: sub1
  end interface
  interface generic2
    module procedure :: sub1, sub2
  end interface
 contains
  subroutine sub1(a,len)
    type(*), intent(in) :: a(*)
    integer len
    print *, 'in sub'
  end
  subroutine sub2(a,len)
    character(*), intent(in) :: a
    integer len
    print *, 'in sub2'
  end
end

program test
  use m
  character(3) :: foo = "abc"
  !PORTABILITY: A scalar actual argument for an assumed-size TYPE(*) dummy is not portable [-Wassumed-type-size-dummy]
  call sub1(foo, 3) ! ok
  !ERROR: No specific subroutine of generic 'generic1' matches the actual arguments
  call generic1(foo, 3) ! ok
  call generic2(foo, 3)
end
