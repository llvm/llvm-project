! RUN: %python %S/test_errors.py %s %flang_fc1
module m
  implicit none
  interface
    module subroutine sub
    end subroutine
  end interface
contains
  module procedure sub
    !ERROR: No explicit type declared for 'q'
    q = 1
  end procedure
end

module m2
  implicit none
  interface
    !ERROR: No explicit type declared for 'g'
    module subroutine s(g)
      external g
    end subroutine
  end interface
contains
  module procedure s
    print *, g(1)
  end procedure
end module
