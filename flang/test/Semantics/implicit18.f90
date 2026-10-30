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
