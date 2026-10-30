!RUN: %flang_fc1 -fdebug-dump-symbols %s | FileCheck %s
module m
  implicit real(a-o)
  interface
    module subroutine sub
      implicit integer(a-z)
    end subroutine
  end interface
contains
  module procedure sub
    implicit complex(p-z)
    i = 1.5
    x = 1.5
  end procedure
end

!CHECK: i (Implicit) size=4 offset=0: ObjectEntity type: REAL(4)
!CHECK: x (Implicit) size=8 offset=4: ObjectEntity type: COMPLEX(4)
