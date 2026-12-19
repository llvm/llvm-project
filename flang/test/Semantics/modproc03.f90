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

!CHECK-LABEL: Module scope: m
!CHECK: i (Implicit) size=4 offset=0: ObjectEntity type: REAL(4)
!CHECK: x (Implicit) size=8 offset=4: ObjectEntity type: COMPLEX(4)

module m2
  implicit none
  interface
    module subroutine s()
      parameter(n=2)
    end subroutine
  end interface
contains
  module procedure s
  end procedure
end module

!CHECK-LABEL: Module scope: m2
! The following check should be failed because 'n' is not a characteristic of 's'.
!CHECK: n, PARAMETER (Implicit) size=4 offset=0: ObjectEntity type: INTEGER(4) init:2_4

module m3
  implicit none
  interface
    module subroutine s(a, n)
      real a(n)
    end subroutine
  end interface
contains
  module procedure s
    print *, a(1), n
  end procedure
end module

!CHECK-LABEL: Module scope: m3
!CHECK: n (Implicit) size=4 offset=0: ObjectEntity dummy type: INTEGER(4)

module m4
  interface
    module subroutine s()
      implicit none (external)
    end subroutine
  end interface
contains
  module procedure s
    call ext()
  end procedure
end module

!CHECK-LABEL: Module scope: m4
!CHECK: ext, EXTERNAL: HostAssoc => ext, EXTERNAL (Subroutine): ProcEntity

module m5
  implicit complex(a-z)
  interface
    module subroutine s(g)
      implicit integer(g)
      external g ! implicit interface
    end subroutine
  end interface
contains
  module procedure s
    print *, g(1)
  end procedure
end module

!CHECK-LABEL: Module scope: m5
!CHECK: g, EXTERNAL (Function, Implicit): ProcEntity COMPLEX(4)
