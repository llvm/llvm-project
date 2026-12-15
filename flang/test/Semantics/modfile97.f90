! XFAIL: *
! A module file cannot yet hide a USE-associated STRUCTURE: its name (/s/)
! cannot be written in "private::", and a plain USE of the defining module makes
! the name public again. Without the plain USE, an entity of the STRUCTURE type
! cannot be read back. These cases describe the intended behavior and are
! expected to fail until the module file reader can express a PRIVATE STRUCTURE.
! See https://github.com/llvm/llvm-project/issues/252448

! RUN: rm -rf %t && split-file %s %t
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m1.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/p2.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/pclient.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/h3.f90
! RUN: not %flang_fc1 -fsyntax-only -J%t %t/h4.f90 2>&1 | FileCheck --check-prefix=H4 %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/q1.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/q2.f90
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/qclient.f90 | FileCheck --check-prefix=QC %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/n2.f90
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/nclient.f90 | FileCheck --check-prefix=NC %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/t2.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/tclient.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/same.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/sclient.f90

! H4: error: Derived type '/s/' not found
! QC: k, PARAMETER{{.*}}init:4_4
! QC: producer_kind, PARAMETER{{.*}}init:4_4
! NC: bits, PARAMETER{{.*}}init:448_4
! NC: producer_bits, PARAMETER{{.*}}init:448_4

!--- m1.f90
module modfile97_m1
  structure /s/
    integer :: i /88/
  end structure
  type pt
    sequence
    integer a
  end type
  structure /rs/
    type(pt) h
    integer a /88/
  end structure
end module

! The STRUCTURE is PRIVATE in p2 but its type is used by a public entity.
!--- p2.f90
module modfile97_p2
  use modfile97_m1
  private
  record /s/, public :: y
end module
!--- pclient.f90
program pclient
  use modfile97_p2
  print *, y%i
end program

! "private" in a module hides everything of the used module, including the
! STRUCTURE, whether or not the module uses it.
!--- h3.f90
module modfile97_h3
  use modfile97_m1
  private
  record /s/ :: hidden
end module
!--- h4.f90
module modfile97_h4
  use modfile97_h3
  record /s/ r
end module

!--- q1.f90
module modfile97_q1
  use modfile97_m1, only: pt
end module
!--- q2.f90
module modfile97_q2
  use modfile97_m1, q => pt
  private
  type pt
    sequence
    real(8) a
  end type
  record /rs/, public :: y
  integer, parameter, public :: producer_kind = kind(y%h%a)
end module
!--- qclient.f90
program qclient
  use modfile97_q2
  integer, parameter :: k = kind(y%h%a)
end program

!--- n2.f90
module modfile97_n2
  use modfile97_m1
  private
  structure /outer/
    integer k
    record /rs/, pointer :: p
    integer j
  end structure
  record /outer/, public :: v
  integer, parameter, public :: producer_bits = storage_size(v)
end module
!--- nclient.f90
program nclient
  use modfile97_n2
  integer, parameter :: bits = storage_size(v)
end program

!--- t2.f90
module modfile97_t2
  use modfile97_m1
  private
  type, public :: t2
    record /rs/ c
  end type
  type(t2), public :: v
end module
!--- tclient.f90
program tclient
  use modfile97_t2
  print *, v%c%a
end program

!--- same.f90
module modfile97_s1
  structure /rs/
    integer a /88/
  end structure
end module
module modfile97_s2
  use modfile97_s1
  private
  record /rs/, public :: y
end module
!--- sclient.f90
program sclient
  use modfile97_s2
  print *, y%a
end program
