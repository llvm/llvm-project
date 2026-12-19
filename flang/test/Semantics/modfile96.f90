! RUN: rm -rf %t && split-file %s %t && mkdir %t/hermetic %t/use
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m1.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/m2.f90
! RUN: FileCheck --check-prefix=M2 --input-file=%t/modfile96_m2.mod %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/client.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -J%t/hermetic %t/m1.f90
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -J%t/hermetic %t/m2.f90
! RUN: cp %t/hermetic/modfile96_m2.mod %t/use
! RUN: %flang_fc1 -fsyntax-only -J%t/use %t/client.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/q1.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/q2.f90
! RUN: FileCheck --check-prefix=Q2 --input-file=%t/modfile96_q2.mod %s
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/qclient.f90 | FileCheck --check-prefix=QC %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/n1.f90
! RUN: %flang_fc1 -fsyntax-only -J%t %t/n2.f90
! RUN: FileCheck --check-prefix=N2 --input-file=%t/modfile96_n2.mod %s
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/nclient.f90 | FileCheck --check-prefix=NC %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/t2.f90
! RUN: FileCheck --check-prefix=T2 --input-file=%t/modfile96_t2.mod %s
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/tclient.f90 | FileCheck --check-prefix=TC %s
! RUN: %flang_fc1 -fsyntax-only -J%t %t/same.f90
! RUN: %flang_fc1 -fdebug-dump-symbols -J%t %t/sclient.f90 | FileCheck --check-prefix=SC %s
! RUN: %flang_fc1 -fsyntax-only -fhermetic-module-files -J%t/hermetic %t/hs.f90
! RUN: mkdir %t/hs && cp %t/hermetic/modfile96_hs2.mod %t/hs
! RUN: %flang_fc1 -fsyntax-only -J%t/hs %t/hsclient.f90

! Check that a RECORD of a USE-associated STRUCTURE survives module file write
! and read: the STRUCTURE is re-exported by a plain USE and is not copied.
! same.f90 holds the defining module and the module that uses it; its consumer
! is compiled separately.
! hs.f90 is the same, compiled with -fhermetic-module-files; its consumer sees
! only the module file of the module that re-exports the STRUCTURE.

! M2: {{^}}use modfile96_m1{{$}}
! M2: record/s/::v
! M2-NOT: structure /s/

! A field of the STRUCTURE keeps the type of the defining module, even when
! the module being written has its own type of the same name.
! Q2: use modfile96_q1,only:q=>pt
! Q2: {{^}}use modfile96_q1{{$}}
! Q2-NOT: structure /rs/
! Q2: record/rs/::y
! QC: k, PARAMETER{{.*}}init:4_4
! QC: own_kind, PARAMETER{{.*}}init:8_4
! QC: producer_kind, PARAMETER{{.*}}init:4_4

! The STRUCTURE is not written inside a local STRUCTURE or TYPE that has a
! RECORD of it, and the attributes of that field are kept.
! N2: {{^}}use modfile96_n1{{$}}
! N2-NOT: structure /rs/
! N2: structure /outer/
! N2: record/rs/,pointer::p
! NC: bits, PARAMETER{{.*}}init:448_4
! NC: producer_bits, PARAMETER{{.*}}init:448_4

! T2: {{^}}use modfile96_n1{{$}}
! T2-NOT: structure /rs/
! T2: type::t2
! T2-NEXT: record/rs/::c
! TC: v, PUBLIC{{.*}}type: TYPE(t2)
! TC: c size=4 offset=0: ObjectEntity type: RECORD/rs/

! SC: y, PUBLIC{{.*}}type: RECORD/rs/

!--- m1.f90
module modfile96_m1
  structure /s/
    integer :: i /88/
  end structure
end module
!--- m2.f90
module modfile96_m2
  use modfile96_m1
  record /s/ v
end module
!--- client.f90
program client
  use modfile96_m2
  record /s/ local ! /s/ reaches the client through m2's re-export
  print *, local%i, v%i
end program

!--- q1.f90
module modfile96_q1
  type pt
    sequence
    integer a
  end type
  structure /rs/
    type(pt) h
  end structure
end module
!--- q2.f90
module modfile96_q2
  use modfile96_q1, q => pt
  type pt
    sequence
    real(8) a
  end type
  record /rs/ :: y
  type(pt) :: own
  integer, parameter :: producer_kind = kind(y%h%a)
end module
!--- qclient.f90
program qclient
  use modfile96_q2
  integer, parameter :: k = kind(y%h%a)
  integer, parameter :: own_kind = kind(own%a)
end program

!--- n1.f90
module modfile96_n1
  structure /rs/
    integer a /88/
  end structure
end module
!--- n2.f90
module modfile96_n2
  use modfile96_n1
  structure /outer/
    integer k
    record /rs/, pointer :: p
    integer j
  end structure
  record /outer/ :: v
  integer, parameter :: producer_bits = storage_size(v)
end module
!--- nclient.f90
program nclient
  use modfile96_n2
  integer, parameter :: bits = storage_size(v)
end program

!--- t2.f90
module modfile96_t2
  use modfile96_n1
  type :: t2
    record /rs/ c
  end type
  type(t2) :: v
end module
!--- tclient.f90
program tclient
  use modfile96_t2
  print *, v%c%a
end program

!--- same.f90
module modfile96_s1
  structure /rs/
    integer a /88/
  end structure
end module
module modfile96_s2
  use modfile96_s1
  record /rs/ :: y
end module
!--- sclient.f90
program sclient
  use modfile96_s2
  print *, y%a
end program

!--- hs.f90
module modfile96_hs1
  structure /rs/
    integer a /88/
  end structure
  record /rs/ :: y
end module
module modfile96_hs2
  use modfile96_hs1, only: y
end module
!--- hsclient.f90
program hsclient
  use modfile96_hs2
  print *, y%a
end program
