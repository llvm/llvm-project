! RUN: %flang_fc1 -fdebug-dump-symbols %s 2>&1 | FileCheck %s --implicit-check-not=alignment:
! The alignment requested with !DIR$ ALIGN is recorded on the object, and a
! request that is ignored leaves nothing behind.

module m
  !dir$ align(64) :: a
  !dir$ align(32) :: al, cm, eq, bc
  real :: a(10), cm, eq, eq2
  real, allocatable :: al(:)
  real, bind(c) :: bc
  common /blk/ cm
  equivalence (eq, eq2)
  type t
    real :: comp(8)
    !dir$ align(32) :: comp
    real, allocatable :: acomp(:)
    !dir$ align(32) :: acomp
    !dir$ align(32) :: later, alater
    real :: later(8)
    real, allocatable :: alater(:)
  end type
end module

! CHECK: a, PUBLIC size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) shape: 1_8:10_8 alignment: 64{{$}}
! CHECK: al, ALLOCATABLE, PUBLIC size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) shape: :{{$}}
! CHECK: bc, BIND(C), PUBLIC size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) bindName:bc{{$}}
! CHECK: cm, PUBLIC (InCommonBlock) size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4){{$}}
! CHECK: eq, PUBLIC, SAVE size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4){{$}}
! CHECK: acomp, ALLOCATABLE size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) shape: :{{$}}
! CHECK: alater, ALLOCATABLE size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) shape: :{{$}}
! CHECK: comp size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) shape: 1_8:8_8{{$}}
! CHECK: later size={{[0-9]+}} offset={{[0-9]+}}: ObjectEntity type: REAL(4) shape: 1_8:8_8{{$}}
