! This test checks lowering of OpenMP tile directive

! RUN: %flang %flags %openmp_flags -fopenmp-version=60 %s -o %t.exe
! RUN: %t.exe | FileCheck %s --match-full-lines


program tile_do_do_2d_1d
  implicit none
  integer i, j
  print *, 'do'

  !$OMP TILE SIZES(3)
  !$OMP TILE SIZES(2,2)
  do i = 7, 16, 3
    do j = 0, 4
      print '("i=", I0," j=", I0)', i, j
    end do
  end do
  !$OMP END TILE
  !$OMP END TILE

  print *, 'done'
end program


! CHECK:      do

! The outer tile's single (partial) tile covers both iterations of the inner
! tile's i floor loop, so the order is the same as with the inner tile alone.

! begin inner tile i=7,10
! CHECK-NEXT: i=7 j=0
! CHECK-NEXT: i=7 j=1
! CHECK-NEXT: i=10 j=0
! CHECK-NEXT: i=10 j=1

! CHECK-NEXT: i=7 j=2
! CHECK-NEXT: i=7 j=3
! CHECK-NEXT: i=10 j=2
! CHECK-NEXT: i=10 j=3

! CHECK-NEXT: i=7 j=4
! CHECK-NEXT: i=10 j=4
! end inner tile i=7,10

! begin inner tile i=13,16
! CHECK-NEXT: i=13 j=0
! CHECK-NEXT: i=13 j=1
! CHECK-NEXT: i=16 j=0
! CHECK-NEXT: i=16 j=1

! CHECK-NEXT: i=13 j=2
! CHECK-NEXT: i=13 j=3
! CHECK-NEXT: i=16 j=2
! CHECK-NEXT: i=16 j=3

! CHECK-NEXT: i=13 j=4
! CHECK-NEXT: i=16 j=4
! end inner tile i=13,16

! CHECK-NEXT: done
