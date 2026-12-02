! This test checks lowering of OpenMP tile directive

! RUN: %flang -cpp %flags %openmp_flags -fopenmp-version=60 %s -DREFERENCE -o %t-ref.exe
! RUN: %t-ref.exe | FileCheck %s --match-full-lines

! RUN: %flang -cpp %flags %openmp_flags -fopenmp-version=60 %s -o %t.exe
! RUN: %t.exe | FileCheck %s --match-full-lines


program tile_do_do_2d
  implicit none
  integer i, j
  integer i1, j1
  integer i2, j2
  integer i3, j3
  print *, 'do'

#ifndef REFERENCE

  do i3 = 1,5,2*1*2
    do j3 = 1,5,1*2*2
      do i2 = i3,min(i3+2*1*2-1,5),2*1
        do j2 = j3,min(j3+1*2*2-1,5),1*2
          do i1 = i2,min(i2+1,5),1
            do j1 = j2,min(j2+1,5),2
              do i = i1,min(i1,5)
                do j = j1,min(j1+1,5)
                  print '("i=", I0," j=", I0)', i, j
                end do
              end do
            end do
          end do
        end do
      end do
    end do
  end do

#else

  !$OMP TILE SIZES(2,2)
  !$OMP TILE SIZES(2,1)
  !$OMP TILE SIZES(1,2)
  do i = 1,5
    do j = 1,5
      print '("i=", I0," j=", I0)', i, j
    end do
  end do
  !$OMP END TILE
  !$OMP END TILE
  !$OMP END TILE

#endif

  print *, 'done'
end program


! CHECK:      do

! outermost complete tile
! CHECK-NEXT: i=1 j=1
! CHECK-NEXT: i=1 j=2
! CHECK-NEXT: i=2 j=1
! CHECK-NEXT: i=2 j=2
! CHECK-NEXT: i=1 j=3
! CHECK-NEXT: i=1 j=4
! CHECK-NEXT: i=2 j=3
! CHECK-NEXT: i=2 j=4
! CHECK-NEXT: i=3 j=1
! CHECK-NEXT: i=3 j=2
! CHECK-NEXT: i=4 j=1
! CHECK-NEXT: i=4 j=2
! CHECK-NEXT: i=3 j=3
! CHECK-NEXT: i=3 j=4
! CHECK-NEXT: i=4 j=3
! CHECK-NEXT: i=4 j=4

! outermost partial tile
! CHECK-NEXT: i=1 j=5
! CHECK-NEXT: i=2 j=5
! CHECK-NEXT: i=3 j=5
! CHECK-NEXT: i=4 j=5

! outermost partial tile
! CHECK-NEXT: i=5 j=1
! CHECK-NEXT: i=5 j=2
! CHECK-NEXT: i=5 j=3
! CHECK-NEXT: i=5 j=4

! outermost partial tile
! CHECK-NEXT: i=5 j=5

! CHECK-NEXT: done
