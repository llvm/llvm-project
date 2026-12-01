! RUN: %flang_fc1 -E %s 2>&1 | FileCheck %s --strict-whitespace --check-prefix=CHECK-E
! RUN: %flang_fc1 -E %s -o %t.f90
! RUN: %flang_fc1 -fopenmp -fdebug-unparse %t.f90 2>&1 | FileCheck %s --check-prefix=CHECK-OMP
! RUN: %flang_fc1 -fopenmp -fdebug-unparse %s 2>&1 | FileCheck %s --check-prefix=CHECK-OMP

! Test free form OpenMP conditional compilation sentinels not followed by a
! blank in continuation lines. Compiling the -E output must give the same
! result as compiling the source.

! CHECK-E-LABEL: subroutine word_comment()
! CHECK-E:{{^}}      i = 1 + &
! CHECK-E:{{^}}!$   &k{{$}}
! CHECK-E:{{^}}      i = 1 + &
! CHECK-E:{{^}}!$   &abcdef{{$}}
! CHECK-OMP-LABEL: SUBROUTINE word_comment
! CHECK-OMP: i=1_4+k
! CHECK-OMP: i=1_4+abcdef
subroutine word_comment()
  integer :: k, i, abcdef
  i = 1 + &
!$k!note
  i = 1 + &
!$abcdef!note
end subroutine

! Initial lines need a blank after the sentinel, so these remain comments.
! CHECK-E-LABEL: subroutine initial_line()
! CHECK-E-NOT: !$
! CHECK-E:{{^}}      x = 3
! CHECK-OMP-LABEL: SUBROUTINE initial_line
! CHECK-OMP-NOT: x=1
! CHECK-OMP-NOT: y=2
! CHECK-OMP: x=3._4
subroutine initial_line()
!$x = 1
!$*y = 2
!$!note
!$ !note
!$	!note
  x = 3
end subroutine

! A conditional compilation line between directive continuation lines is a
! comment.
! CHECK-E-LABEL: subroutine omp_directive()
! CHECK-E:{{^}}!$omp parallel private(i)
! CHECK-E-NOT: x
! CHECK-E:{{^}}!$omp end parallel
! CHECK-OMP-LABEL: SUBROUTINE omp_directive
! CHECK-OMP: !$OMP PARALLEL PRIVATE(i)
subroutine omp_directive()
  integer :: i
!$omp parallel &
!$+x
!$omp& private(i)
!$omp end parallel
end subroutine

! CHECK-E-LABEL: subroutine chain()
! CHECK-E:{{^}}      i = 1 &
! CHECK-E:{{^}}!$    +2 + &
! CHECK-E:{{^}}!$   &3 + &
! CHECK-E:{{^}}!$   &+4
! CHECK-E:{{^}}      i = 5{{$}}
! CHECK-E-NOT: 6
! CHECK-E: end subroutine
! CHECK-OMP-LABEL: SUBROUTINE chain
! CHECK-OMP: i=10_4
! CHECK-OMP: i=5_4
! CHECK-OMP-NOT: 6
subroutine chain()
  integer :: i
  i = 1 &
!$ +2 + &
!$3 + &
!$+4
  i = 5 ! &
!$+6
end subroutine

! Long lines are wrapped like other conditional compilation lines.
! CHECK-E-LABEL: subroutine long_lines()
! CHECK-E:{{^}}      i = 1 + &
! CHECK-E:{{^}}!$   &aaaaaaaaaa + bbbbbbbbbb + cccccccccc + dddddddddd + eeeeeeeeee + f&
! CHECK-E:{{^}}!$   &fffffffff
! CHECK-E:{{^}}      i = 1 &
! CHECK-E:{{^}}!$   &+aaaaaaaaaa + bbbbbbbbbb + cccccccccc + dddddddddd + eeeeeeeeee + &
! CHECK-E:{{^}}!$   &ffffffffff
! CHECK-E:{{^}}      i = 2
! CHECK-E-NOT: aaaaaaaaaa
! CHECK-E: end subroutine
! CHECK-OMP-LABEL: SUBROUTINE long_lines
! CHECK-OMP: i=1_4+aaaaaaaaaa+bbbbbbbbbb+cccccccccc+dddddddddd+eeeeeeeeee+ffffffffff
! CHECK-OMP: i=1_4+aaaaaaaaaa+bbbbbbbbbb+cccccccccc+dddddddddd+eeeeeeeeee+ffffffffff
! CHECK-OMP: i=2_4
! CHECK-OMP-NOT: aaaaaaaaaa
subroutine long_lines()
  integer :: aaaaaaaaaa, bbbbbbbbbb, cccccccccc, dddddddddd, eeeeeeeeee
  integer :: ffffffffff, i
  i = 1 + &
!$aaaaaaaaaa + bbbbbbbbbb + cccccccccc + dddddddddd + eeeeeeeeee + ffffffffff
  i = 1 &
!$+aaaaaaaaaa + bbbbbbbbbb + cccccccccc + dddddddddd + eeeeeeeeee + ffffffffff
  i = 2
!$+aaaaaaaaaa + bbbbbbbbbb + cccccccccc + dddddddddd + eeeeeeeeee + ffffffffff
end subroutine
