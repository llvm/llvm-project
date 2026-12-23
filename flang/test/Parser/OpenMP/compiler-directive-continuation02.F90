! RUN: %flang_fc1 -fopenmp -fdebug-unparse %s 2>&1 | FileCheck %s
! RUN: %flang_fc1 -E %s 2>&1 | FileCheck %s --strict-whitespace --check-prefix=CHECK-E
! RUN: %flang_fc1 -E %s -o %t.f90
! RUN: %flang_fc1 -fopenmp -fdebug-unparse %t.f90 2>&1 | FileCheck %s

! Keyword macros that expand to an OpenMP conditional compilation sentinel
! on free source form continuation lines.
! Compiling the -E output must give the same result as compiling the source.

#define CC $
#define CCX $x

! The macro expands to the sentinel alone.
! CHECK-LABEL: SUBROUTINE macro_sentinel
! CHECK: i=111_4
! CHECK-E-LABEL: subroutine macro_sentinel()
! CHECK-E:{{^}}      i = 1 &
! CHECK-E:{{^}}!$   &+10&
! CHECK-E:{{^}}     &+100
subroutine macro_sentinel()
  integer :: i
  i = 1 &
!CC+10&
  &+100
end subroutine

! Same, with a blank after the macro name.
! CHECK-LABEL: SUBROUTINE macro_sentinel_blank
! CHECK: i=111_4
! CHECK-E-LABEL: subroutine macro_sentinel_blank()
! CHECK-E:{{^}}      i = 1 &
! CHECK-E:{{^}}!$    +10&
! CHECK-E:{{^}}     &+100
subroutine macro_sentinel_blank()
  integer :: i
  i = 1 &
!CC +10&
  &+100
end subroutine

! The expansion is not a sentinel followed by a blank, so the line is a
! comment.
! CHECK-LABEL: SUBROUTINE macro_sentinel_text
! CHECK: i=101_4
! CHECK-E-LABEL: subroutine macro_sentinel_text()
! CHECK-E:{{^}}      i = 1 +100
subroutine macro_sentinel_text()
  integer :: i
  i = 1 &
!CCX+10&
  &+100
end subroutine

! An initial line needs a blank after the sentinel, so this is a comment.
! CHECK-LABEL: SUBROUTINE macro_initial_line
! CHECK: i=1_4
! CHECK-NOT: 10
! CHECK-E-LABEL: subroutine macro_initial_line()
! CHECK-E:{{^}}      i = 1{{$}}
! CHECK-E-NOT: 10
! CHECK-E: end subroutine
subroutine macro_initial_line()
  integer :: i
  i = 1
!CC+10
end subroutine
