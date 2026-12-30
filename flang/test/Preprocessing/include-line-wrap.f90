! RUN: rm -rf %t && mkdir -p %t
! RUN: echo "x = 1" > %t/a_file_name_long_enough_to_take_the_include_line_past_column_72.inc
! RUN: %flang -fopenmp -fopenacc -E %s > %t/pp.f90
! RUN: FileCheck %s < %t/pp.f90
! RUN: %flang -fopenmp -fopenacc -fsyntax-only -I%t %t/pp.f90
! An INCLUDE line shall not be continued, so -E keeps it on one line.
subroutine s(x)
  real :: x
  character(80) :: include
  include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"
  INCLUDE 'a_file_name_long_enough_to_take_the_include_line_past_column_72.inc'
  include 1_'a_file_name_long_enough_to_take_the_include_line_past_column_72.inc'
!$ include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"
!@acc include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"
!@ACC include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"
  include = "a long literal that is not an include line and goes past column 72"
end subroutine
! CHECK: include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"{{$}}
! CHECK: INCLUDE 'a_file_name_long_enough_to_take_the_include_line_past_column_72.inc'{{$}}
! CHECK: include 1_'a_file_name_long_enough_to_take_the_include_line_past_column_72.inc'{{$}}
! CHECK: !${{ +}}include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"{{$}}
! CHECK: !@acc include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"{{$}}
! CHECK: !@ACC include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"{{$}}
! CHECK: include = "a long literal that is not an include line and goes pas&{{$}}
! CHECK-NEXT: &t column 72"
