! RUN: rm -rf %t && mkdir -p %t
! RUN: echo "x = 1" > %t/a_file_name_long_enough_to_take_the_include_line_past_column_72.inc
! RUN: %flang -E %s > %t/pp.f90
! RUN: FileCheck %s < %t/pp.f90
! RUN: %flang -fsyntax-only -I%t %t/pp.f90
! An INCLUDE line shall not be continued, so -E keeps it on one line.
subroutine s(x)
  real :: x
  include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"
end subroutine
! CHECK: include "a_file_name_long_enough_to_take_the_include_line_past_column_72.inc"{{$}}
