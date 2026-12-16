! RUN: %python %S/test_folding.py %s %flang_fc1
module m
  logical, parameter :: test_p1 = selected_real_kind(1) == 3
  logical, parameter :: test_p3 = selected_real_kind(3) == 2
  logical, parameter :: test_p4 = selected_real_kind(4) == 4
  logical, parameter :: test_p0r4 = selected_real_kind(0, 4) == 3
  logical, parameter :: test_p0r5 = selected_real_kind(0, 5) == 3
  logical, parameter :: test_p2r4 = selected_real_kind(2, 4) == 3
  logical, parameter :: test_p3r5 = selected_real_kind(3, 5) == 4
end module
