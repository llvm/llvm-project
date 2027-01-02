! RUN: %python %S/test_folding.py %s %flang_fc1
! TRANSFER() results of 2**64 bytes or more are not folded.  A warning is
! reported for the TRANSFER() reference and again when SIZE() folds its
! argument, and SIZE() of the result is still folded.
module m
  !WARN: portability: Constant value is too large to compute at compilation time (1.84467e+19 bytes) [-Wfolding-limit]
  !WARN: portability: Constant value is too large to compute at compilation time (1.84467e+19 bytes) [-Wfolding-limit]
  integer(8), parameter :: n1 = size(transfer('', [character(kind=4,len=1)::], 2_8**62), kind=8)
  logical, parameter :: test_n1 = n1 == 2_8**62
  !WARN: portability: Constant value is too large to compute at compilation time (3.68935e+19 bytes) [-Wfolding-limit]
  !WARN: portability: Constant value is too large to compute at compilation time (3.68935e+19 bytes) [-Wfolding-limit]
  integer(8), parameter :: n2 = size(transfer('', [0_8], 2_8**62), kind=8)
  logical, parameter :: test_n2 = n2 == 2_8**62
  ! Zero-length elements take no bytes, so this TRANSFER() is folded.
  integer(8), parameter :: n3 = size(transfer('', [character(kind=4,len=0)::], 2_8**62), kind=8)
  logical, parameter :: test_n3 = n3 == 2_8**62
end
