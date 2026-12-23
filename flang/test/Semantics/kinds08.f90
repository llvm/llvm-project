! RUN: %python %S/test_errors.py %s %flang_fc1
! A kind-selector is a scalar-int-constant-expr (F2023 R706). F2023 10.1.12
! item (8) leaves COMMAND_ARGUMENT_COUNT, GET_TEAM, NUM_IMAGES, TEAM_NUMBER
! and THIS_IMAGE out of constant expressions, and IARGC, the extension that
! returns what COMMAND_ARGUMENT_COUNT returns, is left out too. A function
! that is not simple, such as IRAND or GETPID, is not a constant either.
program p
  use, intrinsic :: ieee_arithmetic, only: ieee_support_datatype
  logical, parameter :: ok = ieee_support_datatype()
  !ERROR: Must be a constant value
  real(kind=command_argument_count()) :: x1
  !ERROR: Must be a constant value
  integer(num_images()) :: x2
  !ERROR: Must be a constant value
  integer(num_images(1)) :: x3
  !ERROR: Must be a constant value
  integer(this_image()) :: x4
  !ERROR: Must be a constant value
  integer(team_number()) :: x5
  !ERROR: Must be a constant value
  integer(getpid()) :: x6
  !ERROR: Must be a constant value
  integer(irand()) :: x7
  !ERROR: Must be a constant value
  integer(iargc()) :: x8
  !ERROR: Must be a constant value
  print *, [integer(command_argument_count()) :: 1, 2]
end
