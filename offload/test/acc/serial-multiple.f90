! Test that multiple OpenACC serial constructs are all registered as
! offloading entries, and that each kernel is launched and writes back its own
! result.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! flang does not support -foffload-lto.
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

program t
  implicit none
  integer :: x, y
  x = 1
  y = 2

  !$acc serial copy(x)
  x = x + 10
  !$acc end serial

  !$acc serial copy(y)
  y = y + 20
  !$acc end serial

  ! CHECK: 11 22
  print *, x, y
end program
