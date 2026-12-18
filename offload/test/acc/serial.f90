! Test that an OpenACC serial construct is offloaded to the GPU, launched
! through the OpenACC runtime and that the result is copied back.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! flang does not support -foffload-lto.
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

program t
  implicit none
  integer :: x
  x = 0
  !$acc serial copy(x)
  x = x + 42
  !$acc end serial
  ! CHECK: 42
  print *, x
end program
