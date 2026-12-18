! The environment variables ACC_DEVICE_TYPE and ACC_DEVICE_NUM are not supported
! yet. The runtime must not silently ignore them.

! RUN: %libacctarget-compile-fortran-module-generic
! RUN: env ACC_DEVICE_TYPE=host %libacctarget-run-generic > %t.type 2>&1 || true
! RUN: %fcheck-plain-generic %s --check-prefix=TYPE --input-file=%t.type
! RUN: env ACC_DEVICE_NUM=0 %libacctarget-run-generic > %t.num 2>&1 || true
! RUN: %fcheck-plain-generic %s --check-prefix=NUM --input-file=%t.num
! RUN: %libacctarget-run-generic | %fcheck-generic
! REQUIRES: flang, libacctarget, host

! TYPE: The environment variable ACC_DEVICE_TYPE is not supported yet
! NUM: The environment variable ACC_DEVICE_NUM is not supported yet
! CHECK: PASS

program t
  use libacctarget_test
  implicit none

  call libacctarget_init_all_devices()
  print '(A)', 'PASS'
  call libacctarget_deinit()
end program
