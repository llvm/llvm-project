! Test that registering a device image initializes the devices that it is for,
! and no others.

! RUN: %libacctarget-compile-fortran-generic
! RUN: %libacctarget-run-generic | %fcheck-generic
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  use libacctarget_test
  implicit none
  integer(acc_device_kind) :: types(4)
  integer :: i, with_devices

  types = [acc_device_nvidia, acc_device_radeon, acc_device_intelgpu, &
           acc_device_host]

  with_devices = 0
  do i = 1, size(types)
    if (acc_get_num_devices(types(i)) > 0) with_devices = with_devices + 1
  end do
  call expect('only the devices of the image are initialized', &
              with_devices == 1)
  call expect('the current device type has devices', &
              acc_get_num_devices(acc_get_device_type()) > 0)

  print '(A)', 'PASS'
end program
