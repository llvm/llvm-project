! Test the init, set and shutdown directives.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO
! acc init, set, shutdown and wait are not yet implemented with
! -fexperimental-openacc-exec yet.
! XFAIL: *

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  implicit none
  integer :: n, x, y

  !$acc init
  n = acc_get_num_devices(acc_device_nvidia)
  call expect('devices after init', n >= 1)
  !$acc init device_type(nvidia)
  !$acc init device_type(nvidia) device_num(0)

  !$acc set device_type(nvidia)
  call expect('set device_type', acc_get_device_type() == acc_device_nvidia)

  ! Select the last device and run on it.
  !$acc set device_num(n - 1)
  call expect('set device_num', acc_get_device_num(acc_device_nvidia) == n - 1)
  x = 6
  !$acc serial copyin(x) copyout(y)
  y = x * 7
  !$acc end serial
  call expect('construct on the selected device', y == 42)

  !$acc set device_num(0)
  call expect('reset device_num', acc_get_device_num(acc_device_nvidia) == 0)
  !$acc serial copyin(x) copyout(y)
  y = x * 8
  !$acc end serial
  call expect('construct on the first device', y == 48)

  !$acc shutdown
  !$acc shutdown device_type(nvidia)

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine
end program
