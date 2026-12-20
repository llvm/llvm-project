! Test the host_data construct: inside it, a variable's address is its device
! address.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  use iso_c_binding
  implicit none
  integer, parameter :: n = 8
  real, target :: a(n), b(n), c(n)
  type(c_ptr) :: dev, deva, devb
  integer :: i

  a = [(real(i), i = 1, n)]
  b = 0

  !$acc enter data copyin(a)
  dev = acc_deviceptr(a)

  !$acc host_data use_device(a)
  call expect('the device address inside', c_associated(c_loc(a), dev))
  call acc_memcpy_from_device(b, c_loc(a), 32_8)
  !$acc end host_data
  call expect('the data at the device address', all(b == a))
  call expect('the host address outside', .not. c_associated(c_loc(a), dev))

  ! Use it to change the data on the device.
  c = 10
  !$acc host_data use_device(a)
  call acc_memcpy_to_device(c_loc(a), c, 32_8)
  !$acc end host_data
  call acc_update_self(a)
  call expect('changed through the device address', all(a == 10))

  ! Several variables.
  b = 1
  !$acc enter data copyin(b)
  deva = acc_deviceptr(a)
  devb = acc_deviceptr(b)
  !$acc host_data use_device(a, b)
  call acc_memcpy_from_device(c, c_loc(b), 32_8)
  call expect('two variables', c_associated(c_loc(a), deva) &
              .and. c_associated(c_loc(b), devb))
  !$acc end host_data
  call expect('the second variable', all(c == 1))

  !$acc exit data delete(a, b)

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine
end program
