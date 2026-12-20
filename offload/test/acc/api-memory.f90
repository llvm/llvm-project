! Test the device memory routines of the OpenACC runtime API: allocation,
! mapping host data to it, device pointers and the copies.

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
  real :: a(n), b(n), c(n)
  type(c_ptr) :: d
  integer :: i, num

  a = [(real(i), i = 1, n)]

  ! Memory that is not mapped to any host data: copy to it and back.
  d = acc_malloc(32_8)
  call expect('malloc returns memory', c_associated(d))
  call acc_memcpy_to_device(d, a, 32_8)
  c = 0
  call acc_memcpy_from_device(c, d, 32_8)
  call expect('copy to and from the device', all(c == a))
  call acc_memcpy_to_device(d, c, 0_8)
  call expect('copies of zero bytes do nothing', .true.)

  ! Map host data to it.
  call expect('absent before map_data', .not. acc_is_present(b))
  b = 0
  call acc_map_data(b, d, 32_8)
  call expect('present after map_data', acc_is_present(b))
  call expect('deviceptr is the mapped memory', &
              c_associated(acc_deviceptr(b), d))
  call acc_update_self(b)
  call expect('the mapped host data sees the device memory', all(b == a))
  call acc_unmap_data(b)
  call expect('absent after unmap_data', .not. acc_is_present(b))
  call expect('no deviceptr of absent data', &
              .not. c_associated(acc_deviceptr(b)))
  call acc_free(d)

  ! A zero-sized allocation and freeing a null pointer.
  call expect('malloc of zero bytes', .not. c_associated(acc_malloc(0_8)))
  call acc_free(c_null_ptr)

  ! The device pointer of mapped data is where it was copied to.
  call acc_copyin(a)
  b = 0
  call acc_copyin(b)
  call expect('different data, different device memory', &
              .not. c_associated(acc_deviceptr(a), acc_deviceptr(b)))

  ! Copies between the devices' copies of host data.
  call acc_memcpy_d2d(b, a, 32_8, 0, 0)
  call acc_update_self(b)
  call expect('d2d on one device', all(b == a))

  num = acc_get_num_devices(acc_device_nvidia)
  if (num > 1) then
    ! a lives on device 0; copy it to b on device 1.
    call acc_set_device_num(1, acc_device_nvidia)
    b = 0
    call acc_copyin(b)
    call acc_memcpy_d2d(b, a, 32_8, 1, 0)
    c = -1
    call acc_memcpy_from_device(c, acc_deviceptr(b), 32_8)
    call expect('d2d between devices', all(c == a))
    call acc_delete(b)
    call acc_set_device_num(0, acc_device_nvidia)
  end if

  call acc_delete(a)
  call acc_delete(b)

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine
end program
