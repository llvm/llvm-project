! Test that misuse of the data directives and of the runtime routines is
! reported with a message, instead of corrupting memory or crashing somewhere
! else. Each case runs the program with the case as its argument.

! RUN: %libacctarget-compile-fortran-generic
! RUN: %not --crash %t present_compute 2>&1 | %fcheck-generic --check-prefix=PRESENT
! RUN: %not --crash %t present_data 2>&1 | %fcheck-generic --check-prefix=PRESENT
! RUN: %not --crash %t update_self 2>&1 | %fcheck-generic --check-prefix=UPDATE
! RUN: %not --crash %t update_device 2>&1 | %fcheck-generic --check-prefix=UPDATE
! RUN: %not --crash %t exit_delete 2>&1 | %fcheck-generic --check-prefix=ABSENT
! RUN: %not --crash %t exit_copyout 2>&1 | %fcheck-generic --check-prefix=ABSENT
! RUN: %not --crash %t api_copyout 2>&1 | %fcheck-generic --check-prefix=ABSENT
! RUN: %not --crash %t api_delete 2>&1 | %fcheck-generic --check-prefix=ABSENT
! RUN: %not --crash %t api_update_self 2>&1 | %fcheck-generic --check-prefix=UPDATE
! RUN: %not --crash %t api_update_device 2>&1 | %fcheck-generic --check-prefix=UPDATE
! RUN: %not --crash %t map_null 2>&1 | %fcheck-generic --check-prefix=MAP
! RUN: %not --crash %t unmap_unmapped 2>&1 | %fcheck-generic --check-prefix=UNMAP
! RUN: %not --crash %t d2d_absent 2>&1 | %fcheck-generic --check-prefix=D2D
! RUN: %not %t wait_any_negative 2>&1 | %fcheck-generic --check-prefix=WAIT-ANY
! RUN: %not --crash %t bad_device_num 2>&1 | %fcheck-generic --check-prefix=DEVICE-NUM
! RUN: %not --crash %t bad_device_type 2>&1 | %fcheck-generic --check-prefix=DEVICE-TYPE
! RUN: %not --crash %t not_host_device_type 2>&1 | %fcheck-generic --check-prefix=NOT-HOST
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! PRESENT: Device mapping does not exist for present argument
! UPDATE: Device mapping does not exist for update
! ABSENT: Device mapping does not exist
! MAP: acc_map_data: invalid arguments
! UNMAP: acc_unmap_data: the host data was not mapped by acc_map_data
! D2D: acc_memcpy_d2d: the destination {{.*}} is not present on device 0
! WAIT-ANY: acc_wait_any: negative count
! DEVICE-NUM: Invalid device number 99 for device type acc_device_nvidia
! DEVICE-TYPE: There are no devices of type acc_device_radeon
! NOT-HOST: The device type acc_device_not_host cannot be selected

program t
  use openacc
  use iso_c_binding
  implicit none
  character(32) :: arg
  real :: a(8), b(8)
  integer :: x, y

  a = 1
  b = 0
  x = 1
  y = 0
  call get_command_argument(1, arg)

  select case (trim(arg))
  ! Data that is not present where the directive needs it to be.
  case ('present_compute')
    !$acc serial present(x) copyout(y)
    y = x
    !$acc end serial
  case ('present_data')
    !$acc data present(a)
    !$acc end data
  case ('update_self')
    !$acc update self(a)
  case ('update_device')
    !$acc update device(a)
  case ('exit_delete')
    !$acc exit data delete(a)
  case ('exit_copyout')
    !$acc exit data copyout(a)
  case ('api_copyout')
    call acc_copyout(a)
  case ('api_delete')
    call acc_delete(a, 32_8)
  case ('api_update_self')
    call acc_update_self(a, 32_8)
  case ('api_update_device')
    call acc_update_device(a)

  ! Invalid arguments of the routines.
  case ('map_null')
    call acc_map_data(a, c_null_ptr, 32_8)
  case ('unmap_unmapped')
    call acc_unmap_data(a)
  case ('d2d_absent')
    call acc_memcpy_d2d(a, b, 32_8, 0, 0)
  case ('wait_any_negative')
    y = acc_wait_any(-1, [1_8])
  case ('bad_device_num')
    call acc_set_device_num(99, acc_device_nvidia)
  case ('bad_device_type')
    call acc_set_device_type(acc_device_radeon)
  case ('not_host_device_type')
    call acc_set_device_type(acc_device_not_host)
  case default
    print '(2A)', 'unknown case ', trim(arg)
  end select
end program
