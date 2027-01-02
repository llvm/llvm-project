! Test acc_get_property and acc_get_property_string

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
  integer(acc_device_kind) :: def
  integer(acc_device_property_kind), parameter :: strings(3) = &
      [acc_property_name, acc_property_vendor, acc_property_driver]
  character(len=256) :: s, s2
  character(len=1) :: short
  integer :: i, n, num

  def = acc_get_device_type()
  n = acc_get_num_devices(def)
  num = acc_get_device_num(def)

  ! acc_device_current is the current device, whatever dev_num is.
  call expect('memory of the current device', &
              acc_get_property(n + 5, acc_device_current, &
                               acc_property_memory) == &
              acc_get_property(num, def, acc_property_memory))
  do i = 1, size(strings)
    call acc_get_property_string(n + 5, acc_device_current, strings(i), s)
    call acc_get_property_string(num, def, strings(i), s2)
    call expect('string of the current device', s == s2)
    ! The value is truncated to the length of the string.
    call acc_get_property_string(num, def, strings(i), short)
    call expect('truncated string', short == s2(1:1))
  end do

  call expect('free memory is at most the memory', &
              acc_get_property(num, def, acc_property_free_memory) <= &
              acc_get_property(num, def, acc_property_memory))

  ! The host shares memory with the program.
  if (acc_get_num_devices(acc_device_host) > 0) &
    call expect('the host shares memory', &
                acc_get_property(0, acc_device_host, &
                                 acc_property_shared_memory_support) /= 0)

  ! A device that does not exist has no properties.
  call expect('invalid device number', &
              acc_get_property(n, def, acc_property_memory) == 0)
  call expect('negative device number', &
              acc_get_property(-1, def, acc_property_memory) == 0)
  call expect('no device type', &
              acc_get_property(0, acc_device_none, acc_property_memory) == 0)
  call acc_get_property_string(n, def, acc_property_name, s)
  call expect('string of an invalid device number', s == ' ')

  ! A property that the routine does not return has no value.
  call expect('string property as an integer', &
              acc_get_property(num, def, acc_property_name) == 0)
  call acc_get_property_string(num, def, acc_property_memory, s)
  call expect('integer property as a string', s == ' ')

  print '(A)', 'PASS'
end program
