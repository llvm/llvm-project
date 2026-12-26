! Test acc_init, acc_init_device, acc_shutdown and acc_shutdown_device (OpenACC
! 3.4, sections 3.2.7 and 3.2.8).

! RUN: %libacctarget-compile-fortran-generic
! RUN: %libacctarget-run-generic | %fcheck-generic
! RUN: %not --crash %libacctarget-run-generic badnum 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=BADNUM
! RUN: %not --crash %libacctarget-run-generic none 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=NONE
! RUN: %not --crash %libacctarget-run-generic unavailable 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=UNAVAILABLE
! REQUIRES: flang, libacctarget, host

! CHECK-NOT: FAIL
! CHECK: PASS

! BADNUM: Invalid device number
! BADNUM-NOT: FAIL

! NONE: There are no devices of type
! NONE-NOT: FAIL

! UNAVAILABLE: {{There are no devices of type|SKIP: every device type has devices}}
! UNAVAILABLE-NOT: FAIL

program t
  use openacc
  use libacctarget_test
  implicit none
  integer(acc_device_kind), parameter :: types(4) = &
      [acc_device_nvidia, acc_device_radeon, acc_device_intelgpu, &
       acc_device_host]
  integer(acc_device_kind) :: def
  character(len=16) :: mode
  integer :: i, n, counts(4)

  call libacctarget_init_all_devices()
  def = acc_get_device_type()
  n = acc_get_num_devices(def)
  do i = 1, size(types)
    counts(i) = acc_get_num_devices(types(i))
  end do

  call get_command_argument(1, mode)
  if (mode == 'badnum') then
    call acc_init_device(n, def)
    print '(A)', 'FAIL: an invalid device number is initialized'
  else if (mode == 'none') then
    call acc_init(acc_device_none)
    print '(A)', 'FAIL: acc_device_none is initialized'
  else if (mode == 'unavailable') then
    ! A type without devices cannot be initialized.
    do i = 1, size(types)
      if (counts(i) == 0) then
        call acc_init(types(i))
        print '(A)', 'FAIL: a type without devices is initialized'
      end if
    end do
    ! Abort to satisfy the RUN line when there is nothing to test.
    print '(A)', 'SKIP: every device type has devices'
    call abort()
  end if

  ! Every type with devices can be initialized, and initializing a device
  ! selects its type and number.
  do i = 1, size(types)
    n = counts(i)
    if (n == 0) cycle
    call acc_init(types(i))
    call expect('init selects the type', acc_get_device_type() == types(i))
    call acc_init_device(n - 1, types(i))
    call expect('init_device selects the type', &
                acc_get_device_type() == types(i))
    call expect('init_device selects the device', &
                acc_get_device_num(types(i)) == n - 1)
    ! Initializing it again without a shutdown takes no action.
    call acc_init_device(n - 1, types(i))
    call expect('initializing again', acc_get_num_devices(types(i)) == n)
    ! acc_device_current, and acc_device_not_host if it is not the host, is the
    ! selected type.
    call acc_init(acc_device_current)
    call expect('init current', acc_get_device_type() == types(i))
    if (types(i) /= acc_device_host) then
      call acc_init(acc_device_not_host)
      call expect('init not_host', acc_get_device_type() == types(i))
    end if
  end do
  call acc_init(acc_device_default)
  call expect('init default', acc_get_device_type() == def)

  ! A device that was shut down can be initialized again. Shutting down the
  ! host is undefined.
  do i = 1, size(types)
    n = counts(i)
    if (types(i) == acc_device_host .or. n == 0) cycle
    call acc_shutdown_device(n - 1, types(i))
    call acc_init_device(n - 1, types(i))
    call expect('device initialized again', &
                acc_get_device_num(types(i)) == n - 1)
    call acc_shutdown(types(i))
    call acc_init(types(i))
    call expect('type initialized again', acc_get_device_type() == types(i))
    call acc_shutdown(acc_device_current)
    call acc_init(acc_device_current)
    call expect('current initialized again', acc_get_device_type() == types(i))
    call acc_shutdown(acc_device_not_host)
    call acc_init(acc_device_not_host)
    call expect('not_host initialized again', &
                acc_get_device_type() == types(i))
  end do

  ! Initializing and shutting down devices does not change the devices that
  ! are available.
  do i = 1, size(types)
    call expect('the number of devices is unchanged', &
                acc_get_num_devices(types(i)) == counts(i))
  end do

  call libacctarget_deinit()
  print '(A)', 'PASS'
end program
