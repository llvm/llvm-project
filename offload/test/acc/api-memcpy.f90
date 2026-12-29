! Test acc_memcpy_to_device, acc_memcpy_from_device, acc_memcpy_device and
! acc_memcpy_d2d, and their asynchronous forms

! RUN: %libacctarget-compile-fortran-generic
! RUN: env LIBOMPTARGET_DEBUG=1 %libacctarget-run-generic 2> %t.dbg \
! RUN:   | %fcheck-generic
! RUN: %if libomptarget-debug %{ %fcheck-generic --check-prefix=DBG \
! RUN:   --input-file=%t.dbg %}
! RUN: %not --crash %libacctarget-run-generic copynull 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=COPYNULL
! RUN: %not --crash %libacctarget-run-generic d2dnum 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=D2DNUM
! RUN: %not --crash %libacctarget-run-generic d2dabsent 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=D2DABSENT
! RUN: %not --crash %libacctarget-run-generic badasync 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=BADASYNC
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

! Copies of zero bytes, and within the same device memory, take no action.
! DBG: enter acc_memcpy_to_device(0x0, {{.*}}, 0)
! DBG-NEXT: exit  acc_memcpy_to_device
! DBG: enter acc_memcpy_from_device({{.*}}, 0x0, 0)
! DBG-NEXT: exit  acc_memcpy_from_device
! DBG: enter acc_memcpy_device(0x0, 0x0, 0)
! DBG-NEXT: exit  acc_memcpy_device
! DBG: enter acc_memcpy_d2d({{.*}}, {{.*}}, 0, {{.*}})
! DBG-NEXT: exit  acc_memcpy_d2d
! DBG: enter acc_memcpy_device([[P:0x[0-9a-f]+]], [[P]], 32)
! DBG-NEXT: exit  acc_memcpy_device

! COPYNULL: acc_memcpy_to_device: null pointer
! COPYNULL-NOT: FAIL

! D2DNUM: invalid device number
! D2DNUM-NOT: FAIL

! The data is reported not present only if it is not in shared memory.
! D2DABSENT: EXPECT: [[MSG:.*]]
! D2DABSENT: [[MSG]]
! D2DABSENT-NOT: FAIL

! BADASYNC: Invalid async argument
! BADASYNC-NOT: FAIL

program t
  use openacc
  use libacctarget_test
  use iso_c_binding
  use iso_fortran_env, only: output_unit
  implicit none
  integer, parameter :: n = 8, nbytes = 4 * n
  integer(acc_handle_kind), parameter :: q = 3
  real, target :: a(n), b(n), c(n), e(n)
  type(c_ptr) :: d, d2
  integer(acc_device_kind) :: def
  character(len=16) :: mode
  integer :: i, num, ndev, other
  logical :: shared

  def = acc_get_device_type()
  num = acc_get_device_num(def)
  ndev = acc_get_num_devices(def)
  ! Host data that is not mapped is present only if it is in shared memory.
  shared = acc_is_present(b)
  a = [(real(i), i = 1, n)]

  call get_command_argument(1, mode)
  if (mode == 'copynull') then
    call acc_memcpy_to_device(c_null_ptr, a, nbytes)
    print '(A)', 'FAIL: a null pointer is copied to'
  else if (mode == 'd2dnum') then
    call acc_memcpy_d2d(b, a, nbytes, ndev, num)
    print '(A)', 'FAIL: an invalid device number is copied to'
  else if (mode == 'd2dabsent') then
    ! Data in shared memory aborts too, after no error.
    if (shared) then
      print '(A)', 'EXPECT: no error in shared memory'
    else
      print '(A)', 'EXPECT: is not present on device'
    end if
    flush(output_unit)
    call acc_memcpy_d2d(b, a, nbytes, num, num)
    print '(A)', 'no error in shared memory'
    flush(output_unit)
    call abort()
  else if (mode == 'badasync') then
    call acc_memcpy_to_device_async(acc_malloc(nbytes), a, nbytes, &
                                    -100_acc_handle_kind)
    print '(A)', 'FAIL: an invalid async argument is accepted'
  end if

  ! Device memory that no host data is mapped to: copies to it, within it and
  ! back.
  d = acc_malloc(nbytes)
  d2 = acc_malloc(nbytes)
  call acc_memcpy_to_device(d, a, nbytes)
  call acc_memcpy_device(d2, d, nbytes)
  c = 0
  call acc_memcpy_from_device(c, d2, nbytes)
  call expect('copies to, within and from the device', all(c == a))

  ! The asynchronous copies run in order on their queue, and are done once it
  ! is waited for.
  e = 2 * a
  call acc_memcpy_to_device_async(d2, e, nbytes, q)
  call acc_memcpy_device_async(d, d2, nbytes, q)
  c = 0
  call acc_memcpy_from_device_async(c, d, nbytes, q)
  call acc_wait(q)
  call expect('async copies to, within and from the device', all(c == e))

  ! acc_async_noval is the default queue, and acc_async_sync is synchronous.
  call acc_memcpy_to_device_async(d, a, nbytes, acc_async_noval)
  call acc_wait(acc_async_noval)
  c = 0
  call acc_memcpy_from_device_async(c, d, nbytes, acc_async_sync)
  call expect('copies on the default and synchronous queues', all(c == a))

  ! Copies of zero bytes take no action, also with null pointers.
  call acc_memcpy_to_device(c_null_ptr, a, 0)
  call acc_memcpy_from_device(c, c_null_ptr, 0)
  call acc_memcpy_device(c_null_ptr, c_null_ptr, 0)
  call acc_memcpy_d2d(b, a, 0, num, num)
  call acc_memcpy_device(d2, d2, nbytes)
  call acc_free(d2)

  if (shared) then
    b = 0
    call acc_memcpy_d2d(b, a, nbytes, num, num)
    call expect('d2d in shared memory', all(b == a))
    b = 0
    call acc_memcpy_d2d_async(b, a, nbytes, num, num, q)
    call acc_wait(q)
    call expect('d2d_async in shared memory', all(b == a))
  else
    ! acc_map_data does not move data: the device memory keeps the copy.
    b = 0
    call acc_map_data(b, d, nbytes)
    c = 0
    call acc_memcpy_from_device(c, acc_deviceptr(b), nbytes)
    call expect('the mapped memory holds the copied data', all(c == a))

    ! Copies between the device copies of host data.
    d2 = acc_malloc(nbytes)
    call acc_map_data(c, d2, nbytes)
    call acc_memcpy_d2d(c, b, nbytes, num, num)
    e = 0
    call acc_memcpy_from_device(e, d2, nbytes)
    call expect('d2d on one device', all(e == a))
    e = 0
    call acc_memcpy_to_device(d2, e, nbytes)
    call acc_memcpy_d2d_async(c, b, nbytes, num, num, q)
    call acc_memcpy_from_device_async(e, d2, nbytes, q)
    call acc_wait(q)
    call expect('d2d_async on one device', all(e == a))
    call acc_unmap_data(c)
    call acc_free(d2)

    if (ndev > 1) then
      other = mod(num + 1, ndev)
      call acc_set_device_num(other, def)
      d2 = acc_malloc(nbytes)
      call acc_map_data(c, d2, nbytes)
      call acc_memcpy_d2d(c, b, nbytes, other, num)
      e = 0
      call acc_memcpy_from_device(e, d2, nbytes)
      call expect('d2d between devices', all(e == a))
      call acc_unmap_data(c)
      call acc_free(d2)
      call acc_set_device_num(num, def)
    end if

    ! acc_unmap_data keeps the device memory.
    call acc_unmap_data(b)
    c = 0
    call acc_memcpy_from_device(c, d, nbytes)
    call expect('unmap_data keeps the device memory', all(c == a))
  end if
  call acc_free(d)

  print '(A)', 'PASS'
end program
