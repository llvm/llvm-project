! Test the asynchronous forms of the data routines: their operations complete
! in order on their queue, and are done once the queue is waited for.

! RUN: %libacctarget-compile-fortran-generic
! RUN: %libacctarget-run-generic | %fcheck-generic
! RUN: %not --crash %libacctarget-run-generic badasync 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=BADASYNC
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

! BADASYNC: Invalid async argument
! BADASYNC-NOT: FAIL

program t
  use openacc
  use libacctarget_test
  implicit none
  integer, parameter :: n = 8, nbytes = 4 * n
  integer(acc_handle_kind), parameter :: q = 3
  real, target :: a(n), b(n), c(n), iota(n)
  character(len=16) :: mode
  integer :: i
  logical :: shared

  ! Host data that is not mapped is present only if it is in shared memory.
  shared = acc_is_present(iota)
  iota = [(real(i), i = 1, n)]
  a = iota

  call get_command_argument(1, mode)
  if (mode == 'badasync') then
    call acc_copyin_async(a, -100_acc_handle_kind)
    print '(A)', 'FAIL: an invalid async argument is accepted'
  end if

  ! Data lifetimes and copies.
  call acc_copyin_async(a, nbytes, q)
  call expect('present after copyin_async', acc_is_present(a))
  call acc_wait(q)
  c = 0
  call acc_memcpy_from_device(c, acc_deviceptr(a), nbytes)
  call expect('copyin_async copies in', all(c == iota))

  c = 2 * iota
  call acc_memcpy_to_device_async(acc_deviceptr(a), c, nbytes, q)
  call acc_update_self_async(a, q)
  call acc_wait(q)
  call expect('update_self_async after memcpy_to_device_async', &
              all(a == 2 * iota))

  a = 7
  call acc_update_device_async(a, nbytes, q)
  c = 0
  call acc_memcpy_from_device_async(c, acc_deviceptr(a), nbytes, q)
  call acc_wait(q)
  call expect('memcpy_from_device_async after update_device_async', &
              all(c == 7))

  call acc_copyout_async(a, q)
  if (.not. shared) &
    call expect('absent after copyout_async', .not. acc_is_present(a))
  call acc_wait(q)
  call expect('copyout_async copies out', all(a == 7))

  call acc_create_async(b, nbytes, q)
  call acc_create_async(b, q)
  call acc_delete_async(b, q)
  call expect('present after create_async', acc_is_present(b))
  call acc_delete_finalize_async(b, nbytes, q)
  if (.not. shared) &
    call expect('absent after delete_finalize_async', .not. acc_is_present(b))
  call acc_wait(q)

  a = iota
  call acc_copyin_async(a, q)
  call acc_copyin_async(a, q)
  call acc_copyout_finalize_async(a, nbytes, q)
  if (.not. shared) &
    call expect('absent after copyout_finalize_async', .not. acc_is_present(a))
  call acc_wait(q)

  ! A data lifetime that ends on a queue does not affect the next one.
  b = iota
  call acc_copyin_async(b, q)
  call acc_delete_async(b, q)
  b = 5 * iota
  call acc_copyin_async(b, q)
  call acc_wait(q)
  c = 0
  call acc_memcpy_from_device(c, acc_deviceptr(b), nbytes)
  call expect('copyin_async of the same data after delete_async', &
              all(c == 5 * iota))
  call acc_delete_async(b, q)
  call acc_copyin_async(b(2:n-1), q)
  call acc_delete_async(b(2:n-1), q)
  b = 6 * iota
  call acc_copyin_async(b, q)
  call acc_wait(q)
  c = 0
  call acc_memcpy_from_device(c, acc_deviceptr(b), nbytes)
  call expect('copyin_async of overlapping data after delete_async', &
              all(c == 6 * iota))
  call acc_delete(b)

  ! The default queue, and synchronous execution.
  a = iota
  call acc_copyin_async(a, acc_async_noval)
  call expect('copyin on the default queue', acc_is_present(a))
  call acc_wait(acc_async_noval)
  c = 3 * iota
  call acc_memcpy_to_device(acc_deviceptr(a), c, nbytes)
  call acc_update_self_async(a, acc_async_sync)
  call expect('update_self_async with acc_async_sync', all(a == c))
  call acc_delete_async(a, acc_async_default)
  call acc_wait_all()

  print '(A)', 'PASS'
end program
