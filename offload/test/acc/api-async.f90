! Asynchronous execution is not supported yet: every routine runs
! synchronously. Test that the asynchronous data routines are accepted and
! behave like the synchronous ones. api-queue.f90 tests the wait routines.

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
  integer(acc_handle_kind), parameter :: q = 3
  real :: a(n), b(n), c(2, 4)
  type(c_ptr) :: d
  integer :: i

  a = [(real(i), i = 1, n)]
  c = 1

  ! The data routines.
  call acc_copyin_async(a, 32_8, q)
  call expect('copyin_async', acc_is_present(a))
  a = 0
  call acc_update_self_async(a, 32_8, q)
  call expect('update_self_async', all(a == [(real(i), i = 1, n)]))
  a = 9
  call acc_update_device_async(a, 32_8, q)
  b = 0
  call acc_memcpy_from_device(b, acc_deviceptr(a), 32_8)
  call expect('update_device_async', all(b == 9))
  call acc_wait(q)
  call acc_copyout_async(a, 32_8, q)
  call expect('copyout_async', .not. acc_is_present(a))
  call acc_create_async(a, 32_8, q)
  call expect('create_async', acc_is_present(a))
  call acc_delete_async(a, 32_8, q)
  call expect('delete_async', .not. acc_is_present(a))
  call acc_copyin_async(a, 32_8, q)
  call acc_copyin_async(a, 32_8, q)
  call acc_copyout_finalize_async(a, 32_8, q)
  call expect('copyout_finalize_async', .not. acc_is_present(a))
  call acc_copyin_async(a, 32_8, q)
  call acc_copyin_async(a, 32_8, q)
  call acc_delete_finalize_async(a, 32_8, q)
  call expect('delete_finalize_async', .not. acc_is_present(a))

  ! The Fortran array forms.
  call acc_copyin_async(c, q)
  call expect('array copyin_async', acc_is_present(c))
  call acc_update_self_async(c, q)
  call acc_update_device_async(c, q)
  call acc_copyout_async(c, q)
  call expect('array copyout_async', .not. acc_is_present(c))
  call acc_create_async(c, q)
  call acc_delete_async(c, q)
  call acc_create_async(c, q)
  call acc_delete_finalize_async(c, q)
  call acc_copyin_async(c, q)
  call acc_copyout_finalize_async(c, q)
  call expect('array finalize', .not. acc_is_present(c))

  ! The copies.
  d = acc_malloc(32_8)
  call acc_memcpy_to_device_async(d, a, 32_8, q)
  b = 0
  call acc_memcpy_from_device_async(b, d, 32_8, q)
  call expect('memcpy_async', all(b == a))
  call acc_free(d)

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine
end program
