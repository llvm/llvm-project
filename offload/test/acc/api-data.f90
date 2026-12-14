! Test the data routines of the OpenACC runtime API: reference counting,
! presence and the transfers of copyin, copyout, update and friends, for
! contiguous ranges (with a byte count) and for Fortran arrays.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  implicit none
  integer, parameter :: n = 8
  real :: a(n), b(n), c(2, 3), d(2, 3)
  real, allocatable :: al(:)
  integer :: i

  a = [(real(i), i = 1, n)]

  ! copyin transfers, and makes the data present.
  call expect('absent before copyin', .not. acc_is_present(a))
  call acc_copyin(a, 32_8)
  call expect('present after copyin', acc_is_present(a))
  call expect('whole range present', acc_is_present(a, 32_8))
  call expect('larger range is not present', .not. acc_is_present(a, 64_8))
  call expect('element present', acc_is_present(a(3), 4_8))
  call peek(a, n, b)
  call expect('copyin transfers', all(b == a))

  ! update_device and update_self move data in either direction.
  a = 100
  call acc_update_device(a, 32_8)
  call peek(a, n, b)
  call expect('update_device', all(b == 100))
  b = 7
  call acc_memcpy_to_device(acc_deviceptr(a), b, 32_8)
  call acc_update_self(a, 32_8)
  call expect('update_self', all(a == 7))

  ! The dynamic reference count: a second copyin only counts, and only the
  ! last copyout transfers and removes the data.
  call acc_copyin(a, 32_8)
  a = 2
  call acc_copyout(a, 32_8)
  call expect('present with one reference left', acc_is_present(a))
  call expect('no transfer for the first copyout', all(a == 2))
  call acc_copyout(a, 32_8)
  call expect('last copyout removes the data', .not. acc_is_present(a))
  call expect('last copyout transfers', all(a == 7))

  ! delete removes without transferring.
  call acc_copyin(a, 32_8)
  a = 3
  call acc_delete(a, 32_8)
  call expect('delete removes the data', .not. acc_is_present(a))
  call expect('delete does not transfer', all(a == 3))

  ! create makes the data present without transferring.
  call acc_create(a, 32_8)
  call expect('present after create', acc_is_present(a))
  call acc_delete(a, 32_8)
  call expect('absent after create and delete', .not. acc_is_present(a))

  ! The finalize variants ignore the reference count.
  call acc_copyin(a, 32_8)
  call acc_copyin(a, 32_8)
  call acc_copyin(a, 32_8)
  call acc_delete_finalize(a, 32_8)
  call expect('delete_finalize', .not. acc_is_present(a))
  a = 4
  call acc_copyin(a, 32_8)
  call acc_copyin(a, 32_8)
  a = 5
  call acc_copyout_finalize(a, 32_8)
  call expect('copyout_finalize', .not. acc_is_present(a))
  call expect('copyout_finalize transfers', all(a == 4))

  ! The Fortran array forms have no byte count.
  c = reshape([(real(i), i = 1, 6)], [2, 3])
  call acc_copyin(c)
  call expect('array present after copyin', acc_is_present(c))
  call acc_update_self(c)
  c = 0
  call acc_update_device(c)
  d = -1
  call acc_update_self(c)
  call expect('array update_device and update_self', all(c == 0))
  call acc_copyout(c)
  call expect('array absent after copyout', .not. acc_is_present(c))

  ! An allocatable array, and a section of an array.
  allocate(al(10))
  al = 5
  call acc_create(al)
  call expect('allocatable present after create', acc_is_present(al))
  call acc_delete(al)
  call expect('allocatable absent after delete', .not. acc_is_present(al))

  call acc_copyin(a(2:5))
  call expect('section present', acc_is_present(a(2:5)))
  call expect('array is not present when only a section is', &
              .not. acc_is_present(a))
  call acc_delete(a(2:5))

  ! Older spellings of copyin and create.
  call acc_pcopyin(a)
  call expect('pcopyin', acc_is_present(a))
  call acc_present_or_copyin(a, 32_8)
  call acc_pcreate(a)
  call acc_present_or_create(a, 32_8)
  call acc_delete_finalize(a)
  call expect('older spellings count references', .not. acc_is_present(a))

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine

  ! The value of the device copy of a.
  subroutine peek(a, n, out)
    integer, intent(in) :: n
    real :: a(n), out(n)
    call acc_memcpy_from_device(out, acc_deviceptr(a), int(4 * n, 8))
  end subroutine
end program
