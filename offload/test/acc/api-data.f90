! Test the data routines with reference counters (OpenACC 3.4, sections
! 3.2.18-3.2.20): acc_copyin, acc_create, acc_copyout, acc_delete, their
! finalize forms, acc_update_device and acc_update_self.

! RUN: %libacctarget-compile-fortran-generic
! RUN: %libacctarget-run-generic | %fcheck-generic
! RUN: %not --crash %libacctarget-run-generic null 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=NULL
! RUN: %not --crash %libacctarget-run-generic noncontig 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=NONCONTIG
! RUN: %not --crash %libacctarget-run-generic assumedsize 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ASSUMEDSIZE
! RUN: %not --crash %libacctarget-run-generic copyout 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! RUN: %not --crash %libacctarget-run-generic delete 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! RUN: %not --crash %libacctarget-run-generic update 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! RUN: %not --crash %libacctarget-run-generic delete-assumed 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! RUN: %not --crash %libacctarget-run-generic copyin 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! RUN: %not --crash %libacctarget-run-generic copyout-partly 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! RUN: %not --crash %libacctarget-run-generic map 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=ERROR
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

! NULL: acc_copyin: null pointer
! NULL-NOT: FAIL

! NONCONTIG: acc_update_self: the data section is not contiguous
! NONCONTIG-NOT: FAIL

! ASSUMEDSIZE: acc_copyin: the size of an assumed-size array is unknown
! ASSUMEDSIZE-NOT: FAIL

! The routines report these errors only for data that is not in shared memory.
! ERROR: EXPECT: [[MSG:.*]]
! ERROR: [[MSG]]
! ERROR-NOT: FAIL

program t
  use openacc
  use libacctarget_test
  use iso_c_binding
  use iso_fortran_env, only: output_unit
  implicit none
  integer, parameter :: n = 8, nbytes = 4 * n
  real, target :: a(n), b(n), c(n), m(4, 4)
  real, pointer :: p(:)
  integer(acc_device_kind) :: def
  character(len=16) :: mode
  integer :: i
  logical :: shared

  def = acc_get_device_type()
  ! Host data that is not mapped is present only if it is in shared memory.
  shared = acc_is_present(c)
  a = [(real(i), i = 1, n)]

  call get_command_argument(1, mode)
  if (mode == 'null') then
    p => null()
    call acc_copyin(p, nbytes)
    print '(A)', 'FAIL: a null pointer is copied in'
  else if (mode == 'noncontig') then
    call acc_update_self(a(1:n:2))
    print '(A)', 'FAIL: a non-contiguous section is updated'
  else if (mode == 'assumedsize') then
    call copyin_assumed_size(a)
    print '(A)', 'FAIL: an assumed-size array is copied in'
  else if (mode /= '') then
    call data_error(mode)
    stop
  end if

  if (shared) then
    ! Data in shared memory is present, and the routines take no action.
    call acc_copyin(a)
    call acc_create(b)
    call expect('present in shared memory', &
                acc_is_present(a) .and. acc_is_present(b))
    call acc_update_device(a)
    call acc_update_self(a)
    call acc_copyout(a)
    call acc_delete(b)
    call acc_copyout_finalize(a)
    call acc_delete_finalize(b)
    call expect('still present in shared memory', &
                acc_is_present(a) .and. acc_is_present(b))
    call expect('the data is unchanged', all(a == [(real(i), i = 1, n)]))
  else
    ! acc_copyin starts a data lifetime and copies the data in.
    call acc_copyin(a)
    call expect('present after copyin', acc_is_present(a))
    c = 0
    call acc_memcpy_from_device(c, acc_deviceptr(a), nbytes)
    call expect('copyin copies in', all(c == a))

    ! Present data only gets its dynamic reference counter incremented.
    a = -1
    call acc_copyin(a)
    c = 0
    call acc_memcpy_from_device(c, acc_deviceptr(a), nbytes)
    call expect('copyin of present data does not copy', &
                all(c == [(real(i), i = 1, n)]))

    ! acc_copyout copies out and ends the lifetime when the counter is zero.
    call acc_copyout(a)
    call expect('present while the counter is not zero', acc_is_present(a))
    call expect('no copyout while the counter is not zero', all(a == -1))
    call acc_copyout(a)
    call expect('absent after the last copyout', .not. acc_is_present(a))
    call expect('the last copyout copies out', &
                all(a == [(real(i), i = 1, n)]))

    ! The finalize forms reset the counter.
    call acc_copyin(a)
    call acc_copyin(a)
    c = 2 * a
    call acc_memcpy_to_device(acc_deviceptr(a), c, nbytes)
    call acc_copyout_finalize(a)
    call expect('absent after copyout_finalize', .not. acc_is_present(a))
    call expect('copyout_finalize copies out', all(a == c))
    a = [(real(i), i = 1, n)]

    ! acc_create allocates without a copy, and acc_delete does not copy out.
    b = 5
    call acc_create(b)
    call expect('present after create', acc_is_present(b))
    call acc_memcpy_to_device(acc_deviceptr(b), a, nbytes)
    call acc_create(b)
    call acc_delete(b)
    call expect('present after one delete', acc_is_present(b))
    call acc_delete(b)
    call expect('absent after the last delete', .not. acc_is_present(b))
    call expect('delete does not copy out', all(b == 5))
    call acc_create(b)
    call acc_create(b)
    call acc_delete_finalize(b)
    call expect('absent after delete_finalize', .not. acc_is_present(b))

    ! acc_update_device and acc_update_self copy present data.
    call acc_copyin(a)
    c = -a
    call acc_update_device(c, 0)
    a = 10
    call acc_update_device(a)
    c = 0
    call acc_memcpy_from_device(c, acc_deviceptr(a), nbytes)
    call expect('update_device', all(c == 10))
    c = [(real(i), i = 1, n)]
    call acc_memcpy_to_device(acc_deviceptr(a), c, nbytes)
    call acc_update_self(a(3), 8)
    call expect('update_self of a part', &
                all(a(3:4) == c(3:4)) .and. all(a(1:2) == 10) .and. &
                all(a(5:) == 10))
    call acc_update_self(a)
    call expect('update_self', all(a == c))
    call acc_delete(a)

    ! Contiguous array sections.
    call acc_copyin(a(2:5))
    call expect('a section is present', acc_is_present(a(2:5)))
    call expect('only the section is present', &
                .not. acc_is_present(a(1)) .and. .not. acc_is_present(a(6)))
    call acc_delete(a(2:5))
    call expect('absent after delete of the section', &
                .not. acc_is_present(a(2:5)))
    m = 0
    call acc_create(m(:, 2:3))
    call expect('a 2-d section is present', &
                acc_is_present(m(1, 2), 4 * 8))
    call expect('only the 2-d section is present', &
                .not. acc_is_present(m(4, 1)) .and. &
                .not. acc_is_present(m(1, 4)))
    call acc_delete(m(:, 2:3))

    ! An assumed-size array extends to the end of the present data it starts in.
    call acc_copyin(a)
    a = 0
    call update_self_assumed_size(a(3))
    call expect('update_self of an assumed-size array', &
                all(a(1:2) == 0) .and. all(a(3:) == [(real(i), i = 3, n)]))
    a = -1
    call copyout_assumed_size(a)
    call expect('absent after copyout of an assumed-size array', &
                .not. acc_is_present(a))
    call expect('copyout of an assumed-size array', &
                all(a == [(real(i), i = 1, n)]))
  end if

  print '(A)', 'PASS'

contains
  ! Call the routines of mode, which report an error for data that is not in
  ! shared memory. The expected outcome is printed first, as the error aborts,
  ! and data in shared memory aborts too, after no error.
  subroutine data_error(mode)
    character(*), intent(in) :: mode
    character(:), allocatable :: msg

    select case (mode)
    case ('copyout', 'delete', 'update', 'delete-assumed', 'copyout-partly')
      msg = 'is not present'
    case ('copyin')
      msg = 'Failed to make the host data at'
    case ('map')
      msg = 'is already present'
    case default
      print '(2A)', 'FAIL: unknown mode ', mode
      return
    end select
    if (shared) msg = 'no error in shared memory'
    print '(2A)', 'EXPECT: ', msg
    flush(output_unit)

    select case (mode)
    case ('copyout')
      call acc_copyout(a)
    case ('delete')
      call acc_delete(a)
    case ('update')
      call acc_update_device(a)
    case ('delete-assumed')
      call delete_assumed_size(a)
    case ('copyin')
      call acc_copyin(a(1:4))
      call acc_copyin(a)
    case ('copyout-partly')
      call acc_copyin(a(1:4))
      call acc_copyout(a(3:6))
    case ('map')
      ! OpenACC 3.4, sec. 3.2.21: Mapping data in shared memory is undefined.
      if (.not. shared) then
        call acc_copyin(a(1:4))
        call acc_map_data(a, acc_malloc(nbytes), nbytes)
      end if
    end select
    print '(A)', 'no error in shared memory'
    flush(output_unit)
    call abort()
  end subroutine

  subroutine copyin_assumed_size(x)
    real :: x(*)
    call acc_copyin(x)
  end subroutine

  subroutine update_self_assumed_size(x)
    real :: x(*)
    call acc_update_self(x)
  end subroutine

  subroutine copyout_assumed_size(x)
    real :: x(*)
    call acc_copyout(x)
  end subroutine

  subroutine delete_assumed_size(x)
    real :: x(*)
    call acc_delete(x)
  end subroutine
end program
