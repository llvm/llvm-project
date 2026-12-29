! Test acc_map_data, acc_unmap_data, acc_deviceptr, acc_hostptr and
! acc_is_present

! RUN: %libacctarget-compile-fortran-generic
! RUN: %libacctarget-run-generic | %fcheck-generic
! RUN: %not --crash %libacctarget-run-generic mapnull 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=MAPNULL
! RUN: %not --crash %libacctarget-run-generic mapzero 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=MAPZERO
! RUN: %not --crash %libacctarget-run-generic noncontig 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=NONCONTIG
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

! MAPNULL: acc_map_data: null pointer
! MAPNULL-NOT: FAIL

! MAPZERO: acc_map_data: zero bytes
! MAPZERO-NOT: FAIL

! NONCONTIG: acc_is_present: the data section is not contiguous
! NONCONTIG-NOT: FAIL

program t
  use openacc
  use libacctarget_test
  use iso_c_binding
  implicit none
  integer, parameter :: n = 8, nbytes = 4 * n
  real, target :: a(n), b(n)
  real, pointer :: p => null()
  type(c_ptr) :: d
  character(len=16) :: mode
  logical :: shared

  ! Host data that is not mapped is present only if it is in shared memory.
  shared = acc_is_present(b)

  call get_command_argument(1, mode)
  if (mode == 'mapnull') then
    call acc_map_data(b, c_null_ptr, nbytes)
    print '(A)', 'FAIL: a null pointer is mapped'
  else if (mode == 'mapzero') then
    call acc_map_data(b, acc_malloc(nbytes), 0)
    print '(A)', 'FAIL: zero bytes are mapped'
  else if (mode == 'noncontig') then
    if (acc_is_present(a(1:n:2))) continue
    print '(A)', 'FAIL: a non-contiguous section is tested'
  end if

  call expect('hostptr of a null pointer', &
              .not. c_associated(acc_hostptr(c_null_ptr)))
  call expect('a null pointer is present', acc_is_present(p, 4))
  call expect('a null pointer with zero bytes is present', &
              acc_is_present(p, 0))

  d = acc_malloc(nbytes)
  if (shared) then
    ! Data in shared memory is present at its host address.
    call expect('present in shared memory with bytes', &
                acc_is_present(b(n), 4))
    call expect('assumed-size in shared memory', assumed_size_present(b))
    call expect('deviceptr in shared memory', &
                c_associated(acc_deviceptr(b), c_loc(b)))
    call expect('hostptr in shared memory', &
                c_associated(acc_hostptr(c_loc(b(3))), c_loc(b(3))))
  else
    call expect('no deviceptr before map_data', &
                .not. c_associated(acc_deviceptr(b)))
    call expect('no hostptr of unmapped memory', &
                .not. c_associated(acc_hostptr(d)))

    ! acc_map_data makes the host data present in the given device memory.
    b = 0
    call acc_map_data(b, d, nbytes)
    call expect('present after map_data', acc_is_present(b))
    call expect('present with bytes', acc_is_present(b(2), 4 * (n - 1)))
    call expect('zero byte is_present succeeds', acc_is_present(b(n), 0))
    call expect('not present beyond the data', &
                .not. acc_is_present(b(n), 8))
    call expect('assumed-size present after map_data', &
                assumed_size_present(b))
    call expect('deviceptr is the mapped memory', &
                c_associated(acc_deviceptr(b), d))
    call expect('deviceptr of an element', &
                c_associated(acc_deviceptr(b(3)), offset(d, 8)))
    call expect('hostptr of the mapped memory', &
                c_associated(acc_hostptr(d), c_loc(b)))
    call expect('hostptr of an element', &
                c_associated(acc_hostptr(offset(d, 8)), c_loc(b(3))))
    call expect('no data movement by map_data', all(b == 0))

    ! acc_unmap_data ends the data lifetime.
    call acc_unmap_data(b)
    call expect('absent after unmap_data', .not. acc_is_present(b))
    call expect('assumed-size absent after unmap_data', &
                .not. assumed_size_present(b))
    call expect('no deviceptr after unmap_data', &
                .not. c_associated(acc_deviceptr(b)))
    call expect('no hostptr after unmap_data', &
                .not. c_associated(acc_hostptr(d)))
  end if
  call acc_free(d)

  print '(A)', 'PASS'

contains
  ! The size of an assumed-size array is unknown: it is present if its first
  ! element is.
  logical function assumed_size_present(x)
    real :: x(*)
    assumed_size_present = acc_is_present(x)
  end function

  ! The address bytes bytes after ptr.
  type(c_ptr) function offset(ptr, bytes)
    type(c_ptr), intent(in) :: ptr
    integer, intent(in) :: bytes
    offset = transfer(transfer(ptr, 0_c_intptr_t) + bytes, c_null_ptr)
  end function
end program
