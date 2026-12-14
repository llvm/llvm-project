! Test the data directives: data, enter data, exit data and update, with their
! clauses, on arrays.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  implicit none
  integer, parameter :: n = 8
  real :: a(n), b(n), v(n), m(4, 4)
  logical :: flag
  integer :: i

  a = [(real(i), i = 1, n)]
  v = 42

  ! A data region maps for its extent.
  !$acc data copyin(a)
  call expect('present in data', acc_is_present(a))
  a = 5
  !$acc update device(a)
  call peek(a, n, b)
  call expect('update device', all(b == 5))
  call acc_memcpy_to_device(acc_deviceptr(a), v, 32_8)
  !$acc update self(a)
  call expect('update self', all(a == 42))
  !$acc end data
  call expect('absent after data', .not. acc_is_present(a))

  ! copy transfers in and out.
  a = 1
  !$acc data copy(a)
  call peek(a, n, b)
  call expect('copy transfers in', all(b == 1))
  call acc_memcpy_to_device(acc_deviceptr(a), v, 32_8)
  !$acc end data
  call expect('copy transfers out', all(a == 42))

  ! copyin does not transfer back, copyout and create do not transfer in.
  a = 1
  !$acc data copyin(a)
  call acc_memcpy_to_device(acc_deviceptr(a), v, 32_8)
  !$acc end data
  call expect('copyin does not transfer out', all(a == 1))
  !$acc data copyout(a)
  call acc_memcpy_to_device(acc_deviceptr(a), v, 32_8)
  !$acc end data
  call expect('copyout transfers out', all(a == 42))
  a = 1
  !$acc data create(a)
  call expect('create is present', acc_is_present(a))
  !$acc end data
  call expect('create does not transfer out', all(a == 1))

  ! Nested regions share the data.
  !$acc data copyin(a)
  !$acc data copyin(a)
  !$acc end data
  call expect('present after the inner region', acc_is_present(a))
  !$acc data present(a)
  call expect('present clause', acc_is_present(a))
  !$acc end data
  !$acc end data
  call expect('absent after both', .not. acc_is_present(a))

  ! enter data and exit data, with their reference count.
  a = 1
  !$acc enter data copyin(a)
  !$acc enter data copyin(a)
  call expect('present after enter data', acc_is_present(a))
  a = 2
  !$acc exit data delete(a)
  call expect('present after one exit', acc_is_present(a))
  !$acc exit data copyout(a)
  call expect('absent after both exits', .not. acc_is_present(a))
  call expect('copyout copied the data back', all(a == 1))

  a = 3
  !$acc enter data create(a)
  !$acc enter data copyin(a)
  !$acc exit data delete(a) finalize
  call expect('finalize', .not. acc_is_present(a))

  ! An if clause decides.
  flag = .false.
  !$acc enter data copyin(a) if(flag)
  call expect('enter data if false', .not. acc_is_present(a))
  flag = .true.
  !$acc enter data copyin(a) if(flag)
  call expect('enter data if true', acc_is_present(a))
  flag = .false.
  a = 7
  !$acc update device(a) if(flag)
  call peek(a, n, b)
  call expect('update if false', all(b == 3))
  flag = .true.
  !$acc update device(a) if(flag)
  call peek(a, n, b)
  call expect('update if true', all(b == 7))
  !$acc exit data delete(a)

  ! Multi-dimensional arrays. (Array sections in data clauses are not lowered
  ! with an element size by the compiler yet.)
  m = reshape([(real(i), i = 1, 16)], [4, 4])
  !$acc data copyin(m)
  call expect('matrix present', acc_is_present(m))
  m = 0
  !$acc update self(m)
  call expect('matrix update', all(m == reshape([(real(i), i = 1, 16)], &
                                                 [4, 4])))
  !$acc end data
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
