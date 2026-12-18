! Asynchronous execution is not supported yet: the async and wait clauses and
! the wait directive are accepted and everything runs synchronously.

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO
! acc parallel is not yet implemented with
! -fexperimental-openacc-exec yet.
! XFAIL: *

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  implicit none
  integer, parameter :: n = 8
  real :: a(n), b(n)
  integer :: x, y, i

  a = [(real(i), i = 1, n)]
  x = 2
  y = 0

  !$acc enter data copyin(a) async(1)
  call expect('enter data async', acc_is_present(a))
  a = 0
  !$acc update self(a) async(2)
  !$acc wait(2)
  call expect('update self async', all(a == [(real(i), i = 1, n)]))
  a = 5
  !$acc update device(a) async
  !$acc wait
  call acc_memcpy_from_device(b, acc_deviceptr(a), 32_8)
  call expect('update device async', all(b == 5))
  !$acc exit data copyout(a) async(1)
  !$acc wait(1)
  call expect('exit data async', .not. acc_is_present(a))

  !$acc data copyin(x) async(3)
  !$acc serial present(x) copyout(y) async(3)
  y = x * 21
  !$acc end serial
  !$acc wait(3)
  !$acc end data
  call expect('serial async', y == 42)

  !$acc parallel copyin(x) copyout(y) async(4) wait(3, 4)
  y = x * 4
  !$acc end parallel
  !$acc wait(4) async(5)
  !$acc wait(5)
  call expect('parallel async with wait', y == 8)

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine
end program
