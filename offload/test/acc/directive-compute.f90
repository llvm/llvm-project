! Test the compute constructs, serial, parallel and kernels, with their data
! clauses on scalars. (Indexing arrays, private and firstprivate in compute
! constructs are not supported by the compiler yet.)

! RUN: %libacctarget-compile-fortran-run-and-check-generic
! REQUIRES: flang, libacctarget, nvidiagpu
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO
! acc parallel and acc kernels are not yet implemented with
! -fexperimental-openacc-exec yet.
! XFAIL: *

! CHECK-NOT: FAIL
! CHECK: PASS

program t
  use openacc
  implicit none
  integer :: x, y, z, w
  real :: r, s
  logical :: flag

  x = 3
  y = 0
  z = 10

  ! copyin, copyout and copy.
  !$acc serial copy(z) copyin(x) copyout(y)
  y = x + 1
  z = z + y
  !$acc end serial
  call expect('copyout', y == 4)
  call expect('copy', z == 14)
  call expect('copyin is unchanged', x == 3)

  ! create: a device-only temporary.
  !$acc serial create(w) copyout(y)
  w = 4
  y = w * 2
  !$acc end serial
  call expect('create', y == 8)

  ! The same with the other constructs.
  !$acc parallel copyin(x) copyout(y)
  y = x * 7
  !$acc end parallel
  call expect('parallel', y == 21)
  !$acc kernels copyin(x) copyout(y)
  y = x * 5
  !$acc end kernels
  call expect('kernels', y == 15)

  ! Other types.
  r = 1.5
  !$acc serial copyin(r) copyout(s)
  s = r * 4.0
  !$acc end serial
  call expect('real', s == 6.0)

  ! present, for data that is already on the device.
  !$acc data copyin(x)
  call expect('present before the construct', acc_is_present(x))
  !$acc parallel present(x) copyout(y)
  y = x + 100
  !$acc end parallel
  !$acc end data
  call expect('present', y == 103)

  ! A copy on an enclosing data construct is only transferred when it ends.
  !$acc data copy(z)
  !$acc serial present(z)
  z = z + 1
  !$acc end serial
  call expect('the host copy is not updated inside the data construct', &
              z == 14)
  !$acc end data
  call expect('the host copy is updated after the data construct', z == 15)

  ! Several constructs one after the other.
  w = 0
  !$acc serial copy(w)
  w = w + 1
  !$acc end serial
  !$acc serial copy(w)
  w = w + 10
  !$acc end serial
  !$acc serial copy(w)
  w = w + 100
  !$acc end serial
  call expect('consecutive constructs', w == 111)

  ! An if clause that is false runs the construct on the host.
  flag = .false.
  y = 0
  !$acc serial if(flag) copyout(y)
  y = 77
  !$acc end serial
  call expect('if(.false.)', y == 77)

  print '(A)', 'PASS'

contains
  subroutine expect(label, cond)
    character(*), intent(in) :: label
    logical, intent(in) :: cond
    if (.not. cond) print '(2A)', 'FAIL: ', label
  end subroutine
end program
