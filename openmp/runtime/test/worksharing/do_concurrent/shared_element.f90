! A DO CONCURRENT loop mapped to OpenMP runs its iterations on several threads,
! which share the variables of unspecified locality. Each iteration below
! stores to an element of such a variable, `buf`, and then reads it back
! several times.
! Iterations far apart in the iteration space use the same element, so they
! likely run on different threads. An iteration may only reference what it
! defined itself (F2023 11.1.7.5), so each read must give the iteration's own
! store, not that of another thread.
!
! Without forwarding, a read can see another thread's store; with a few
! threads, that happens in nearly every run of this program. Optimizations are
! disabled so that LLVM does not remove a reload that the conversion leaves.

! RUN: %flang %flags %openmp_flags -O0 -fdo-concurrent-to-openmp=host %s -o %t.exe
! RUN: env OMP_NUM_THREADS=4 %t.exe | FileCheck %s

! CHECK: PASS

program shared_element
  implicit none
  integer, parameter :: nbuf = 1024, n = 8 * nbuf
  integer :: slot(n), res(n), buf(nbuf)
  integer :: i, r

  do i = 1, n
    slot(i) = mod(i - 1, nbuf) + 1
  end do
  do r = 1, 100
    call compute(slot, buf, res)
    do i = 1, n
      if (res(i) /= 36 * i) then
        print *, 'FAIL: run', r, 'res(', i, ') =', res(i)
        stop 1
      end if
    end do
  end do
  print *, 'PASS'
contains
  subroutine compute(slot, buf, res)
    integer, intent(in) :: slot(:)
    integer, intent(inout) :: buf(:)
    integer, intent(out) :: res(:)
    integer :: i, j, k, s
    do concurrent (i = 1:size(slot)) local(j, k, s)
      k = slot(i)
      buf(k) = i
      s = 0
      do j = 1, 8
        s = s + j * buf(k)
      end do
      res(i) = s
    end do
  end subroutine
end program
