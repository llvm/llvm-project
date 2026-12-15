! Executable regression test for -fcheck-already-allocated.
! With the check enabled, ALLOCATE of an allocated allocatable must terminate
! the program with a fatal runtime error naming the object. With the check
! disabled (the default), the same program runs to completion.
!
! UNSUPPORTED: offload-cuda
!
! RUN: %flang %isysroot -L"%libdir" -fcheck-already-allocated %s -o %t.check
! RUN: not --crash env LD_LIBRARY_PATH="$LD_LIBRARY_PATH:%libdir" %t.check 2>&1 | FileCheck %s --check-prefix=ABORT
!
! RUN: %flang %isysroot -L"%libdir" -fno-check-already-allocated %s -o %t.nocheck
! RUN: env LD_LIBRARY_PATH="$LD_LIBRARY_PATH:%libdir" %t.nocheck | FileCheck %s --check-prefix=DONE
!
! The default is -fno-check-already-allocated.
! RUN: %flang %isysroot -L"%libdir" %s -o %t.default
! RUN: env LD_LIBRARY_PATH="$LD_LIBRARY_PATH:%libdir" %t.default | FileCheck %s --check-prefix=DONE

! ABORT: fatal Fortran runtime error{{.*}}: The object 'array' is already allocated
! DONE: done

program allocate_already_allocated
  implicit none
  integer, allocatable :: array(:)

  allocate(array(5))
  array = 1
  ! Second ALLOCATE of an allocated object: an error when the check is on.
  allocate(array(8))
  array = 2
  print *, "done"
end program
