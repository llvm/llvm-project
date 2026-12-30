! Test acc_malloc and acc_free

! RUN: %libacctarget-compile-fortran-generic
! RUN: env LIBOMPTARGET_DEBUG=1 %libacctarget-run-generic 2> %t.dbg \
! RUN:   | %fcheck-generic
! RUN: %if libomptarget-debug %{ %fcheck-generic --check-prefix=DBG \
! RUN:   --input-file=%t.dbg %}
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

! DBG: exit  acc_malloc -> [[D:0x[0-9a-f]+]]
! DBG: exit  acc_malloc -> [[D2:0x[0-9a-f]+]]
! DBG: enter acc_malloc(0)
! DBG-NEXT: exit  acc_malloc -> 0x0
! DBG: enter acc_free(0x0)
! DBG-NEXT: exit  acc_free
! DBG: enter acc_free([[D2]])
! DBG: exit  acc_free
! DBG: enter acc_free([[D]])
! DBG: exit  acc_free

program t
  use openacc
  use libacctarget_test
  use iso_c_binding
  implicit none
  type(c_ptr) :: d, d2

  d = acc_malloc(32)
  d2 = acc_malloc(32)
  call expect('malloc', c_associated(d) .and. c_associated(d2))
  call expect('distinct allocations', .not. c_associated(d, d2))
  call expect('malloc of zero bytes', .not. c_associated(acc_malloc(0)))
  call acc_free(c_null_ptr)
  call acc_free(d2)
  call acc_free(d)

  print '(A)', 'PASS'
end program
