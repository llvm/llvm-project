! Test acc-default-async-var (OpenACC 3.4, sections 2.3, 3.2.13 and 3.2.14),
! and the wait and test routines.

! RUN: %libacctarget-compile-fortran-openmp-generic
! RUN: %libacctarget-run-generic 2>&1 | %fcheck-generic
! RUN: %not --crash %libacctarget-run-generic invalid 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=INVALID
! RUN: %not --crash %libacctarget-run-generic noval 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=INVALID
! RUN: %not --crash %libacctarget-run-generic badwait 2>&1 \
! RUN:   | %fcheck-generic --check-prefix=BADARG
! REQUIRES: flang, libacctarget
! UNSUPPORTED: nvptx64-nvidia-cuda-LTO

! CHECK-NOT: FAIL
! CHECK: PASS

! INVALID: Invalid default async argument
! INVALID-NOT: FAIL

! BADARG: Invalid async argument
! BADARG-NOT: FAIL

program t
  use openacc
  use libacctarget_test
  use omp_lib
  implicit none
  integer(acc_handle_kind) :: initial
  integer :: i
  character(len=16) :: mode

  call get_command_argument(1, mode)
  if (mode == 'invalid') then
    call acc_set_default_async(-77_acc_handle_kind)
    print '(A)', 'FAIL: an invalid default async is accepted'
  else if (mode == 'noval') then
    call acc_set_default_async(acc_async_noval)
    print '(A)', 'FAIL: acc_async_noval is accepted as the default async'
  else if (mode == 'badwait') then
    call acc_wait(-77_acc_handle_kind)
    print '(A)', 'FAIL: an invalid wait argument is accepted'
  end if

  ! The initial value is 0.
  initial = acc_get_default_async()
  call expect('initial default async', initial == 0)
  call acc_set_default_async(5_acc_handle_kind)
  call expect('default async after set', acc_get_default_async() == 5)
  call acc_set_default_async(acc_async_sync)
  call expect('default async after set to sync', &
              acc_get_default_async() == acc_async_sync)
  call acc_set_default_async(acc_async_default)
  call expect('acc_async_default resets the default async', &
              acc_get_default_async() == initial)

  ! Every thread has its own value, which starts at the initial value.
  call acc_set_default_async(7_acc_handle_kind)
  !$omp parallel num_threads(2)
  if (omp_get_thread_num() == 1) then
    call expect('a new thread starts with the initial default async', &
                acc_get_default_async() == initial)
    call acc_set_default_async(9_acc_handle_kind)
    call expect('each thread has its own default async', &
                acc_get_default_async() == 9)
  end if
  !$omp end parallel
  call expect('another thread does not change the default async', &
              acc_get_default_async() == 7)
  call acc_set_default_async(acc_async_default)

  call acc_wait(3_acc_handle_kind)
  call acc_wait_async(3_acc_handle_kind, 4_acc_handle_kind)
  call acc_wait_device(3_acc_handle_kind, 0)
  call acc_wait_device_async(3_acc_handle_kind, 4_acc_handle_kind, 0)
  call acc_wait_all()
  call acc_wait_all_async(3_acc_handle_kind)
  call acc_wait_all_device_async(3_acc_handle_kind, 0)
  call acc_wait_all_device(0)
  call expect('async_test', acc_async_test(3_acc_handle_kind))
  call expect('async_test_device', acc_async_test_device(3_acc_handle_kind, 0))
  call expect('async_test_all', acc_async_test_all())
  call expect('async_test_all_device', acc_async_test_all_device(0))

  ! acc_wait_any returns the (1-based) index of a queue that is not
  ! acc_async_sync and has nothing left to run, and -1 if there is none.
  i = acc_wait_any(3, [acc_async_sync, 4_8, 7_8])
  call expect('wait_any', i == 2 .or. i == 3)
  call expect('wait_any_device', &
              acc_wait_any_device(2, [5_8, acc_async_sync], 0) == 1)
  call expect('wait_any of sync only', &
              acc_wait_any(2, [acc_async_sync, acc_async_sync]) == -1)
  call expect('wait_any of nothing', &
              acc_wait_any(0, [integer(acc_handle_kind) ::]) == -1)

  ! acc_async_noval and acc_async_default name the queue in
  ! acc-default-async-var, which is not acc_async_sync here.
  call acc_wait(acc_async_noval)
  call acc_wait(acc_async_default)
  call acc_wait_async(acc_async_noval, acc_async_default)
  call acc_wait_all_async(acc_async_noval)
  call expect('async_test of noval', acc_async_test(acc_async_noval))
  call expect('async_test of default', acc_async_test(acc_async_default))
  call expect('wait_any of noval', &
              acc_wait_any(2, [acc_async_sync, acc_async_noval]) == 2)
  call expect('wait_any of default', &
              acc_wait_any(2, [acc_async_default, acc_async_sync]) == 1)

  print '(A)', 'PASS'
end program
