! Test acc-default-async-var (OpenACC 3.4, sections 2.3, 2.16, 3.2.13 and
! 3.2.14), the wait and test routines, and that operations with an async
! argument run synchronously, with a warning the first time.

! RUN: %libacctarget-compile-fortran-openmp-generic
! RUN: %libacctarget-run-generic 2>&1 | %fcheck-generic
! RUN: %libacctarget-run-generic invalid > %t.invalid 2>&1 || true
! RUN: %fcheck-plain-generic %s --check-prefix=INVALID --input-file=%t.invalid
! RUN: %libacctarget-run-generic noval > %t.noval 2>&1 || true
! RUN: %fcheck-plain-generic %s --check-prefix=INVALID --input-file=%t.noval
! RUN: %libacctarget-run-generic badarg > %t.badarg 2>&1 || true
! RUN: %fcheck-plain-generic %s --check-prefix=BADARG --input-file=%t.badarg
! REQUIRES: flang, libacctarget, host

! CHECK-NOT: FAIL
! CHECK: warning: Asynchronous execution is not supported yet
! CHECK-NOT: Asynchronous execution is not supported yet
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
  real :: a(8)
  integer(acc_handle_kind) :: initial
  character(len=16) :: mode

  call libacctarget_init_all_devices()

  call get_command_argument(1, mode)
  if (mode == 'invalid') then
    call acc_set_default_async(-77_acc_handle_kind)
    print '(A)', 'FAIL: an invalid default async is accepted'
  else if (mode == 'noval') then
    call acc_set_default_async(acc_async_noval)
    print '(A)', 'FAIL: acc_async_noval is accepted as the default async'
  else if (mode == 'badarg') then
    call acc_copyin_async(a, -77_acc_handle_kind)
    print '(A)', 'FAIL: an invalid async argument is accepted'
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

  ! acc_wait_any returns the (1-based) index of the first queue that is not
  ! acc_async_sync, and -1 if there is none.
  call expect('wait_any', acc_wait_any(3, [acc_async_sync, 4_8, 7_8]) == 2)
  call expect('wait_any_device', &
              acc_wait_any_device(2, [5_8, acc_async_sync], 0) == 1)
  call expect('wait_any of sync only', &
              acc_wait_any(2, [acc_async_sync, acc_async_sync]) == -1)
  call expect('wait_any of nothing', &
              acc_wait_any(0, [integer(acc_handle_kind) ::]) == -1)

  call libacctarget_deinit()
  print '(A)', 'PASS'
end program
