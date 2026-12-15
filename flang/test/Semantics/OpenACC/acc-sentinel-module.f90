! RUN: %python %S/../test_errors.py %s %flang_fc1 -fopenacc
! REQUIRES: openacc_runtime

subroutine test_sentinel()
! The kind below only exists if the !@acc line imported the module.
  !@acc use openacc
  integer(acc_device_kind) :: dev
  integer :: i

  !$acc parallel loop
  do i = 1, 10
  end do
  !$acc end parallel

end subroutine
