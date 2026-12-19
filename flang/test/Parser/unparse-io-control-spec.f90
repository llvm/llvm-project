! RUN: %flang_fc1 -fdebug-unparse %s | FileCheck %s
! Each IO control specifier must be unparsed exactly once.

subroutine s(u)
  integer, intent(in) :: u
  integer :: ios
  character(20) :: msg
  write(u, '(A)', advance='no') 'x'
  write(u, '(A)', advance='no', iostat=ios, iomsg=msg) 'y'
  read(u, '(A)', advance='yes', end=10, err=10) msg
10 continue
end subroutine

! CHECK: WRITE (u, "(A)", ADVANCE="no") "x"
! CHECK: WRITE (u, "(A)", ADVANCE="no", IOSTAT=ios, IOMSG=msg) "y"
! CHECK: READ (u, "(A)", ADVANCE="yes", END=10, ERR=10) msg
