! UNSUPPORTED: offload-cuda

! Verify that embedded spaces in leading zeros of BOZ constants are properly
! parsed with BN and BZ edit descriptors.
!
! https://github.com/llvm/llvm-project/issues/243201
!
! RUN: %flang %isysroot -L"%libdir" %s -o %t
! RUN: %t | FileCheck %s
! CHECK: PASS

program bn_leading_zero
! Verify that blanks within leading zeros are ignored regardless of the
! BN or BZ edit descriptors.
  implicit none
  integer :: i, ios
  character(11) :: s

  s = '0 0FFFFFFFF'
  read (s, '(bn,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BN, with blank:    iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'FFFFFFFF')) stop 1
  read (s, '(bz,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BZ, with blank:    iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'FFFFFFFF')) stop 2

  s = '000FFFFFFFF'
  read (s, '(bn,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BN, without blank: iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'FFFFFFFF')) stop 3

  s = '0  FFFFFFFF'
  read (s, '(bn,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BN, with blank:    iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'FFFFFFFF')) stop 4

  s = '0  F FFFFFF'
  read (s, '(bz,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BZ, with blank:    iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'F0FFFFFF')) stop 5

  read (s, '(bn,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BN, with blank:    iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'FFFFFFF')) stop 6

  s = '0  F FFFFFFFF'
  read (s, '(bz,z11)', iostat=ios) i
  print '(a,i0,a,z0)', 'BZ, with blank:    iostat=', ios, ' value=', i
  if (ios /= 0 .or. i /= int(z'F0FFFFFF')) stop 7

  print*, 'PASSED'
end program bn_leading_zero
