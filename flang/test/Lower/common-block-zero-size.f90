! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s

! Test that zero-size arrays in a COMMON block are aligned to the alignment of
! their element type, so that their offsets match other compilers (gfortran
! and XLF). A zero-size member consumes no storage, but it still starts at an
! aligned offset.

! Zero-size member first: offset 0, the next member follows without padding.
subroutine first
  real(8) :: r0(0)
  character(1) :: c1
  real(8) :: r1
  common /b1/ r0, c1, r1
  call use_first(r0, c1, r1)
end subroutine
! CHECK-LABEL: func.func @_QPfirst
! CHECK: %[[BASE:.*]] = fir.address_of(@b1_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFfirstEr0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFfirstEc1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFfirstEr1")

! Zero-size member last, after a 1-byte member: aligned up to 8.
subroutine last
  character(1) :: c1
  real(8) :: r0(0)
  common /b2/ c1, r0
  call use_last(c1, r0)
end subroutine
! CHECK-LABEL: func.func @_QPlast
! CHECK: %[[BASE:.*]] = fir.address_of(@b2_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFlastEc1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFlastEr0")

! Zero-size integer(4) between two characters: aligned to 4, and the following
! character starts at that same offset instead of at offset 1.
subroutine middle4
  character(1) :: c1
  integer(4) :: i0(0)
  character(1) :: c2
  common /b3/ c1, i0, c2
  call use_middle4(c1, i0, c2)
end subroutine
! CHECK-LABEL: func.func @_QPmiddle4
! CHECK: %[[BASE:.*]] = fir.address_of(@b3_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFmiddle4Ec1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][4]) uniq_name("_QFmiddle4Ei0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][4]) uniq_name("_QFmiddle4Ec2")

! Two consecutive zero-size arrays with different alignments.
subroutine consecutive
  character(1) :: c1
  integer(2) :: s0(0)
  real(8) :: r0(0)
  real(8) :: r1
  common /b4/ c1, s0, r0, r1
  call use_consecutive(c1, s0, r0, r1)
end subroutine
! CHECK-LABEL: func.func @_QPconsecutive
! CHECK: %[[BASE:.*]] = fir.address_of(@b4_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFconsecutiveEc1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][2]) uniq_name("_QFconsecutiveEs0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFconsecutiveEr0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFconsecutiveEr1")

! Several consecutive zero-size arrays with the same alignment share one
! aligned offset with the member that follows them.
subroutine consecutive_same
  character(1) :: c1
  real(8) :: r0(0)
  integer(8) :: i0(0)
  real(8) :: r1
  common /b4s/ c1, r0, i0, r1
  call use_consecutive_same(c1, r0, i0, r1)
end subroutine
! CHECK-LABEL: func.func @_QPconsecutive_same
! CHECK: %[[BASE:.*]] = fir.address_of(@b4s_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFconsecutive_sameEc1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFconsecutive_sameEr0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFconsecutive_sameEi0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFconsecutive_sameEr1")

! Zero-size complex(8) array after an unaligned character member.
subroutine after_char3
  integer(4) :: i1
  character(3) :: c3
  complex(8) :: z0(0)
  integer(4) :: i2
  common /b5/ i1, c3, z0, i2
  call use_after_char3(i1, c3, z0, i2)
end subroutine
! CHECK-LABEL: func.func @_QPafter_char3
! CHECK: %[[BASE:.*]] = fir.address_of(@b5_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFafter_char3Ei1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][4]) uniq_name("_QFafter_char3Ec3")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFafter_char3Ez0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFafter_char3Ei2")

! Zero extent in the last dimension of a rank-2 array. The member that follows
! starts at the same offset as the array.
subroutine rank2
  character(1) :: c1
  real(8) :: r0(3,0)
  character(1) :: c2
  common /b6/ c1, r0, c2
  call use_rank2(c1, r0, c2)
end subroutine
! CHECK-LABEL: func.func @_QPrank2
! CHECK: %[[BASE:.*]] = fir.address_of(@b6_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFrank2Ec1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFrank2Er0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFrank2Ec2")

! Several zero-size arrays of different alignments interleaved with 1-byte
! members. Each zero-size member is aligned for its own type, and the following
! character member starts at that same offset.
!   c1 @0, r0(0) @8, c2 @8, i0(0) @12, c3 @12, r1 @16, s0(0) @24, c4 @24
subroutine interleaved
  character(1) :: c1
  real(8) :: r0(0)
  character(1) :: c2
  integer(4) :: i0(0)
  character(1) :: c3
  real(8) :: r1
  integer(2) :: s0(0)
  character(1) :: c4
  common /b7/ c1, r0, c2, i0, c3, r1, s0, c4
  call use_interleaved(c1, r0, c2, i0, c3, r1, s0, c4)
end subroutine
! CHECK-LABEL: func.func @_QPinterleaved
! CHECK: %[[BASE:.*]] = fir.address_of(@b7_)
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][0]) uniq_name("_QFinterleavedEc1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFinterleavedEr0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][8]) uniq_name("_QFinterleavedEc2")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][12]) uniq_name("_QFinterleavedEi0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][12]) uniq_name("_QFinterleavedEc3")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][16]) uniq_name("_QFinterleavedEr1")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][24]) uniq_name("_QFinterleavedEs0")
! CHECK-DAG: hlfir.declare {{.*}} storage(%[[BASE]][24]) uniq_name("_QFinterleavedEc4")
