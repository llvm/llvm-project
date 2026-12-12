! RUN: %flang_fc1 -fdebug-dump-symbols %s | FileCheck --check-prefix=ALIGN %s
! RUN: %flang_fc1 -falign-commons -fdebug-dump-symbols %s | FileCheck --check-prefix=ALIGN %s
! RUN: %flang_fc1 -fno-align-commons -fdebug-dump-symbols %s | FileCheck --check-prefix=NOALIGN %s
! RUN: %flang_fc1 -fno-align-commons -triple powerpc64-ibm-aix -fdebug-dump-symbols %s | FileCheck --check-prefix=NOALIGN %s
! RUN: %flang_fc1 -fno-align-commons -triple powerpc64le-unknown-linux-gnu -fdebug-dump-symbols %s | FileCheck --check-prefix=ALIGN %s

! By default the members of a COMMON block are padded for alignment.  With
! -fno-align-commons they are placed back to back, except in a COMMON block
! with the BIND(C) attribute, which must match a C struct.  The alignment of
! the block is the largest alignment of its members in all cases.

! ALIGN-LABEL: Subprogram scope: s1
! ALIGN-DAG: blk1 size=16 offset=0: CommonBlockDetails alignment=8:
! ALIGN-DAG: c (InCommonBlock) size=1 offset=0:
! ALIGN-DAG: d (InCommonBlock) size=8 offset=8:
! NOALIGN-LABEL: Subprogram scope: s1
! NOALIGN-DAG: blk1 size=9 offset=0: CommonBlockDetails alignment=8:
! NOALIGN-DAG: c (InCommonBlock) size=1 offset=0:
! NOALIGN-DAG: d (InCommonBlock) size=8 offset=1:
subroutine s1
  character(1) :: c
  real(8) :: d
  common /blk1/ c, d
end subroutine

! ALIGN-LABEL: Subprogram scope: s2
! ALIGN-DAG: blk2 size=12 offset=0: CommonBlockDetails alignment=4:
! ALIGN-DAG: i (InCommonBlock) size=4 offset=0:
! ALIGN-DAG: j (InCommonBlock) size=4 offset=4:
! ALIGN-DAG: k (InCommonBlock) size=4 offset=8:
! NOALIGN-LABEL: Subprogram scope: s2
! NOALIGN-DAG: blk2 size=12 offset=0: CommonBlockDetails alignment=4:
! NOALIGN-DAG: i (InCommonBlock) size=4 offset=0:
! NOALIGN-DAG: j (InCommonBlock) size=4 offset=4:
! NOALIGN-DAG: k (InCommonBlock) size=4 offset=8:
subroutine s2
  integer :: i, j, k
  common /blk2/ i, j, k
end subroutine

! A BIND(C) COMMON block is padded even with -fno-align-commons.
! ALIGN-LABEL: Subprogram scope: s3
! ALIGN-DAG: cb, BIND(C) size=16 offset=0: CommonBlockDetails bindName:cb alignment=8:
! ALIGN-DAG: d3{{.*}} size=8 offset=8:
! NOALIGN-LABEL: Subprogram scope: s3
! NOALIGN-DAG: cb, BIND(C) size=16 offset=0: CommonBlockDetails bindName:cb alignment=8:
! NOALIGN-DAG: d3{{.*}} size=8 offset=8:
subroutine s3
  use iso_c_binding
  character(kind=c_char) :: c3
  real(c_double) :: d3
  common /cb/ c3, d3
  bind(c, name="cb") :: /cb/
end subroutine

! With -fno-align-commons a zero-size member takes no space and does not move
! the members that follow it.  (The symbol dump does not print a size or offset
! for it.)
! NOALIGN-LABEL: Subprogram scope: s4
! NOALIGN-DAG: blk4 size=9 offset=0: CommonBlockDetails alignment=8:
! NOALIGN-DAG: c4 (InCommonBlock) size=1 offset=0:
! NOALIGN-DAG: d4 (InCommonBlock) size=8 offset=1:
subroutine s4
  character(1) :: c4
  real(8) :: z4(0)
  real(8) :: d4
  common /blk4/ c4, z4, d4
end subroutine
