! RUN: %flang_fc1 -emit-hlfir -triple x86_64-unknown-linux-gnu -o - %s | FileCheck --check-prefix=UNSET --implicit-check-not=fir.assume_unaligned_access %s
! RUN: %flang_fc1 -falign-commons -emit-hlfir -triple x86_64-unknown-linux-gnu -o - %s | FileCheck --check-prefix=UNSET --implicit-check-not=fir.assume_unaligned_access %s
! RUN: %flang_fc1 -fno-align-commons -emit-hlfir -triple x86_64-unknown-linux-gnu -o - %s | FileCheck --check-prefix=SET %s
! RUN: %flang_fc1 -fno-align-commons -emit-hlfir -triple powerpc64le-unknown-linux-gnu -o - %s | FileCheck --check-prefix=UNSET --implicit-check-not=fir.assume_unaligned_access %s
! RUN: %flang_fc1 -emit-hlfir -triple powerpc64-ibm-aix -o - %s | FileCheck --check-prefix=UNSET --implicit-check-not=fir.assume_unaligned_access %s
! RUN: %flang_fc1 -falign-commons -emit-hlfir -triple powerpc64-ibm-aix -o - %s | FileCheck --check-prefix=UNSET --implicit-check-not=fir.assume_unaligned_access %s
! RUN: %flang_fc1 -fno-align-commons -emit-hlfir -triple powerpc64-ibm-aix -o - %s | FileCheck --check-prefix=UNSET --implicit-check-not=fir.assume_unaligned_access %s

! With -fno-align-commons the members of a COMMON block are not padded, so a
! member, and any object reached through a dummy argument, may be misaligned.
! Lowering then sets the module attribute fir.assume_unaligned_access, which
! makes FIR-to-LLVM emit loads and stores with align 1. That conversion is
! tested in Fir/convert-to-llvm-unaligned-access.fir, and the final alignment in
! Integration/common-block-no-align-access.f90.
!
! The attribute is not set by default, with -falign-commons, on AIX (which
! handles misaligned accesses efficiently, so the alignment of loads and stores
! is the same with and without -fno-align-commons), or on other POWER targets
! (where COMMON blocks are always padded and -fno-align-commons has no effect).

! SET: module attributes {{.*}}fir.assume_unaligned_access
! UNSET: func.func @_QPuse_common
subroutine use_common()
  character(1) :: c1
  real(8) :: d
  common /cb/ c1, d
  d = d * 2.0d0
end subroutine
