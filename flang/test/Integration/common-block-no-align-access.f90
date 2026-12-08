!===----------------------------------------------------------------------===!
! This directory can be used to add Integration tests involving multiple
! stages of the compiler (for eg. from Fortran to LLVM IR). It should not
! contain executable tests. We should only add tests here sparingly and only
! if there is no other way to test. Repeat this message in each test that is
! added to this directory and sub-directories.
!===----------------------------------------------------------------------===!

! RUN: %flang_fc1 -emit-llvm -triple x86_64-unknown-linux-gnu -o - %s | FileCheck --check-prefix=ALIGN %s
! RUN: %flang_fc1 -falign-commons -emit-llvm -triple x86_64-unknown-linux-gnu -o - %s | FileCheck --check-prefix=ALIGN %s
! RUN: %flang_fc1 -fno-align-commons -emit-llvm -triple x86_64-unknown-linux-gnu -o - %s | FileCheck --check-prefix=NOALIGN %s
! RUN: %flang_fc1 -fno-align-commons -emit-llvm -triple powerpc64le-unknown-linux-gnu -o - %s | FileCheck --check-prefix=ALIGN %s
! RUN: %flang_fc1 -emit-llvm -triple powerpc64-ibm-aix -o - %s | FileCheck --check-prefix=AIX %s
! RUN: %flang_fc1 -falign-commons -emit-llvm -triple powerpc64-ibm-aix -o - %s | FileCheck --check-prefix=AIX %s
! RUN: %flang_fc1 -fno-align-commons -emit-llvm -triple powerpc64-ibm-aix -o - %s | FileCheck --check-prefix=AIX %s

! This test needs LLVM IR generation. What it checks is the alignment of the
! final llvm load and store, which depends on both lowering (the choice of
! fir.assume_unaligned_access, see Lower/common-block-no-align-attr.f90) and
! on FIR-to-LLVM conversion (see Fir/convert-to-llvm-unaligned-access.fir),
! and on the data layout of the target: a double has an alignment of 4 on AIX.
! None of the stages alone shows that the three fit together.

! With -fno-align-commons the members of a COMMON block are not padded, so a
! member, and any object reached through a dummy argument, may be misaligned.
! Loads and stores must not assume the natural alignment of the accessed type,
! except on AIX, which handles misaligned accesses efficiently. On AIX the
! alignment of loads and stores is the same with and without -fno-align-commons.
! On AIX a double is 4-byte aligned in the data layout, so the AIX checks expect
! align 4 in all three modes. On other POWER targets -fno-align-commons has no
! effect, so the ALIGN checks apply.

! ALIGN-LABEL: define void @use_common_
! ALIGN: load double, ptr {{.*}}, align 8
! ALIGN: store double %{{.*}}, ptr {{.*}}, align 8
! NOALIGN-LABEL: define void @use_common_
! NOALIGN: load double, ptr getelementptr {{.*}}@cb_, i64 1), align 1
! NOALIGN: store double %{{.*}}, ptr getelementptr {{.*}}@cb_, i64 1), align 1
! AIX-LABEL: define void @use_common_
! AIX: load double, ptr getelementptr {{.*}}@cb_, i64 {{[0-9]+}}), align 4
! AIX: store double %{{.*}}, ptr getelementptr {{.*}}@cb_, i64 {{[0-9]+}}), align 4
subroutine use_common()
  character(1) :: c1
  real(8) :: d
  common /cb/ c1, d
  d = d * 2.0d0
end subroutine

! ALIGN-LABEL: define void @use_dummy_
! ALIGN: load double, ptr {{.*}}, align 8
! ALIGN: store double %{{.*}}, ptr {{.*}}, align 8
! NOALIGN-LABEL: define void @use_dummy_
! NOALIGN: load double, ptr {{.*}}, align 1
! NOALIGN: store double %{{.*}}, ptr {{.*}}, align 1
! AIX-LABEL: define void @use_dummy_
! AIX: load double, ptr {{.*}}, align 4
! AIX: store double %{{.*}}, ptr {{.*}}, align 4
subroutine use_dummy(d)
  real(8) :: d
  d = d * 2.0d0
end subroutine
