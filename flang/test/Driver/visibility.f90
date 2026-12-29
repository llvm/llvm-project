! Test -fvisibility= driver forwarding and LLVM IR symbol visibility.

! RUN: %flang -### -c -fvisibility=default %s 2>&1 | FileCheck %s --check-prefix=DRV-DEFAULT
! RUN: %flang -### -c -fvisibility=hidden %s 2>&1 | FileCheck %s --check-prefix=DRV-HIDDEN
! RUN: %flang -### -c -fvisibility=internal %s 2>&1 | FileCheck %s --check-prefix=DRV-INTERNAL
! RUN: %flang -### -c -fvisibility=protected %s 2>&1 | FileCheck %s --check-prefix=DRV-PROTECTED
! RUN: %flang -### -c -fvisibility=hidden -fvisibility=default %s 2>&1 | FileCheck %s --check-prefix=DRV-DEFAULT
! RUN: not %flang_fc1 -emit-llvm -fvisibility=invalid %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR-INVALID

! DRV-DEFAULT: "-fc1" {{.*}} "-fvisibility=default"
! DRV-HIDDEN: "-fc1" {{.*}} "-fvisibility=hidden"
! DRV-INTERNAL: "-fc1" {{.*}} "-fvisibility=internal"
! DRV-PROTECTED: "-fc1" {{.*}} "-fvisibility=protected"
! ERR-INVALID: error: invalid value 'invalid' in '-fvisibility=invalid'

! RUN: %flang_fc1 -emit-llvm -o - %s | FileCheck %s --check-prefix=IR-DEFAULT
! RUN: %flang_fc1 -emit-llvm -fvisibility=default -o - %s | FileCheck %s --check-prefix=IR-DEFAULT
! RUN: %flang_fc1 -emit-llvm -fvisibility=hidden -o - %s | FileCheck %s --check-prefix=IR-HIDDEN
! RUN: %flang_fc1 -emit-llvm -fvisibility=internal -o - %s | FileCheck %s --check-prefix=IR-HIDDEN
! RUN: %flang_fc1 -emit-llvm -fvisibility=protected -o - %s | FileCheck %s --check-prefix=IR-PROTECTED

! IR-DEFAULT-NOT: hidden
! IR-DEFAULT-NOT: protected
! IR-DEFAULT-DAG: @_QMmEvar = global i32 42
! IR-DEFAULT-DAG: @blk_ = common global
! IR-DEFAULT-DAG: define void @_QMmPmod_sub()
! IR-DEFAULT-DAG: define void @ext_sub_()

! The C entry point `main` must keep default visibility, even with -fvisibility=hidden.
! The Fortran program body (`_QQmain`) is not special and follows the flag.
! Matching "define i32 @main(" (with no attribute in between) asserts that
! `main` has no visibility attribute.
! IR-DEFAULT-DAG: define i32 @main(
! IR-DEFAULT-DAG: define void @_QQmain()
! IR-HIDDEN-DAG: define i32 @main(
! IR-HIDDEN-DAG: define hidden void @_QQmain()
! IR-PROTECTED-DAG: define i32 @main(
! IR-PROTECTED-DAG: define protected void @_QQmain()

! IR-HIDDEN-DAG: @_QMmEvar = hidden global i32 42
! IR-HIDDEN-DAG: @blk_ = common hidden global
! IR-HIDDEN-DAG: define hidden void @_QMmPmod_sub()
! IR-HIDDEN-DAG: define hidden void @ext_sub_()

! IR-PROTECTED-DAG: @_QMmEvar = protected global i32 42
! IR-PROTECTED-DAG: @blk_ = common protected global
! IR-PROTECTED-DAG: define protected void @_QMmPmod_sub()
! IR-PROTECTED-DAG: define protected void @ext_sub_()

module m
  integer :: var = 42
contains
  subroutine mod_sub()
    var = var + 1
  end subroutine
end module

subroutine ext_sub()
  use m
  common /blk/ cvar
  integer :: cvar
  cvar = var
  call mod_sub()
end subroutine

program prog
  use m
  call ext_sub()
end program
