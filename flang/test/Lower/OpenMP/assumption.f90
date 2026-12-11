! RUN: split-file %s %t
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=51 -module-dir %t -o - %t/bare.f90 2>&1 | FileCheck %s --check-prefixes=CHECK,CHECK5X,SUBMODULE,SCOPE,SCOPE5X,ABSENT,ABSENT5X,RELOAD,RELOAD5X
! RUN: FileCheck %s --check-prefix=MODFILE --input-file=%t/assumes_module.mod
! RUN: FileCheck %s --check-prefix=USE-MODFILE --input-file=%t/use_parent-use_child.mod
! RUN: FileCheck %s --check-prefix=PARALLELISM-MODFILE --input-file=%t/parallelism_module.mod
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 -module-dir %t -o - %s 2>&1 | FileCheck %s --check-prefixes=CHECK,CHECK60,SUBMODULE,SCOPE,SCOPE60,ABSENT,ABSENT60,RELOAD,RELOAD60,CONDITIONAL
! RUN: FileCheck %s --check-prefix=MODFILE60 --input-file=%t/assumes_module.mod
! RUN: FileCheck %s --check-prefix=MODFILE60 --input-file=%t/parallelism_module.mod
! RUN: FileCheck %s --check-prefix=MODFILE60 --input-file=%t/scoped_assumes.mod
! RUN: %flang_fc1 -emit-hlfir -fopenmp-simd -fopenmp-version=51 -module-dir %t -o - %t/bare.f90 | FileCheck %s --check-prefix=SIMD
! RUN: %flang_fc1 -fdebug-dump-symbols -fopenmp -fopenmp-version=51 -module-dir %t %t/bare.f90 | FileCheck %s --check-prefix=SYMBOLS
! RUN: FileCheck %s --check-prefix=TRUE-MODFILE --input-file=%t/conditional_true.mod
! RUN: FileCheck %s --check-prefix=FALSE-MODFILE --input-file=%t/conditional_false.mod
! RUN: %flang_fc1 -emit-hlfir -fopenmp-simd -fopenmp-version=60 -module-dir %t -o - %s | FileCheck %s --check-prefix=SIMD
! RUN: %flang_fc1 -emit-llvm -fopenmp -fopenmp-version=60 -o - %t/abi-calls.f90 | FileCheck %s --check-prefix=ABI

!--- bare.f90
! SIMD: module
! SIMD-NOT: llvm.assume
! SIMD-NOT: llvm.intr.assume

! MODFILE60: module
! MODFILE60-NOT: !$omp assumes

! SYMBOLS-DAG: assume_block (Subroutine): Subprogram
! SYMBOLS-DAG: assumes_module: Module OmpAssumptions:(no_openmp)
! SYMBOLS-DAG: assumes_no_openmp (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_openmp)
! SYMBOLS-DAG: assumes_no_openmp_parallel (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_openmp)
! SYMBOLS-DAG: assumes_no_openmp_host (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_openmp)
! SYMBOLS-DAG: uses_assumes_module (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_openmp)
! SYMBOLS-DAG: assumes_no_parallelism (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_parallelism)
! SYMBOLS-DAG: parallelism_module: Module OmpAssumptions:(no_parallelism)
! SYMBOLS-DAG: reexport_parallelism: Module OmpAssumptions:(no_parallelism)
! SYMBOLS-DAG: uses_parallelism_module (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_parallelism)
! SYMBOLS-DAG: assumes_mixed (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_openmp no_parallelism)
! SYMBOLS-DAG: assumes_mixed_reverse (Subroutine): Subprogram{{.*}} OmpAssumptions:(no_openmp no_parallelism)
! SYMBOLS-DAG: scoped_assumes: Module OmpAssumptions:(absent(barrier, parallel) no_openmp no_parallelism)

! Lowering of the OpenMP ASSUME construct. The HOLDS clause asserts a scalar
! logical expression, which is lowered to an llvm.assume intrinsic. The block is
! always lowered.

! CHECK-LABEL: func.func {{.*}}assume_block
! CHECK-NOT: llvm.passthrough
subroutine assume_block(x)
  integer :: x
  ! CHECK: %[[DECL:.*]]:2 = hlfir.declare
  !$omp assume holds(x > 0)
  block
    ! CHECK: %[[LOAD:.*]] = fir.load %[[DECL]]#0
    ! CHECK: %[[C0:.*]] = arith.constant 0 : i32
    ! CHECK: %[[CMP:.*]] = arith.cmpi sgt, %[[LOAD]], %[[C0]] : i32
    ! CHECK: llvm.intr.assume %[[CMP]] : i1
    ! CHECK: %[[C2:.*]] = arith.constant 2 : i32
    ! CHECK: hlfir.assign %[[C2]] to %[[DECL]]#0
    x = 2
  end block
end subroutine assume_block

! CHECK-LABEL: func.func {{.*}}assume_no_openmp
! CHECK-NOT: llvm.passthrough
subroutine assume_no_openmp(value)
  integer :: value
  ! CHECK: %[[DECL:.*]]:2 = hlfir.declare
  ! CHECK: fir.call {{.*}}external_helper
  ! CHECK-NOT: default_func_attrs
  call external_helper(value)
  !$omp assume no_openmp
  block
    ! CHECK: %[[TWO:.*]] = arith.constant 2 : i32
    ! CHECK: hlfir.assign %[[TWO]] to %[[DECL]]#0
    value = 2
    ! CHECK: fir.call {{.*}}external_helper
    ! CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
    call external_helper(value)
  end block
  !$omp end assume
  ! CHECK: fir.call {{.*}}external_helper
  ! CHECK-NOT: default_func_attrs
  ! CHECK: return
  call external_helper(value)
end subroutine assume_no_openmp

! CHECK-LABEL: func.func {{.*}}assume_no_openmp_loose
! CHECK-NOT: llvm.passthrough
subroutine assume_no_openmp_loose(value)
  integer :: value
  !$omp assume no_openmp holds(value > 0)
    ! CHECK: llvm.intr.assume %{{.*}} : i1
    ! CHECK: fir.call {{.*}}external_helper
    ! CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
    call external_helper(value)
  !$omp end assume
  ! CHECK: %[[THREE:.*]] = arith.constant 3 : i32
  ! CHECK: hlfir.assign %[[THREE]]
  ! CHECK: return
  value = 3
end subroutine assume_no_openmp_loose

! CHECK-LABEL: func.func {{.*}}assume_no_openmp_holds_first
! CHECK-NOT: llvm.passthrough
subroutine assume_no_openmp_holds_first(value)
  integer :: value
  !$omp assume holds(value > 0) no_openmp
  block
    ! CHECK: llvm.intr.assume %{{.*}} : i1
    ! CHECK: fir.call {{.*}}external_helper
    ! CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
    call external_helper(value)
  end block
  ! CHECK: return
end subroutine assume_no_openmp_holds_first

! CHECK-LABEL: func.func {{.*}}assume_no_openmp_nested
! CHECK-NOT: llvm.passthrough
subroutine assume_no_openmp_nested(callback, value)
  integer :: value
  interface
    subroutine callback(value)
      integer :: value
    end subroutine callback
  end interface
  ! CHECK: fir.call %{{[^ (]+}}
  ! CHECK-NOT: default_func_attrs
  call callback(value)
  !$omp assume no_openmp
    ! CHECK: fir.call %{{[^ (]+}}
    ! CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
    call callback(value)
    !$omp assume no_openmp
    block
      ! CHECK: fir.if %{{.*}} {
      if (value > 0) then
        ! CHECK: fir.call %{{[^ (]+}}
        ! CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
        call callback(value)
      end if
    end block
    ! CHECK: fir.call %{{[^ (]+}}
    ! CHECK-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
    call callback(value)
  !$omp end assume
  ! CHECK: fir.call %{{[^ (]+}}
  ! CHECK-NOT: default_func_attrs
  ! CHECK: return
  call callback(value)
end subroutine assume_no_openmp_nested

module assumes_module
  implicit none
  !$omp assumes no_openmp
  interface
    module subroutine separate_work()
    end subroutine separate_work
  end interface
contains
  ! CHECK-LABEL: func.func {{.*}}assumes_modulePset_value
  ! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
  subroutine set_value(x)
    integer :: x
    ! CHECK: %[[VALUE:.*]] = arith.constant 7 : i32
    ! CHECK: hlfir.assign %[[VALUE]] to %{{.*}} : i32, !fir.ref<i32>
    ! CHECK: return
    x = 7
  end subroutine set_value
end module assumes_module

! CHECK-LABEL: func.func {{.*}}assumes_no_openmp
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
subroutine assumes_no_openmp(x)
  use assumes_module, only: set_value
  implicit none
  !$omp assumes no_openmp
  integer :: x
  ! CHECK: fir.call {{.*}}assumes_modulePset_value(%{{.*}}) {{.*}} : (!fir.ref<i32>) -> ()
  ! CHECK: fir.call {{.*}}external_helper(%{{.*}}) {{.*}} : (!fir.ref<i32>) -> ()
  ! CHECK: return
  call set_value(x)
  call external_helper(x)
end subroutine assumes_no_openmp

! Compile-only: executing this region would violate the assumption.
! CHECK-LABEL: func.func {{.*}}assumes_no_openmp_parallel
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
subroutine assumes_no_openmp_parallel
  implicit none
  !$omp assumes no_openmp
  ! CHECK: omp.parallel {
  !$omp parallel
    ! CHECK: omp.barrier
    !$omp barrier
    ! CHECK: omp.terminator
    ! CHECK-NEXT: }
  !$omp end parallel
  ! CHECK: return
end subroutine assumes_no_openmp_parallel

! CHECK-LABEL: func.func {{.*}}assumes_no_openmp_host
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
subroutine assumes_no_openmp_host(x)
  implicit none
  !$omp assumes no_openmp
  integer :: x
  call internal_work(x)
contains
  ! CHECK-LABEL: func.func {{.*}}@_QFassumes_no_openmp_hostPinternal_work
  ! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
  subroutine internal_work(value)
    integer :: value
    value = 9
  end subroutine internal_work
end subroutine assumes_no_openmp_host

! CHECK-LABEL: func.func {{.*}}uses_assumes_module
! CHECK5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
! CHECK60-NOT: "omp_no_openmp"
subroutine uses_assumes_module(x)
  use assumes_module, only: set_value
  implicit none
  integer :: x
  ! CHECK: fir.call {{.*}}assumes_modulePset_value(%{{.*}}) {{.*}} : (!fir.ref<i32>) -> ()
  ! CHECK: return
  call set_value(x)
end subroutine uses_assumes_module

! CHECK-LABEL: func.func {{.*}}assumes_no_openmp_local
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
subroutine assumes_no_openmp_local
  use assumes_module, only: set_value
  implicit none
  !$omp assumes no_openmp
  integer :: x
  ! CHECK: fir.call {{.*}}assumes_modulePset_value(%{{.*}}) {{.*}} : (!fir.ref<i32>) -> ()
  ! CHECK: return
  call set_value(x)
end subroutine assumes_no_openmp_local

submodule (assumes_module) assumes_implementation
contains
  module procedure separate_work
  end procedure separate_work
end submodule assumes_implementation

! MODFILE: module assumes_module
! MODFILE: !$omp assumes no_openmp

! SUBMODULE-LABEL: func.func {{.*}}assumes_modulePseparate_work
! SUBMODULE-NOT: "omp_no_openmp"
! SUBMODULE: return

module scoped_assumes
  implicit none
  !$omp assumes no_openmp absent(parallel, barrier) no_parallelism
  interface
    module subroutine independent_work() bind(C, name="independent_work")
    end subroutine independent_work
  end interface
contains
  ! SCOPE-LABEL: func.func {{.*}}scoped_assumesPmodule_work
  ! SCOPE-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism,absent(barrier),absent(parallel)"]]
  subroutine module_work()
  end subroutine module_work
end module scoped_assumes

submodule (scoped_assumes) scoped_implementation
contains
  ! SCOPE-LABEL: func.func {{.*}}independent_work
  ! SCOPE-NOT: "llvm.assume"
  module procedure independent_work
    ! SCOPE: omp.parallel {
    !$omp parallel
      ! SCOPE: omp.barrier
      !$omp barrier
    !$omp end parallel
  end procedure independent_work

  ! SCOPE-LABEL: func.func {{.*}}local_work
  ! SCOPE-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
  subroutine local_work()
    implicit none
    !$omp assumes no_openmp
  end subroutine local_work
end submodule scoped_implementation

module use_parent
  interface
    module subroutine imported_work()
    end subroutine imported_work
    module subroutine absent_imported_work()
    end subroutine absent_imported_work
  end interface
end module use_parent

! USE-MODFILE: !$omp assumes absent(barrier, parallel) no_openmp no_parallelism
submodule (use_parent) use_child
  use scoped_assumes, only:
  implicit none
contains
  ! SCOPE-LABEL: func.func {{.*}}use_parentPimported_work
  ! SCOPE5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism,absent(barrier),absent(parallel)"]]
  ! SCOPE60-NOT: "llvm.assume"
  module procedure imported_work
  end procedure imported_work
end submodule use_child

! CHECK-LABEL: func.func {{.*}}assumes_no_parallelism
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine assumes_no_parallelism()
  implicit none
  !$omp assumes no_parallelism
  ! CHECK: omp.barrier
  !$omp barrier
end subroutine assumes_no_parallelism

! PARALLELISM-MODFILE: module parallelism_module
! PARALLELISM-MODFILE: !$omp assumes no_parallelism
module parallelism_module
  implicit none
  !$omp assumes no_parallelism
  interface
    module subroutine separate_parallel_work()
    end subroutine separate_parallel_work
  end interface
contains
  ! CHECK-LABEL: func.func {{.*}}parallelism_modulePmodule_work
  ! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
  subroutine module_work()
  end subroutine module_work
end module parallelism_module

module reexport_parallelism
  use parallelism_module, only: module_work
  implicit none
end module reexport_parallelism

! CHECK-LABEL: func.func {{.*}}uses_parallelism_module
! CHECK5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
! CHECK60-NOT: "llvm.assume"
subroutine uses_parallelism_module()
  use parallelism_module, only:
  use reexport_parallelism, only: module_work
  implicit none
  ! CHECK: fir.call {{.*}}parallelism_modulePmodule_work
  call module_work()
end subroutine uses_parallelism_module

! CHECK-LABEL: func.func {{.*}}assumes_mixed_import
! CHECK5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism"]]
! CHECK60-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
subroutine assumes_mixed_import()
  use parallelism_module, only:
  implicit none
  !$omp assumes no_openmp
end subroutine assumes_mixed_import

! CHECK-LABEL: func.func {{.*}}assumes_mixed
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism"]]
subroutine assumes_mixed()
  implicit none
  !$omp assumes no_openmp no_parallelism
end subroutine assumes_mixed

! CHECK-LABEL: func.func {{.*}}assumes_mixed_reverse
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism"]]
subroutine assumes_mixed_reverse()
  implicit none
  !$omp assumes no_parallelism no_openmp
end subroutine assumes_mixed_reverse

! CHECK-LABEL: func.func {{.*}}assumes_parallelism_host
! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine assumes_parallelism_host()
  implicit none
  !$omp assumes no_parallelism
  !$omp assumes no_parallelism
  call internal_work()
  call mixed_work()
contains
  ! CHECK-LABEL: func.func {{.*}}@_QFassumes_parallelism_hostPinternal_work
  ! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
  subroutine internal_work()
  end subroutine internal_work

  ! CHECK-LABEL: func.func {{.*}}@_QFassumes_parallelism_hostPmixed_work
  ! CHECK-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism"]]
  subroutine mixed_work()
    implicit none
    !$omp assumes no_openmp
  end subroutine mixed_work
end subroutine assumes_parallelism_host

! CHECK-LABEL: func.func {{.*}}without_parallelism_assumption
! CHECK-NOT: "llvm.assume"
! CHECK: return
subroutine without_parallelism_assumption()
end subroutine without_parallelism_assumption

! ABSENT-LABEL: func.func {{.*}}assumes_absent
! ABSENT-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(barrier),absent(parallel)"]]
subroutine assumes_absent(x)
  implicit none
  !$omp assumes absent(parallel, barrier)
  integer :: x
  ! ABSENT: hlfir.assign
  x = 7
end subroutine assumes_absent

module absent_module
  implicit none
  !$omp assumes no_openmp absent(parallel, barrier)
  interface
    module subroutine separate_absent_work() bind(C, name="separate_absent_work")
    end subroutine separate_absent_work
  end interface
contains
  ! ABSENT-LABEL: func.func {{.*}}absent_modulePmodule_work
  ! ABSENT-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,absent(barrier),absent(parallel)"]]
  subroutine module_work()
  end subroutine module_work

  ! ABSENT-LABEL: func.func {{.*}}absent_modulePlocal_work
  ! ABSENT-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,absent(barrier),absent(critical),absent(parallel)"]]
  subroutine local_work()
    !$omp assumes absent(critical)
  end subroutine local_work
end module absent_module

! ABSENT-LABEL: func.func {{.*}}assumes_host
! ABSENT-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(parallel)"]]
subroutine assumes_host()
  !$omp assumes absent(parallel)
  call internal_work()
contains
  ! ABSENT-LABEL: func.func {{.*}}@_QFassumes_hostPinternal_work
  ! ABSENT-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,absent(barrier),absent(parallel)"]]
  subroutine internal_work()
    !$omp assumes absent(parallel, barrier) no_openmp
    !$omp assumes absent(barrier)
  end subroutine internal_work
end subroutine assumes_host

! ABSENT-LABEL: func.func {{.*}}assumes_multiword
! ABSENT5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(target enter data)"]]
! ABSENT60-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(target_enter_data)"]]
subroutine assumes_multiword()
  !$omp assumes absent(target enter data)
end subroutine assumes_multiword

! ABSENT-LABEL: func.func {{.*}}uses_absent_module
! ABSENT5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,absent(barrier),absent(parallel)"]]
! ABSENT60-NOT: llvm.passthrough
subroutine uses_absent_module()
  use absent_module, only: module_work
  implicit none
  ! ABSENT: fir.call {{.*}}absent_modulePmodule_work
  call module_work()
end subroutine uses_absent_module

! ABSENT-LABEL: func.func {{.*}}assumes_keeps_parallel
! ABSENT-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(target)"]]
subroutine assumes_keeps_parallel()
  !$omp assumes absent(target)
  ! ABSENT: omp.parallel {
  !$omp parallel
    ! ABSENT: omp.barrier
    !$omp barrier
  !$omp end parallel
end subroutine assumes_keeps_parallel

submodule (absent_module) absent_implementation
contains
  ! RELOAD-LABEL: func.func {{.*}}separate_absent_work
  ! RELOAD-NOT: llvm.passthrough
  ! RELOAD: return
  module procedure separate_absent_work
  end procedure separate_absent_work

  ! RELOAD-LABEL: func.func {{.*}}local_work
  ! RELOAD-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(critical)"]]
  subroutine local_work()
    !$omp assumes absent(critical)
  end subroutine local_work
end submodule absent_implementation

! RELOAD-LABEL: func.func {{.*}}uses_absent_module_reload
! RELOAD5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,absent(barrier),absent(parallel)"]]
! RELOAD60-NOT: llvm.passthrough
subroutine uses_absent_module_reload()
  use absent_module, only: separate_absent_work
  ! RELOAD: fir.call {{.*}}separate_absent_work
  call separate_absent_work()
end subroutine uses_absent_module_reload

module absent_imports
  !$omp assumes absent(parallel, barrier)
end module absent_imports

module absent_reexport
  use absent_imports, only:
  !$omp assumes absent(parallel, target)
contains
  ! ABSENT-LABEL: func.func {{.*}}absent_reexportPreexported_work
  ! ABSENT5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(barrier),absent(parallel),absent(target)"]]
  ! ABSENT60-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(parallel),absent(target)"]]
  subroutine reexported_work()
  end subroutine reexported_work
end module absent_reexport

! ABSENT-LABEL: func.func {{.*}}uses_absent_only
! ABSENT5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(barrier),absent(critical),absent(parallel),absent(target)"]]
! ABSENT60-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(critical)"]]
subroutine uses_absent_only()
  use absent_imports, only:
  use absent_reexport, only:
  !$omp assumes absent(critical)
end subroutine uses_absent_only

submodule (use_parent) absent_use_child
  use absent_reexport, only:
contains
  ! ABSENT-LABEL: func.func {{.*}}use_parentPabsent_imported_work
  ! ABSENT5X-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "absent(barrier),absent(parallel),absent(target)"]]
  ! ABSENT60-NOT: llvm.passthrough
  module procedure absent_imported_work
  end procedure absent_imported_work
end submodule absent_use_child

!--- conditional.f90
! CONDITIONAL-LABEL: func.func {{.*}}assume_no_openmp_conditional(
! CONDITIONAL-NOT: llvm.passthrough
subroutine assume_no_openmp_conditional(callback, value)
  integer :: value
  interface
    subroutine callback(value)
      integer :: value
    end subroutine callback
  end interface
  ! CONDITIONAL: fir.call {{.*}}external_helper
  ! CONDITIONAL-NOT: default_func_attrs
  call external_helper(value)
  !$omp assume holds(value > 0) no_openmp(.true.)
  block
    ! CONDITIONAL: llvm.intr.assume
    ! CONDITIONAL: fir.call {{.*}}external_helper
    ! CONDITIONAL-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
    call external_helper(value)
    !$omp assume no_openmp(.false.)
    block
      ! CONDITIONAL: fir.call %{{[^ (]+}}
      ! CONDITIONAL-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
      call callback(value)
    end block
  end block
  !$omp assume no_openmp(.false.) holds(value > 0)
  block
    ! CONDITIONAL: llvm.intr.assume
    ! CONDITIONAL: fir.call {{.*}}external_helper
    ! CONDITIONAL-NOT: default_func_attrs
    call external_helper(value)
    !$omp assume no_openmp(.not. .false._1)
    block
      ! CONDITIONAL: fir.call %{{[^ (]+}}
      ! CONDITIONAL-SAME: default_func_attrs = {llvm.assume = "omp_no_openmp"}
      call callback(value)
    end block
    ! CONDITIONAL: fir.call {{.*}}external_helper
    ! CONDITIONAL-NOT: default_func_attrs
    call external_helper(value)
  end block
  ! CONDITIONAL: fir.call {{.*}}external_helper
  ! CONDITIONAL-NOT: default_func_attrs
  ! CONDITIONAL: return
  call external_helper(value)
end subroutine assume_no_openmp_conditional

! CONDITIONAL-LABEL: func.func {{.*}}conditional_literal_true
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine conditional_literal_true()
  !$omp assumes no_parallelism(.true.)
  ! CONDITIONAL: omp.barrier
  !$omp barrier
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_literal_false
! CONDITIONAL-NOT: "llvm.assume"
subroutine conditional_literal_false()
  !$omp assumes no_parallelism(.false.)
  ! CONDITIONAL: omp.parallel
  !$omp parallel
  ! CONDITIONAL: omp.barrier
  !$omp barrier
  !$omp end parallel
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_folded
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine conditional_folded()
  !$omp assumes no_parallelism(enabled .and. .not. disabled)
  logical(kind=1), parameter :: enabled = .true., disabled = .false.
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_mixed_false
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp"]]
subroutine conditional_mixed_false()
  !$omp assumes no_openmp no_parallelism(.false.)
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_mixed_true
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_openmp,omp_no_parallelism"]]
subroutine conditional_mixed_true()
  !$omp assumes no_parallelism(.true.) no_openmp
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_true_then_false
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine conditional_true_then_false()
  !$omp assumes no_parallelism(.true.)
  !$omp assumes no_parallelism(.false.)
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_false_then_true
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine conditional_false_then_true()
  !$omp assumes no_parallelism(.false.)
  !$omp assumes no_parallelism(.true.)
end subroutine

! CONDITIONAL-LABEL: func.func {{.*}}conditional_default_then_false
! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
subroutine conditional_default_then_false()
  !$omp assumes no_parallelism
  !$omp assumes no_parallelism(.false.)
end subroutine

module conditional_true
  logical :: enabled
  !$omp assumes no_parallelism(enabled)
  interface
    subroutine interface_condition()
      !$omp assumes no_parallelism(.false.)
    end subroutine
  end interface
  parameter (enabled = .true.)
contains
  ! CONDITIONAL-LABEL: func.func {{.*}}conditional_truePwork
  ! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
  subroutine work()
    !$omp assumes no_parallelism(.false.)
  end subroutine
end module

! TRUE-MODFILE: module conditional_true
! TRUE-MODFILE-NOT: !$omp assumes

module conditional_false
  !$omp assumes no_parallelism(enabled)
  logical, parameter :: enabled = .false.
contains
  ! CONDITIONAL-LABEL: func.func {{.*}}conditional_falsePwork
  ! CONDITIONAL-NOT: "llvm.assume"
  ! CONDITIONAL: return
  subroutine work()
  end subroutine
end module

! FALSE-MODFILE: module conditional_false
! FALSE-MODFILE-NOT: !$omp assumes
! FALSE-MODFILE: end

module conditional_host_shadowing
  logical, parameter :: enabled = .true.
contains
  ! CONDITIONAL-LABEL: func.func {{.*}}conditional_host_shadowingPlocal_condition
  ! CONDITIONAL-NOT: "llvm.assume"
  ! CONDITIONAL: return
  subroutine local_condition()
    !$omp assumes no_parallelism(enabled)
    logical, parameter :: enabled = .false.
  end subroutine

  ! CONDITIONAL-LABEL: func.func {{.*}}conditional_host_shadowingPhost_condition
  ! CONDITIONAL-SAME: llvm.passthrough = {{\[\[}}"llvm.assume", "omp_no_parallelism"]]
  subroutine host_condition()
    !$omp assumes no_parallelism(enabled)
  end subroutine
end module

!--- abi-calls.f90
! ABI-LABEL: define void @assume_no_openmp_abi_(
subroutine assume_no_openmp_abi(text, array, z, record)
  implicit none
  character(*) :: text
  real :: array(4)
  complex :: z
  type record_type
    integer :: value
  end type
  type(record_type) :: record
  complex, external :: complex_result
  interface
    subroutine takes_char(text)
      character(*) :: text
    end subroutine
    function array_result(extent) result(values)
      integer :: extent
      real :: values(extent)
    end function
    function derived_result() result(value)
      import :: record_type
      type(record_type) :: value
    end function
  end interface
  !$omp assume no_openmp
  ! ABI: call {{.*}}@takes_char_(
  ! ABI-SAME: ) #[[NO_OPENMP:[0-9]+]]
  call takes_char(text)
  ! ABI: call {{.*}}@array_result_(
  ! ABI-SAME: ) #[[NO_OPENMP]]
  array = array_result(4)
  ! ABI: call {{.*}}@complex_result_(
  ! ABI-SAME: ) #[[NO_OPENMP]]
  z = complex_result(z)
  ! ABI: call {{.*}}@derived_result_(
  ! ABI-SAME: ) #[[NO_OPENMP]]
  record = derived_result()
  !$omp end assume
end subroutine

! ABI: attributes #[[NO_OPENMP]] = { {{.*}}"llvm.assume"="omp_no_openmp"
