! Test that -fmemory-profile[=<dir>] enables the heap memory profiling
! instrumentation passes and that -fmemory-profile-use=<path> consumes a
! previously collected memory profile.

! RUN: rm -rf %t && split-file %s %t

! RUN: %flang_fc1 -emit-llvm -fdebug-pass-manager -o /dev/null %t/a.f90 2>&1 | FileCheck %s --check-prefix=PASS
! RUN: %flang_fc1 -emit-llvm -fdebug-pass-manager -fmemory-profile -o /dev/null %t/a.f90 2>&1 | FileCheck %s --check-prefix=MEMORY-PASS
! RUN: %flang_fc1 -emit-llvm -fdebug-pass-manager -fmemory-profile=/foo/bar -o /dev/null %t/a.f90 2>&1 | FileCheck %s --check-prefix=MEMORY-PASS

! RUN: %flang_fc1 -emit-llvm  -o - %t/a.f90 | FileCheck %s --check-prefix=NORMAL-IR
! RUN: %flang_fc1 -emit-llvm -fmemory-profile -o - %t/a.f90 | FileCheck %s --check-prefixes=IR,MEMORY-IR
! RUN: %flang_fc1 -emit-llvm -fmemory-profile=/foo/bar -o - %t/a.f90 | FileCheck %s --check-prefixes=IR,MEMORY-DIR

! RUN: llvm-profdata merge %t/a.yaml -o %t/a.memprofdata
! RUN: %flang_fc1 -O2 -emit-llvm -fdebug-pass-manager -fmemory-profile-use=%t/a.memprofdata -o /dev/null %t/a.f90 2>&1 | FileCheck %s --check-prefix=USE-PASS

! PASS-NOT: Running pass: MemProfilerPass on _QQmain
! PASS-NOT: Running pass: ModuleMemProfilerPass on [module]

! MEMORY-PASS: Running pass: MemProfilerPass on _QQmain
! MEMORY-PASS: Running pass: ModuleMemProfilerPass on [module]

! IR: $__memprof_profile_filename = comdat any
! IR: $__memprof_histogram = comdat any
! IR: $__memprof_default_options_str = comdat any
! IR: @__memprof_shadow_memory_dynamic_address = external dso_local global i64
! IR: @llvm.used = {{.*}}ptr @memprof.module_ctor
! IR: @llvm.global_ctors = {{.*}}ptr @memprof.module_ctor

! Profile filename global: bare basename for -fmemory-profile, directory
! joined with the basename for -fmemory-profile=<dir>.
! MEMORY-IR: @__memprof_profile_filename = constant [16 x i8] c"memprof.profraw\00"
! MEMORY-DIR: @__memprof_profile_filename = constant [25 x i8] c"/foo/bar/memprof.profraw\00"

! IR: @__memprof_histogram = constant i1 false, comdat
! IR: @llvm.compiler.used = {{.*}}ptr @__memprof_histogram
! IR: @__memprof_default_options_str = constant [1 x i8] zeroinitializer, comdat
! IR-LABEL: define void @_QQmain()
! IR: load i64, ptr @__memprof_shadow_memory_dynamic_address
! IR: and i64 %{{[0-9]+}}, -64
! IR: lshr i64 %{{[0-9]+}}, 3
! IR: call ptr @__memprof_memcpy(
! IR: define internal void @memprof.module_ctor()
! IR: call void @__memprof_init()

! MEMORY-IR: !{i32 1, !"MemProfProfileFilename", !"memprof.profraw"}
! MEMORY-DIR: !{i32 1, !"MemProfProfileFilename", !"/foo/bar/memprof.profraw"}

! NORMAL-IR-LABEL: define void @_QQmain()
! NORMAL-IR: call void @llvm.memcpy.p0.p0.i32
! NORMAL-IR-NOT: define internal void @memprof.module_ctor()
! NORMAL-IR-NOT: call void @__memprof_init()
! NORMAL-IR-NOT: !{i32 1, !"MemProfProfileFilename", !"memprof.profraw"}

! USE-PASS: Running pass: MemProfUsePass on [module]

!--- a.f90
program test_memory_profile
  integer, allocatable :: a(:)
  allocate(a(100))
  a(1) = 1
  deallocate(a)
end program test_memory_profile

!--- a.yaml
---
HeapProfileRecords:
  - GUID:            _QQmain
    AllocSites:
      - Callstack:
          - { Function: _QQmain, LineOffset: 1, Column: 10, IsInlineFrame: false }
        MemInfoBlock:
          AllocCount:      1
          TotalSize:       400
          TotalLifetime:   0
          TotalLifetimeAccessDensity: 0
...
