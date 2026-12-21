// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=60 -x c++ -std=c++11 -triple x86_64-unknown-unknown -emit-pch -o %t %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -std=c++11 -include-pch %t -verify %s -emit-llvm -o - | FileCheck %s
// RUN: %clang_cc1 -verify -fopenmp-simd -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefix=SIMD
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -fopenmp-targets=nvptx64-nvidia-cuda -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -x c++ -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -fopenmp-is-target-device -fopenmp-host-ir-file-path %t-host.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEV
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -x c++ -triple x86_64-unknown-unknown -fexceptions -fcxx-exceptions -emit-llvm %s -o - | FileCheck %s --check-prefix=EH
// expected-no-diagnostics

#ifndef HEADER
#define HEADER

// The body of a taskgraph construct is outlined and called in place, inside
// the implicit taskgroup.

// CHECK-LABEL: define {{.*}}i32 @_Z18implicit_taskgroupv(
// CHECK:         [[X:%.*]] = alloca i32, align 4
// CHECK-NEXT:    [[AGG_CAPTURED:%.*]] = alloca [[STRUCT_ANON:%.*]], align 8
// CHECK-NEXT:    [[GTID:%.*]] = call i32 @__kmpc_global_thread_num(ptr @[[LOC:[0-9]+]])
// CHECK:         [[X_REF:%.*]] = getelementptr inbounds {{.*}}ptr [[AGG_CAPTURED]],
// CHECK-NEXT:    store ptr [[X]], ptr [[X_REF]], align 8
// CHECK-NEXT:    call void @__kmpc_taskgroup(ptr @[[LOC]], i32 [[GTID]])
// CHECK-NEXT:    call void @[[OUTLINED1:taskgraph\.omp_outlined\.]](ptr [[AGG_CAPTURED]])
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @[[LOC]], i32 [[GTID]])
// CHECK:         ret i32

// SIMD-LABEL: define {{.*}}i32 @_Z18implicit_taskgroupv(
// SIMD-NOT:     taskgraph
// SIMD-NOT:     __kmpc
// SIMD:         ret i32
int implicit_taskgroup() {
  int x = 0;

#pragma omp taskgraph
  {
#pragma omp task shared(x)
    {
      x++;
    }
  }

  return x;
}

// CHECK:       define internal void @[[OUTLINED1]](
// CHECK:         call i32 @__kmpc_omp_task(

// The nogroup clause removes the taskgroup.

// CHECK-LABEL: define {{.*}}i32 @_Z7nogroupv(
// CHECK:         [[AGG_CAPTURED:%.*]] = alloca [[STRUCT_ANON:%.*]], align 8
// CHECK-NOT:     call void @__kmpc_taskgroup(
// CHECK:         call void @[[OUTLINED2:taskgraph\.omp_outlined\.[.0-9]*]](ptr [[AGG_CAPTURED]])
// CHECK-NOT:     call void @__kmpc_end_taskgroup(
// CHECK:         call i32 @__kmpc_omp_taskwait(
// CHECK:         ret i32
int nogroup() {
  int x = 0;

#pragma omp taskgraph nogroup
  {
#pragma omp task shared(x)
    {
      x++;
    }
  }

#pragma omp taskwait
  return x;
}

// CHECK:       define internal void @[[OUTLINED2]](
// CHECK:         call i32 @__kmpc_omp_task(

// A constant nogroup argument is folded: true removes the taskgroup and false
// keeps it.

// CHECK-LABEL: define {{.*}}i32 @_Z12nogroup_truev(
// CHECK-NOT:     call void @__kmpc_taskgroup(
// CHECK:         call void @taskgraph.omp_outlined.{{[.0-9]*}}(ptr
// CHECK-NOT:     call void @__kmpc_end_taskgroup(
// CHECK:         ret i32
int nogroup_true() {
  int x = 0;

#pragma omp taskgraph nogroup(true)
  {
#pragma omp task shared(x)
    x++;
  }

#pragma omp taskwait
  return x;
}

// CHECK-LABEL: define {{.*}}i32 @_Z13nogroup_falsev(
// CHECK-NOT:     br i1
// CHECK:         call void @__kmpc_taskgroup(
// CHECK-NEXT:    call void @taskgraph.omp_outlined.{{[.0-9]*}}(ptr
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK:         ret i32
int nogroup_false() {
  int x = 0;

#pragma omp taskgraph nogroup(false)
  {
#pragma omp task shared(x)
    x++;
  }

  return x;
}

// An argument that is not constant chooses at run time.

// CHECK-LABEL: define {{.*}}i32 @_Z15nogroup_runtimeb(
// CHECK:         br i1 {{%.*}}, label %[[THEN:.*]], label %[[ELSE:.*]]
// CHECK:       [[THEN]]:
// CHECK-NEXT:    call void @[[OUTLINED_RT:taskgraph\.omp_outlined\.[.0-9]*]](ptr
// CHECK-NEXT:    br label %[[END:.*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:    call void @__kmpc_taskgroup(
// CHECK-NEXT:    call void @[[OUTLINED_RT]](ptr
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(
// CHECK-NEXT:    br label %[[END]]
// CHECK:         ret i32
int nogroup_runtime(bool c) {
  int x = 0;

#pragma omp taskgraph nogroup(c)
  {
#pragma omp task shared(x)
    x++;
  }

#pragma omp taskwait
  return x;
}

// The if clause says whether the region is recorded and replayed.  Nothing is
// recorded yet, so the region is generated in the same way whatever the
// condition.

// CHECK-LABEL: define {{.*}}i32 @_Z9if_clausei(
// CHECK:         [[AGG_CAPTURED:%.*]] = alloca [[STRUCT_ANON:%.*]], align 8
// CHECK:         [[GTID:%.*]] = call i32 @__kmpc_global_thread_num(ptr @[[LOC:[0-9]+]])
// CHECK-NOT:     br i1
// CHECK:         call void @__kmpc_taskgroup(ptr @[[LOC]], i32 [[GTID]])
// CHECK-NEXT:    call void @[[OUTLINED3:taskgraph\.omp_outlined\.[.0-9]*]](ptr [[AGG_CAPTURED]])
// CHECK-NEXT:    call void @__kmpc_end_taskgroup(ptr @[[LOC]], i32 [[GTID]])
// CHECK-NOT:     br i1
// CHECK:         ret i32
int if_clause(int c) {
  int x = 0;

#pragma omp taskgraph if(c)
  {
#pragma omp task shared(x)
    {
      x++;
    }
  }

  return x;
}

// CHECK:       define internal void @[[OUTLINED3]](
// CHECK:         call i32 @__kmpc_omp_task(

// A taskgraph region in a target region is generated in the same way for the
// device.

// DEV-LABEL: define {{.*}}void @__omp_offloading_{{.*}}in_target{{.*}}(
// DEV:         [[GTID:%.*]] = call i32 @__kmpc_global_thread_num(ptr @[[LOC:[0-9]+]])
// DEV:         call void @__kmpc_taskgroup(ptr @[[LOC]], i32 [[GTID]])
// DEV-NEXT:    call void @[[OUTLINED_DEV:taskgraph\.omp_outlined\.[.0-9]*]](ptr {{%.*}})
// DEV-NEXT:    call void @__kmpc_end_taskgroup(ptr @[[LOC]], i32 [[GTID]])
// DEV:         call void @__kmpc_target_deinit()
void in_target(int x) {
#pragma omp target map(tofrom : x)
#pragma omp taskgraph
  {
#pragma omp task shared(x)
    x++;
  }
}

// DEV:       define internal void @[[OUTLINED_DEV]](
// DEV:         call i32 @__kmpc_omp_task(

// A local of the taskgraph region shared with a nested parallel region is
// globalized on the device.

// DEV-LABEL: define {{.*}}void @__omp_offloading_{{.*}}local_in_target{{.*}}(
// DEV:         call void @[[OUTLINED_LOCAL:taskgraph\.omp_outlined\.[.0-9]*]](ptr
// DEV:       define internal void @[[OUTLINED_LOCAL]](
// DEV:         [[Y:%.*]] = call align 8 ptr @__kmpc_alloc_shared(i64 4)
// DEV:         call void @__kmpc_free_shared(ptr [[Y]], i64 4)
void local_in_target() {
#pragma omp target
#pragma omp taskgraph
  {
    int y = 0;
#pragma omp task shared(y)
    {
#pragma omp parallel shared(y)
      {
#pragma omp atomic
        y++;
      }
    }
  }
}

// An exception cannot leave the region, so the outlined function does not
// unwind even if it calls a function that may throw.

// EH-LABEL: define {{.*}}void @_Z12calls_externv(
// EH:         call void @[[OUTLINED_EH:taskgraph\.omp_outlined\.[.0-9]*]](ptr
// EH:       define internal void @[[OUTLINED_EH]]({{.*}}) #[[EH_ATTR:[0-9]+]]
// EH:       attributes #[[EH_ATTR]] = { {{.*}}nounwind
void may_throw();

void calls_extern() {
#pragma omp taskgraph
  {
    may_throw();
  }
}

#endif
