// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s 2>&1 | FileCheck %s

// 'depend' on the standalone target data constructs makes them target tasks
// with those dependences: deferred with 'nowait', included otherwise.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @enter_depend_nowait(%x: !llvm.ptr, %d: !llvm.ptr) {
    %0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_enter_data depend(taskdependout -> %d : !llvm.ptr) map_entries(%0 : !llvm.ptr) nowait
    llvm.return
  }
}

// CHECK-LABEL: define void @enter_depend_nowait(
// CHECK:   %[[DEPS:.*]] = alloca [1 x %struct.kmp_dep_info]
// CHECK:   %[[TASK:.*]] = call ptr @__kmpc_omp_target_task_alloc(
// CHECK:   call i32 @__kmpc_omp_task_with_deps(ptr @{{.*}}, i32 %{{.*}}, ptr %[[TASK]], i32 1, ptr %[[DEPS]], i32 0, ptr null)
// CHECK: call void @__tgt_target_data_begin_nowait_mapper(

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @update_depend(%x: !llvm.ptr, %d: !llvm.ptr) {
    %0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_update depend(taskdependin -> %d : !llvm.ptr) map_entries(%0 : !llvm.ptr)
    llvm.return
  }
}

// CHECK-LABEL: define void @update_depend(
// CHECK:   %[[TASK:.*]] = call ptr @__kmpc_omp_task_alloc(
// CHECK:   call void @__kmpc_omp_wait_deps(ptr @{{.*}}, i32 %{{.*}}, i32 1, ptr %{{.*}}, i32 0, ptr null)
// CHECK:   call void @__kmpc_omp_task_begin_if0(ptr @{{.*}}, i32 %{{.*}}, ptr %[[TASK]])
// CHECK:   call void @__tgt_target_data_update_mapper(

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @exit_depend_nowait(%x: !llvm.ptr, %d: !llvm.ptr) {
    %0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_exit_data depend(taskdependinout -> %d : !llvm.ptr) map_entries(%0 : !llvm.ptr) nowait
    llvm.return
  }
}

// CHECK-LABEL: define void @exit_depend_nowait(
// CHECK:   call i32 @__kmpc_omp_task_with_deps(
// CHECK: call void @__tgt_target_data_end_nowait_mapper(

// -----

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @enter_iterated_depend(%x: !llvm.ptr) {
    %one = llvm.mlir.constant(1 : i64) : i64
    %it = omp.iterator(%i: i64) = (%one to %one step %one) {
      omp.yield(%x : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    %0 = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("x") -> !llvm.ptr
    omp.target_enter_data depend(taskdependin -> %it : !omp.iterated<!llvm.ptr>) map_entries(%0 : !llvm.ptr) nowait
    llvm.return
  }
}

// CHECK-LABEL: define void @enter_iterated_depend(
// CHECK:   call i32 @__kmpc_omp_task_with_deps(
// CHECK: call void @__tgt_target_data_begin_nowait_mapper(
