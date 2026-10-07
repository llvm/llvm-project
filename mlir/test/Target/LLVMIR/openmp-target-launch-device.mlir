// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// CHECK:      @[[EXEC_MODE1:.*]] = weak protected constant i8 1
// CHECK:      @llvm.compiler.used{{.*}} = appending global [1 x ptr] [ptr @[[EXEC_MODE1]]], section "llvm.metadata"
// CHECK:      @[[KERNEL1_ENV:.*_kernel_environment]] = weak_odr protected constant %struct.KernelEnvironmentTy {
// The first two kernels are generic, so their blocks carry one warp for the
// main thread on top of the thread_limit they ask for: 10 + 64 and 30 + 64.
// CHECK-SAME: %struct.ConfigurationEnvironmentTy { i8 1, i8 1, i8 [[EXEC_MODE1:1]], i32 [[MIN_THREADS1:1]], i32 [[MAX_THREADS1:74]], i32 [[MIN_TEAMS1:1]], i32 [[MAX_TEAMS1:-1]], i32 0 },
// CHECK-SAME: ptr @{{.*}}, ptr @{{.*}} }

// CHECK:      @[[EXEC_MODE2:.*]] = weak protected constant i8 1
// CHECK:      @llvm.compiler.used{{.*}} = appending global [1 x ptr] [ptr @[[EXEC_MODE2]]], section "llvm.metadata"
// CHECK:      @[[KERNEL2_ENV:.*_kernel_environment]] = weak_odr protected constant %struct.KernelEnvironmentTy {
// CHECK-SAME: %struct.ConfigurationEnvironmentTy { i8 1, i8 1, i8 [[EXEC_MODE2:1]], i32 [[MIN_THREADS2:1]], i32 [[MAX_THREADS2:94]], i32 [[MIN_TEAMS2:40]], i32 [[MAX_TEAMS2:40]], i32 0 },
// CHECK-SAME: ptr @{{.*}}, ptr @{{.*}} }

// Multi-dim num_threads: thread bounds are not derived for a multidimensional
// thread space, so MaxThreads stays 0 and no thread attributes are emitted.
// CHECK:      @[[EXEC_MODE3:.*]] = weak protected constant i8 1
// CHECK:      @llvm.compiler.used{{.*}} = appending global [1 x ptr] [ptr @[[EXEC_MODE3]]], section "llvm.metadata"
// CHECK:      @[[KERNEL3_ENV:.*_kernel_environment]] = weak_odr protected constant %struct.KernelEnvironmentTy {
// CHECK-SAME: %struct.ConfigurationEnvironmentTy { i8 1, i8 1, i8 [[EXEC_MODE3:1]], i32 1, i32 0, i32 1, i32 1, i32 0 },
// CHECK-SAME: ptr @{{.*}}, ptr @{{.*}} }

// Multi-dim thread_limit: thread bounds are not derived for a multidimensional
// thread space, so MaxThreads stays 0 and no thread attributes are emitted.
// CHECK:      @[[EXEC_MODE4:.*]] = weak protected constant i8 1
// CHECK:      @llvm.compiler.used{{.*}} = appending global [1 x ptr] [ptr @[[EXEC_MODE4]]], section "llvm.metadata"
// CHECK:      @[[KERNEL4_ENV:.*_kernel_environment]] = weak_odr protected constant %struct.KernelEnvironmentTy {
// CHECK-SAME: %struct.ConfigurationEnvironmentTy { i8 1, i8 1, i8 [[EXEC_MODE4:1]], i32 1, i32 0, i32 0, i32 0, i32 0 },
// CHECK-SAME: ptr @{{.*}}, ptr @{{.*}} }

// Non-constant thread_limit: no compile-time bound, so MaxThreads stays 0
// ("set but unknown") rather than being left at the specified-clause sentinel 1.
// CHECK:      @[[EXEC_MODE5:.*]] = weak protected constant i8 1
// CHECK:      @llvm.compiler.used{{.*}} = appending global [1 x ptr] [ptr @[[EXEC_MODE5]]], section "llvm.metadata"
// CHECK:      @[[KERNEL5_ENV:.*_kernel_environment]] = weak_odr protected constant %struct.KernelEnvironmentTy {
// CHECK-SAME: %struct.ConfigurationEnvironmentTy { i8 1, i8 1, i8 1, i32 1, i32 0, i32 0, i32 0, i32 0 },
// CHECK-SAME: ptr @{{.*}}, ptr @{{.*}} }

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"dlti.alloca_memory_space", 5 : ui32>>, llvm.target_triple = "amdgcn-amd-amdhsa", omp.is_target_device = true, omp.is_gpu = true} {
  llvm.func @main(%num_teams : !llvm.ptr) {
    // CHECK: define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(ptr %[[NUM_TEAMS_ARG:.*]], ptr %[[KERNEL_ARGS:.*]]) #[[ATTRS1:[0-9]+]]
    // CHECK: %{{.*}} = call i32 @__kmpc_target_init(ptr @[[KERNEL1_ENV]], ptr %[[KERNEL_ARGS]])
    %target_threads = llvm.mlir.constant(20 : i32) : i32
    %0 = omp.map.info var_ptr(%num_teams : !llvm.ptr, i32) map_clauses(to) capture(ByCopy) -> !llvm.ptr
    omp.target kernel_type(generic) thread_limit(%target_threads : i32) map_entries(%0 -> %arg_teams : !llvm.ptr) {
      %teams_threads = llvm.mlir.constant(10 : i32) : i32
      %num_teams1 = llvm.load %arg_teams : !llvm.ptr -> i32
      omp.teams num_teams(to %num_teams1 : i32) thread_limit(%teams_threads : i32) {
        omp.terminator
      }
      omp.terminator
    } {omp.combined}

    // CHECK: define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(ptr %[[KERNEL_ARGS:.*]]) #[[ATTRS2:[0-9]+]]
    // CHECK: %{{.*}} = call i32 @__kmpc_target_init(ptr @[[KERNEL2_ENV]], ptr %[[KERNEL_ARGS]])
    %target_threads2 = llvm.mlir.constant(30 : i32) : i32
    omp.target kernel_type(generic) thread_limit(%target_threads2 : i32) {
      %num_teams2 = llvm.mlir.constant(40 : i32) : i32
      omp.teams num_teams(to %num_teams2 : i32) {
        omp.terminator
      }
      omp.terminator
    } {omp.combined}

    // CHECK: define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(ptr %[[KERNEL_ARGS:.*]]) #[[ATTRS3:[0-9]+]]
    // CHECK: %{{.*}} = call i32 @__kmpc_target_init(ptr @[[KERNEL3_ENV]], ptr %[[KERNEL_ARGS]])
    omp.target kernel_type(generic) {
      %num_threads_x = llvm.mlir.constant(64 : i32) : i32
      %num_threads_y = llvm.mlir.constant(4 : i32) : i32
      omp.parallel num_threads(%num_threads_x, %num_threads_y : i32, i32) {
        omp.terminator
      }
      omp.terminator
    } {omp.combined}

    // CHECK: define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(ptr %[[KERNEL_ARGS:.*]]){{.*}}
    // CHECK: %{{.*}} = call i32 @__kmpc_target_init(ptr @[[KERNEL4_ENV]], ptr %[[KERNEL_ARGS]])
    %target_threads3 = llvm.mlir.constant(20 : i32) : i32
    omp.target kernel_type(generic) thread_limit(%target_threads3 : i32) {
      %teams_threads_x = llvm.mlir.constant(10 : i32) : i32
      %teams_threads_y = llvm.mlir.constant(5 : i32) : i32
      omp.teams thread_limit(%teams_threads_x, %teams_threads_y : i32, i32) {
        omp.terminator
      }
      omp.terminator
    } {omp.combined}

    // CHECK: define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_main_l{{[0-9]+}}(ptr %{{.*}}, ptr %[[KERNEL_ARGS5:.*]]){{.*}}
    // CHECK: %{{.*}} = call i32 @__kmpc_target_init(ptr @[[KERNEL5_ENV]], ptr %[[KERNEL_ARGS5]])
    %1 = omp.map.info var_ptr(%num_teams : !llvm.ptr, i32) map_clauses(to) capture(ByCopy) -> !llvm.ptr
    omp.target kernel_type(generic) map_entries(%1 -> %arg_limit : !llvm.ptr) {
      %runtime_threads = llvm.load %arg_limit : !llvm.ptr -> i32
      omp.teams thread_limit(%runtime_threads : i32) {
        omp.terminator
      }
      omp.terminator
    } {omp.combined}
    llvm.return
  }
}

// CHECK: attributes #[[ATTRS1]] = { "amdgpu-flat-work-group-size"="[[MIN_THREADS1]],[[MAX_THREADS1]]" "omp_target_thread_limit"="[[MAX_THREADS1]]" }
// CHECK: attributes #[[ATTRS2]] = { "amdgpu-flat-work-group-size"="[[MIN_THREADS2]],[[MAX_THREADS2]]" "amdgpu-max-num-workgroups"="[[MIN_TEAMS2]],1,1" "omp_target_num_teams"="[[MIN_TEAMS2]]" "omp_target_thread_limit"="[[MAX_THREADS2]]" }
// CHECK: attributes #[[ATTRS3]] = { "amdgpu-max-num-workgroups"="1,1,1" "omp_target_num_teams"="1" }
