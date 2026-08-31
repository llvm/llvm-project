// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// CHECK: define void @main(i32 %[[NUM_TEAMS_ARG:.*]])
// CHECK: %[[KERNEL_ARGS:.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK: %[[NUM_TEAMS:.*]] = insertvalue [3 x i32] zeroinitializer, i32 %[[NUM_TEAMS_ARG]], 0

// CHECK: %[[NUM_TEAMS_KARG:.*]] = getelementptr inbounds nuw i8, ptr %[[KERNEL_ARGS]], i64 72
// CHECK: store [3 x i32] %[[NUM_TEAMS]], ptr %[[NUM_TEAMS_KARG]], align 4

// CHECK: %[[NUM_THREADS_ARG:.*]] = getelementptr inbounds nuw i8, ptr %[[KERNEL_ARGS]], i64 84
// CHECK: store [3 x i32] [i32 10, i32 0, i32 0], ptr %[[NUM_THREADS_ARG]], align 4

// CHECK: %{{.*}} = call i32 @__tgt_target_kernel(ptr {{.*}}, i64 -1, i32 %[[NUM_TEAMS_ARG]], i32 [[NUM_THREADS:10]], ptr @.[[OUTLINED_FN:.*]].region_id, ptr %[[KERNEL_ARGS]])
// CHECK: call void @[[OUTLINED_FN]](i32 %[[NUM_TEAMS_ARG]], ptr null)

// Multi-dim num_threads: each dimension is combined with the thread_limit entry
// of the same dimension. dim0 = min(20, 64) = 20. The target's thread_limit is
// 1-D, so its trailing dim is implicitly 1 and dim1 = min(1, %num_threads_y).
// CHECK: define void @main_multidim_num_threads(i32 %[[NTH_Y:.*]])
// CHECK: %[[KERNEL_ARGS2:.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK: %[[NTH_CMP:.*]] = icmp ult i32 %[[NTH_Y]], 1
// CHECK: %[[NTH_Y_MIN:.*]] = select i1 %[[NTH_CMP]], i32 %[[NTH_Y]], i32 1
// CHECK: %[[NTH_ARR:.*]] = insertvalue [3 x i32] [i32 20, i32 0, i32 0], i32 %[[NTH_Y_MIN]], 1
// CHECK: %[[NTH_GEP:.*]] = getelementptr inbounds nuw i8, ptr %[[KERNEL_ARGS2]], i64 84
// CHECK-NEXT: store [3 x i32] %[[NTH_ARR]], ptr %[[NTH_GEP]], align 4
// CHECK: call i32 @__tgt_target_kernel(ptr {{.*}}, i64 -1, i32 {{.*}}, i32 20, ptr @.{{.*}}.region_id, ptr %[[KERNEL_ARGS2]])

// Multi-dim thread_limit: first dim is constant (10), second dim is runtime variable.
// The NumThreads [3 x i32] array should have dim0=10, dim1=%thread_limit_y, dim2=0.
// CHECK: define void @main_multidim_thread_limit(i32 %[[TL_Y:.*]])
// CHECK: %[[KERNEL_ARGS2:.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK: %[[NT_ARR:.*]] = insertvalue [3 x i32] [i32 10, i32 0, i32 0], i32 %[[TL_Y]], 1
// CHECK: %[[NT_GEP:.*]] = getelementptr inbounds nuw i8, ptr %[[KERNEL_ARGS2]], i64 84
// CHECK-NEXT: store [3 x i32] %[[NT_ARR]], ptr %[[NT_GEP]], align 4
// CHECK: call i32 @__tgt_target_kernel(ptr {{.*}}, i64 -1, i32 -1, i32 10, ptr @.{{.*}}.region_id, ptr %[[KERNEL_ARGS2]])

// Mixed-rank thread_limit: target is 1-D (20), teams is 2-D (10, 5). The target's
// unspecified trailing dim is implicitly 1, so dim1 clamps to min(1, 5) = 1.
// CHECK: define void @main_mixed_rank_thread_limit()
// CHECK: %[[KERNEL_ARGS3:.*]] = alloca %struct.__tgt_kernel_arguments
// CHECK: %[[NT_GEP3:.*]] = getelementptr inbounds nuw i8, ptr %[[KERNEL_ARGS3]], i64 84
// CHECK-NEXT: store [3 x i32] [i32 10, i32 1, i32 0], ptr %[[NT_GEP3]], align 4
// CHECK: call i32 @__tgt_target_kernel(ptr {{.*}}, i64 -1, i32 -1, i32 10, ptr @.{{.*}}.region_id, ptr %[[KERNEL_ARGS3]])

// CHECK: define internal void @[[OUTLINED_FN]](i32 %[[NUM_TEAMS_OUTLINED:.*]], ptr %{{.*}})
// CHECK: call void @__kmpc_push_num_teams_51(ptr {{.*}}, i32 {{.*}}, i32 %[[NUM_TEAMS_OUTLINED]], i32 %[[NUM_TEAMS_OUTLINED]], i32 [[NUM_THREADS]])
module attributes {omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @main(%num_teams : i32) {
    %target_threads = llvm.mlir.constant(20 : i32) : i32
    %teams_threads = llvm.mlir.constant(10 : i32) : i32
    omp.target kernel_type(generic) thread_limit(%target_threads : i32)
               host_eval(%num_teams -> %arg_teams, %teams_threads -> %arg_teams_threads : i32, i32) {
      omp.teams num_teams(to %arg_teams : i32) thread_limit(%arg_teams_threads : i32) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }

  llvm.func @main_multidim_num_threads(%num_threads_y : i32) {
    %target_threads = llvm.mlir.constant(20 : i32) : i32
    %num_threads_x = llvm.mlir.constant(64 : i32) : i32
    %lb = llvm.mlir.constant(1 : i32) : i32
    %ub = llvm.mlir.constant(100 : i32) : i32
    %step = llvm.mlir.constant(1 : i32) : i32
    omp.target kernel_type(spmd) thread_limit(%target_threads : i32)
               host_eval(%lb -> %arg_lb, %ub -> %arg_ub, %step -> %arg_step,
                         %num_threads_x -> %arg_ntx, %num_threads_y -> %arg_nty : i32, i32, i32, i32, i32) {
      omp.teams {
        omp.parallel num_threads(%arg_ntx, %arg_nty : i32, i32) {
          omp.distribute {
            omp.wsloop {
              omp.loop_nest (%iv) : i32 = (%arg_lb) to (%arg_ub) inclusive step (%arg_step) {
                omp.yield
              }
            } {omp.composite}
          } {omp.composite}
          omp.terminator
        } {omp.composite}
        omp.terminator
      } {omp.combined}
      omp.terminator
    } {omp.combined}
    llvm.return
  }

  llvm.func @main_multidim_thread_limit(%thread_limit_y : i32) {
    %teams_threads_x = llvm.mlir.constant(10 : i32) : i32
    omp.target kernel_type(generic) host_eval(%teams_threads_x -> %arg_tlx, %thread_limit_y -> %arg_tly : i32, i32) {
      omp.teams thread_limit(%arg_tlx, %arg_tly : i32, i32) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }

  llvm.func @main_mixed_rank_thread_limit() {
    %target_threads = llvm.mlir.constant(20 : i32) : i32
    %teams_threads_x = llvm.mlir.constant(10 : i32) : i32
    %teams_threads_y = llvm.mlir.constant(5 : i32) : i32
    omp.target kernel_type(generic) thread_limit(%target_threads : i32)
               host_eval(%teams_threads_x -> %arg_tlx, %teams_threads_y -> %arg_tly : i32, i32) {
      omp.teams thread_limit(%arg_tlx, %arg_tly : i32, i32) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}
