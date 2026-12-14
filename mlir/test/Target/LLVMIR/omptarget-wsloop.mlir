// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// The aim of the test is to check the GPU LLVM IR codegen
// for nested omp do loop inside omp target region

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"dlti.alloca_memory_space", 5 : ui32>, !llvm.ptr<7> = dense<[160, 256, 256, 32]> : vector<4xi64>, !llvm.ptr<8> = dense<[128, 128, 128, 48]> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, !llvm.ptr<6> = dense<32> : vector<4xi64>, !llvm.ptr<5> = dense<32> : vector<4xi64>, !llvm.ptr<4> = dense<64> : vector<4xi64>, !llvm.ptr<3> = dense<32> : vector<4xi64>, !llvm.ptr<2> = dense<32> : vector<4xi64>, !llvm.ptr<1> = dense<64> : vector<4xi64>, "llvm.pointer_properties.7" = {unstable}, "llvm.pointer_properties.8" = {unstable}, "dlti.global_memory_space" = 1 : ui64, "dlti.stack_alignment" = 32 : i64, "dlti.legal_int_widths" = array<i32: 32, 64>, "llvm.vector_alignment.2048" = array<i64: 2048, 2048>, "llvm.vector_alignment.1024" = array<i64: 1024, 1024>, "llvm.vector_alignment.512" = array<i64: 512, 512>, "llvm.vector_alignment.256" = array<i64: 256, 256>, "llvm.vector_alignment.192" = array<i64: 256, 256>, "llvm.vector_alignment.96" = array<i64: 128, 128>, "llvm.vector_alignment.48" = array<i64: 64, 64>, "llvm.vector_alignment.32" = array<i64: 32, 32>, "llvm.vector_alignment.24" = array<i64: 32, 32>, "llvm.vector_alignment.16" = array<i64: 16, 16>>, llvm.target_triple = "amdgcn-amd-amdhsa", omp.is_gpu = true, omp.is_target_device = true } {
  llvm.func @target_wsloop(%arg0: !llvm.ptr ) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
      %loop_ub = llvm.mlir.constant(9 : i32) : i32
      %loop_lb = llvm.mlir.constant(0 : i32) : i32
      %loop_step = llvm.mlir.constant(1 : i32) : i32
      omp.wsloop {
        omp.loop_nest (%loop_cnt) : i32 = (%loop_lb) to (%loop_ub) inclusive step (%loop_step) {
          %gep = llvm.getelementptr %arg0[0, %loop_cnt] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.array<10 x i32>
          llvm.store %loop_cnt, %gep : i32, !llvm.ptr
          omp.yield
        }
      }
    llvm.return
  }

  llvm.func @target_empty_wsloop() attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
      %loop_ub = llvm.mlir.constant(9 : i32) : i32
      %loop_lb = llvm.mlir.constant(0 : i32) : i32
      %loop_step = llvm.mlir.constant(1 : i32) : i32
      omp.wsloop {
        omp.loop_nest (%loop_cnt) : i32 = (%loop_lb) to (%loop_ub) inclusive step (%loop_step) {
          omp.yield
        }
      }
    llvm.return
  }

  llvm.func @target_nowait_wsloop() attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
      %loop_ub = llvm.mlir.constant(9 : i32) : i32
      %loop_lb = llvm.mlir.constant(0 : i32) : i32
      %loop_step = llvm.mlir.constant(1 : i32) : i32
      omp.wsloop nowait {
        omp.loop_nest (%loop_cnt) : i32 = (%loop_lb) to (%loop_ub) inclusive step (%loop_step) {
          omp.yield
        }
      }
    llvm.return
  }

  llvm.func @target_zero_trip_wsloop() attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
      %loop_ub = llvm.mlir.constant(-1 : i32) : i32
      %loop_lb = llvm.mlir.constant(0 : i32) : i32
      %loop_step = llvm.mlir.constant(1 : i32) : i32
      omp.wsloop {
        omp.loop_nest (%loop_cnt) : i32 = (%loop_lb) to (%loop_ub) inclusive step (%loop_step) {
          omp.yield
        }
      }
    llvm.return
  }

  omp.private {type = linear} @lin.i32 : i32

  llvm.func @target_wsloop_linear(%arg0: !llvm.ptr) attributes {omp.declare_target = #omp.declaretarget<device_type = any, capture_clause = to>} {
      %loop_ub = llvm.mlir.constant(9 : i32) : i32
      %loop_lb = llvm.mlir.constant(0 : i32) : i32
      %loop_step = llvm.mlir.constant(1 : i32) : i32
      omp.wsloop linear(@lin.i32 %arg0 -> %arg1 : !llvm.ptr = %loop_step : i32) linear_var_types([i32]) {
        omp.loop_nest (%loop_cnt) : i32 = (%loop_lb) to (%loop_ub) inclusive step (%loop_step) {
          omp.yield
        }
      }
    llvm.return
  }
}

// CHECK-LABEL: define hidden void @target_wsloop(
// CHECK-SAME: ptr %[[ARG0:.*]])
// CHECK:   %[[STRUCTARG:.*]] = alloca { ptr }, align 8, addrspace(5)
// CHECK:   %[[STRUCTARG_ASCAST:.*]] = addrspacecast ptr addrspace(5) %[[STRUCTARG]] to ptr
// CHECK:   %[[GEP:.*]] = getelementptr { ptr }, ptr addrspace(5) %[[STRUCTARG]], i32 0, i32 0
// CHECK:   store ptr %[[ARG0]], ptr addrspace(5) %[[GEP]], align 8
// CHECK:   %[[NUM_THREADS:.*]] = call i32 @omp_get_num_threads()
// CHECK:   call void @__kmpc_for_static_loop_4u(ptr addrspacecast (ptr addrspace(1) @[[GLOB1:[0-9]+]] to ptr), ptr @[[LOOP_BODY_FN:.*]], ptr %[[STRUCTARG_ASCAST]], i32 10, i32 %[[NUM_THREADS]], i32 0, i8 0)
// CHECK-NEXT: br label %[[LOOP_EXIT:[^ ]+]]
// CHECK: [[LOOP_EXIT]]:
// CHECK:   call void @__kmpc_barrier(
// CHECK:   ret void

// CHECK: define internal void @[[LOOP_BODY_FN]](i32 %[[LOOP_CNT:.*]], ptr %[[LOOP_BODY_ARG:.*]])
// CHECK:   %[[GEP2:.*]] = getelementptr { ptr }, ptr %[[LOOP_BODY_ARG]], i32 0, i32 0
// CHECK:   %[[LOADGEP:.*]] = load ptr, ptr %[[GEP2]], align 8
// CHECK:   %[[GEP3:.*]] = getelementptr [4 x i8], ptr %[[LOADGEP]], i64 %[[TMP2:.*]]
// CHECK:   store i32 %[[VAL0:.*]], ptr %[[GEP3]], align 4
// CHECK:   ret void

// CHECK-LABEL: define hidden void @target_empty_wsloop()
// CHECK:   call void @__kmpc_for_static_loop_4u(ptr addrspacecast (ptr addrspace(1) @[[GLOB2:[0-9]+]] to ptr), ptr @[[LOOP_EMPTY_BODY_FN:.*]], ptr null, i32 10, i32 %[[NUM_THREADS:.*]], i32 0, i8 0)
// CHECK:   call void @__kmpc_barrier(
// CHECK:   ret void

// CHECK: define internal void @[[LOOP_EMPTY_BODY_FN]](i32 %[[LOOP_CNT:.*]])
// CHECK-NOT: @__kmpc{{.*}}barrier
// CHECK:   ret void

// A nowait loop must not synchronize in either the caller or outlined body.
// CHECK-LABEL: define hidden void @target_nowait_wsloop()
// CHECK-NOT: @__kmpc{{.*}}barrier
// CHECK:   call void @__kmpc_for_static_loop_4u({{.*}}, ptr @[[NOWAIT_BODY:[^,]+]], ptr null, i32 10,
// CHECK-NOT: @__kmpc{{.*}}barrier
// CHECK:   ret void
// CHECK: define internal void @[[NOWAIT_BODY]](
// CHECK-NOT: @__kmpc{{.*}}barrier
// CHECK:   ret void

// All threads must reach the implicit barrier even when no iterations execute.
// CHECK-LABEL: define hidden void @target_zero_trip_wsloop()
// CHECK:   call void @__kmpc_for_static_loop_4u({{.*}}, ptr @[[ZERO_TRIP_BODY:[^,]+]], ptr null, i32 0,
// CHECK-NEXT: br label %[[ZERO_TRIP_EXIT:[^ ]+]]
// CHECK: [[ZERO_TRIP_EXIT]]:
// CHECK:   call void @__kmpc_barrier(
// CHECK:   ret void
// CHECK: define internal void @[[ZERO_TRIP_BODY]](
// CHECK-NOT: @__kmpc{{.*}}barrier
// CHECK:   ret void

// CHECK: define hidden void @target_wsloop_linear(ptr %{{.*}})
// CHECK:   store i32 0, ptr{{.*}} %p.lastiter
// CHECK:   call void @__kmpc_for_static_loop_4u
// CHECK:   call void @__kmpc_barrier(

// CHECK: define internal void @target_wsloop_linear
// CHECK:   %omp.is_last_iter  = icmp eq
// CHECK:   store{{.*}}_p.lastiter
