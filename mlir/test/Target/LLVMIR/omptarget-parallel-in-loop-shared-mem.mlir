// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// Check that for a device generic-mode `omp.parallel` nested in a loop, the
// captured-arguments aggregate is allocated once in the function entry block and
// freed once at the function exit, i.e. both outside the loop. Previously the
// free was emitted at the parallel region exit inside the loop body, so a
// single allocation was freed on every iteration, corrupting the device
// shared-memory stack.

module attributes {omp.is_gpu = true, omp.is_target_device = true} {
  llvm.func @parallel_in_loop(%arg0: !llvm.ptr) attributes {omp.declare_target = #omp.declaretarget<device_type = host, capture_clause = to>} {
    %0 = omp.map.info var_ptr(%arg0 : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("d") -> !llvm.ptr
    omp.target kernel_type(generic) map_entries(%0 -> %arg2 : !llvm.ptr) {
      %c0 = llvm.mlir.constant(0 : i32) : i32
      %c2 = llvm.mlir.constant(2 : i32) : i32
      %c1 = llvm.mlir.constant(1 : i32) : i32
      llvm.br ^bb1(%c0 : i32)
    ^bb1(%iv: i32):
      %cond = llvm.icmp "slt" %iv, %c2 : i32
      llvm.cond_br %cond, ^bb2, ^bb3
    ^bb2:
      omp.parallel {
        llvm.store %iv, %arg2 : i32, !llvm.ptr
        omp.terminator
      }
      %next = llvm.add %iv, %c1 : i32
      llvm.br ^bb1(%next : i32)
    ^bb3:
      omp.terminator
    }
    llvm.return
  }

  // Same loop-nested parallel, but inside `omp.teams`. The parallel is outlined
  // while the enclosing function is still the kernel, so its deallocation blocks
  // are the kernel's exit. The teams region is then outlined around it, moving
  // the allocation into the teams function; the pointer is returned to the
  // kernel as an output and freed there after the teams call. The alloc and
  // free therefore live in different functions but remain a single balanced
  // pair, outside the loop.
  llvm.func @teams_parallel_in_loop(%arg0: !llvm.ptr) attributes {omp.declare_target = #omp.declaretarget<device_type = host, capture_clause = to>} {
    %0 = omp.map.info var_ptr(%arg0 : !llvm.ptr, i32) map_clauses(from) capture(ByRef) name("d") -> !llvm.ptr
    omp.target kernel_type(generic) map_entries(%0 -> %arg2 : !llvm.ptr) {
      omp.teams {
        %c0 = llvm.mlir.constant(0 : i32) : i32
        %c2 = llvm.mlir.constant(2 : i32) : i32
        %c1 = llvm.mlir.constant(1 : i32) : i32
        llvm.br ^bb1(%c0 : i32)
      ^bb1(%iv: i32):
        %cond = llvm.icmp "slt" %iv, %c2 : i32
        llvm.cond_br %cond, ^bb2, ^bb3
      ^bb2:
        omp.parallel {
          llvm.store %iv, %arg2 : i32, !llvm.ptr
          omp.terminator
        }
        %next = llvm.add %iv, %c1 : i32
        llvm.br ^bb1(%next : i32)
      ^bb3:
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}

// CHECK-LABEL: define {{.*}} @__omp_offloading_{{[^@]*}}_parallel_in_loop_l
// The aggregate is allocated once in the function entry block, outside the loop.
// CHECK: user_code.entry:
// CHECK-NEXT: %[[STRUCTARG:.*]] = call align {{.*}} ptr @__kmpc_alloc_shared(i64 16)
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// The aggregate must not be freed anywhere in the loop, or the single
// allocation would be freed on every iteration.
// CHECK: [[LOOP_HEADER:omp.target[0-9]+]]:
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: icmp slt i32 {{.*}}, 2
// CHECK-NEXT: br i1 {{.*}}, label %[[LOOP_BODY:omp.target[0-9]+]], label %[[LOOP_EXIT:omp.target[0-9]+]]
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: [[LOOP_BODY]]:
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: call void @__kmpc_parallel_60({{.*}}, ptr %{{.*}}, i64 1, i32 0)
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: br label %[[LOOP_HEADER]]
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: [[LOOP_EXIT]]:
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: br label %omp.region.cont
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// The single matching free is at the function exit, after the loop.
// CHECK: target.exit:
// CHECK-NEXT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]], i64 16)
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: ret void
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[STRUCTARG]]
// CHECK: }

// Kernel for the teams case: the parallel's aggregate is not allocated here; it
// is freed here, via the pointer the teams function returns, after the teams
// call and outside any loop.
// CHECK-LABEL: define {{.*}} @__omp_offloading_{{.*}}teams_parallel_in_loop
// CHECK: user_code.entry:
// CHECK-NOT: @__kmpc_alloc_shared(i64 16)
// CHECK: call void @__omp_offloading_{{.*}}teams_parallel_in_loop{{.*}}..omp_par
// CHECK: %[[RELOAD:.*]] = load ptr, ptr %{{.*}}, align 8
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[RELOAD]]
// CHECK: teams.exit:
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[RELOAD]]
// CHECK: call void @__kmpc_free_shared(ptr %[[RELOAD]], i64 16)
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[RELOAD]]
// CHECK: ret void
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[RELOAD]]
// CHECK: }

// Teams function: the aggregate is allocated once in its entry block and is
// never freed here (not on the region-exit path inside the loop, nor at the
// function's return); the kernel owns the free.
// CHECK-LABEL: define internal void @__omp_offloading_{{.*}}teams_parallel_in_loop{{.*}}..omp_par{{[.0-9]*}}(ptr %gid.addr
// CHECK: %[[TSTRUCT:.*]] = call align {{.*}} ptr @__kmpc_alloc_shared(i64 16)
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[TSTRUCT]]
// CHECK: call void @__kmpc_parallel_60(
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[TSTRUCT]]
// CHECK: ret void
// CHECK-NOT: call void @__kmpc_free_shared(ptr %[[TSTRUCT]]
// CHECK: }
