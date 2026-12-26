// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

// CHECK-LABEL: define void @target_teams_if_false()
// CHECK: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 1, i32 0,
module attributes {omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @target_teams_if_false() {
    %if_false = llvm.mlir.constant(false) : i1
    omp.target kernel_type(generic) host_eval(%if_false -> %arg_if : i1) {
      omp.teams if(%arg_if) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}

// -----

// CHECK-LABEL: define void @target_teams_if_dynamic
// CHECK-SAME: (i1 %[[COND:.*]])
// CHECK: %[[NUM_TEAMS:.*]] = select i1 %[[COND]], i32 0, i32 1
// CHECK: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 %[[NUM_TEAMS]], i32 0,
module attributes {omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @target_teams_if_dynamic(%cond : i1) {
    omp.target kernel_type(generic) host_eval(%cond -> %arg_if : i1) {
      omp.teams if(%arg_if) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}

// -----

// CHECK-LABEL: define void @target_teams_if_dynamic_num_teams
// CHECK-SAME: (i1 %[[COND:.*]], i32 %[[NT:.*]])
// CHECK: %[[NUM_TEAMS:.*]] = select i1 %[[COND]], i32 %[[NT]], i32 1
// CHECK: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 %[[NUM_TEAMS]], i32 0,
module attributes {omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @target_teams_if_dynamic_num_teams(%cond : i1, %nt : i32) {
    omp.target kernel_type(generic) host_eval(%nt -> %arg_nt, %cond -> %arg_if : i32, i1) {
      omp.teams num_teams(to %arg_nt : i32) if(%arg_if) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}

// -----

// CHECK-LABEL: define void @target_teams_if_dynamic_min_max_teams
// CHECK-SAME: (i1 %[[COND:.*]])
// CHECK: %[[MAX_TEAMS:.*]] = select i1 %[[COND]], i32 8, i32 1
// CHECK: call i32 @__tgt_target_kernel(ptr @{{.*}}, i64 -1, i32 %[[MAX_TEAMS]], i32 0,
module attributes {omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @target_teams_if_dynamic_min_max_teams(%cond : i1) {
    %c4 = llvm.mlir.constant(4 : i32) : i32
    %c8 = llvm.mlir.constant(8 : i32) : i32
    omp.target kernel_type(generic) host_eval(%c4 -> %arg_min, %c8 -> %arg_max, %cond -> %arg_if : i32, i32, i1) {
      omp.teams num_teams(%arg_min : i32 to %arg_max : i32) if(%arg_if) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}

// -----

// CHECK-LABEL: define weak_odr protected amdgpu_kernel void @__omp_offloading_
// CHECK-NOT: __kmpc_push_num_teams_51
module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"dlti.alloca_memory_space", 5 : ui32>>, llvm.target_triple = "amdgcn-amd-amdhsa", omp.is_target_device = true, omp.is_gpu = true} {
  llvm.func @target_teams_if_device(%cond : i1) {
    omp.target kernel_type(generic) host_eval(%cond -> %arg_if : i1) {
      omp.teams if(%arg_if) {
        omp.terminator
      }
      omp.terminator
    }
    llvm.return
  }
}
