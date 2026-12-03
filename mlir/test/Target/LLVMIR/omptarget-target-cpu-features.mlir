// Test that the target_features, target_cpu and personality llvm.func
// attributes are forwarded to outlined target region functions.

// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

module attributes {omp.is_target_device = false} {
  llvm.func @__gxx_personality_v0(...) -> i32

  llvm.func @omp_target_region() attributes {
    personality = @__gxx_personality_v0,
    target_cpu = "x86-64",
    target_features = #llvm.target_features<["+mmx", "+sse"]>
  } {
    omp.target kernel_type(generic) {
      omp.terminator
    }
    llvm.return
  }
}

// CHECK: define void @omp_target_region() #[[ATTRS:[0-9]+]]
// CHECK: define internal void @__omp_offloading_{{.*}}_omp_target_region_{{.*}}(ptr %{{.*}}) #[[ATTRS]] personality ptr @__gxx_personality_v0 {

// CHECK: attributes #[[ATTRS]] = {
// CHECK-SAME: "target-cpu"="x86-64"
// CHECK-SAME: "target-features"="+mmx,+sse"
