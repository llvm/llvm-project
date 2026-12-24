// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// CHECK: @gid = external constant <3 x i64>, !spirv.Decorations ![[GID:[0-9]+]]
// CHECK: @mask = external global [1 x i32], !spirv.Decorations ![[MASK:[0-9]+]]
// CHECK: ![[GID]] = !{![[GID_BI:[0-9]+]]}
// CHECK: ![[GID_BI]] = !{i32 11, i32 28}
// CHECK: ![[MASK]] = !{![[MASK_BI:[0-9]+]]}
// CHECK: ![[MASK_BI]] = !{i32 11, i32 20}
llvm.mlir.global external constant @gid() {spirv.built_in = #spirv.built_in<GlobalInvocationId>} : vector<3xi64>
llvm.mlir.global external @mask() {spirv.built_in = #spirv.built_in<SampleMask>} : !llvm.array<1 x i32>
