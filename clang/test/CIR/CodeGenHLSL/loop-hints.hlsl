// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s
// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=IR
// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=IR

void use(int);

[numthreads(1, 1, 1)] void main() {
  int n = 4;
  [unroll] for (int i = 0; i < n; ++i) use(i);
  [unroll(4)] for (int i = 0; i < n; ++i) use(i);
  [loop] for (int i = 0; i < n; ++i) use(i);
}

// CHECK-LABEL: cir.func {{.*}} @_Z4mainv
// CHECK: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = enable>
// CHECK: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll_count = 4>
// CHECK: } loop_id distinct{{\[[0-9]+\]}}<> loop_hints < must_progress unroll = disable>

// IR-LABEL: define {{.*}} @_Z4mainv
// IR: br {{.*}}!llvm.loop ![[L1:[0-9]+]]
// IR: br {{.*}}!llvm.loop ![[L2:[0-9]+]]
// IR: br {{.*}}!llvm.loop ![[L3:[0-9]+]]
// IR: ![[L1]] = distinct !{![[L1]], ![[MUSTPROGRESS:[0-9]+]], ![[UNROLL_ENABLE:[0-9]+]]}
// IR: ![[MUSTPROGRESS]] = !{!"llvm.loop.mustprogress"}
// IR: ![[UNROLL_ENABLE]] = !{!"llvm.loop.unroll.enable"}
// IR: ![[L2]] = distinct !{![[L2]], ![[MUSTPROGRESS]], ![[UNROLL_COUNT_4:[0-9]+]]}
// IR: ![[UNROLL_COUNT_4]] = !{!"llvm.loop.unroll.count", i32 4}
// IR: ![[L3]] = distinct !{![[L3]], ![[MUSTPROGRESS]], ![[UNROLL_DISABLE:[0-9]+]]}
// IR: ![[UNROLL_DISABLE]] = !{!"llvm.loop.unroll.disable"}
