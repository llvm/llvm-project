; Check that a function internalized by OpenMPOpt gets its own GUID, so the
; module summary does not see two functions with the same GUID.

; RUN: opt -passes=openmp-opt -S < %s | FileCheck %s
; RUN: opt -passes=openmp-opt -module-summary -o /dev/null < %s

@g = global i32 0

; CHECK: call void @foo.internalized()
; CHECK: define private void @foo.internalized() {{.*}}!guid ![[COPY:[0-9]+]]
; CHECK: define void @foo() {{.*}}!guid ![[ORIG:[0-9]+]]
; CHECK: ![[COPY]] = !{i64 4369164555894784396}
; CHECK: ![[ORIG]] = !{i64 6699318081062747564}

define amdgpu_kernel void @kernel() "kernel" {
  call void @foo()
  ret void
}

define void @foo() noinline !guid !0 {
  store volatile i32 1, ptr @g
  ret void
}

!llvm.module.flags = !{!1, !2}

!0 = !{i64 6699318081062747564}
!1 = !{i32 7, !"openmp", i32 51}
!2 = !{i32 7, !"openmp-device", i32 51}
