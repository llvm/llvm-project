; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %s -o - | FileCheck %s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --check-prefix=NOPOISON
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %s -o - -filetype=obj | spirv-val %}

;; nsw/nuw overflow is poison in LLVM IR. Under NoSignedWrap/NoUnsignedWrap it is
;; poison only if ArithmeticPoisonKHR is declared, and undefined behavior
;; otherwise. So the decorations require PoisonFreezeKHR, which puts
;; ArithmeticPoisonKHR on every entry point, and are dropped when
;; SPV_KHR_poison_freeze is unavailable.

; CHECK-DAG: OpCapability PoisonFreezeKHR
; CHECK-DAG: OpExtension "SPV_KHR_poison_freeze"
; CHECK-DAG: OpEntryPoint Kernel %[[#K:]] "k"
; CHECK-DAG: OpExecutionMode %[[#K]] ArithmeticPoisonKHR
; CHECK-DAG: OpDecorate %[[#ADD:]] NoSignedWrap
; CHECK: %[[#ADD]] = OpIAdd

; NOPOISON-NOT: NoSignedWrap
; NOPOISON-NOT: PoisonFreezeKHR
; NOPOISON-NOT: ArithmeticPoisonKHR

define spir_kernel void @k(ptr addrspace(1) %p, i32 %x) {
entry:
  %a = add nsw i32 %x, 1
  store i32 %a, ptr addrspace(1) %p
  ret void
}
