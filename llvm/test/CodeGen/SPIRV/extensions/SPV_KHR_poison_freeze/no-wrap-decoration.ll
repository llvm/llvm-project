; RUN: split-file %s %t
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %t/nsw.ll -o - | FileCheck %s --check-prefixes=CHECK,NSW
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %t/nuw.ll -o - | FileCheck %s --check-prefixes=CHECK,NUW
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %t/nsw.ll -o - | FileCheck %s --check-prefix=NOPOISON
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %t/nuw.ll -o - | FileCheck %s --check-prefix=NOPOISON
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_poison_freeze %t/vulkan.ll -o - | FileCheck %s --check-prefix=NOPOISON
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %t/nsw.ll -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_poison_freeze %t/nuw.ll -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %t/nsw.ll -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %t/nuw.ll -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_poison_freeze %t/vulkan.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

;; NoSignedWrap and NoUnsignedWrap are only emitted with SPV_KHR_poison_freeze,
;; and each alone requires PoisonFreezeKHR. Vulkan does not allow the extension,
;; so the decorations are never emitted there.

; CHECK-DAG: OpCapability PoisonFreezeKHR
; CHECK-DAG: OpExtension "SPV_KHR_poison_freeze"
; CHECK-DAG: OpEntryPoint Kernel %[[#K:]] "k"
; CHECK-DAG: OpExecutionMode %[[#K]] ArithmeticPoisonKHR
; NSW-DAG: OpDecorate %[[#ADD:]] NoSignedWrap
; NUW-DAG: OpDecorate %[[#ADD:]] NoUnsignedWrap
; CHECK: %[[#ADD]] = OpIAdd

; NOPOISON-NOT: NoSignedWrap
; NOPOISON-NOT: NoUnsignedWrap
; NOPOISON-NOT: PoisonFreezeKHR
; NOPOISON-NOT: ArithmeticPoisonKHR

;--- nsw.ll
define spir_kernel void @k(ptr addrspace(1) %p, i32 %x) {
entry:
  %a = add nsw i32 %x, 1
  store i32 %a, ptr addrspace(1) %p
  ret void
}

;--- nuw.ll
define spir_kernel void @k(ptr addrspace(1) %p, i32 %x) {
entry:
  %a = add nuw i32 %x, 1
  store i32 %a, ptr addrspace(1) %p
  ret void
}

;--- vulkan.ll
@g = internal addrspace(10) global i32 0

define void @main() #0 {
entry:
  %x = load i32, ptr addrspace(10) @g
  %a = add nuw nsw i32 %x, 1
  store i32 %a, ptr addrspace(10) @g
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
