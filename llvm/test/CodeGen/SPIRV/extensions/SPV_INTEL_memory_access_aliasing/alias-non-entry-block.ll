; Check that the aliasing instructions dominate their uses when memory
; operations or calls in different blocks share them.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -verify-machineinstrs --spirv-ext=+SPV_INTEL_memory_access_aliasing %s -o - | FileCheck %s --implicit-check-not=OpAliasScopeListDeclINTEL
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_memory_access_aliasing %s -o - -filetype=obj | spirv-val %}

; CHECK: %[[#Domain1:]] = OpAliasDomainDeclINTEL
; CHECK: %[[#Domain2:]] = OpAliasDomainDeclINTEL
; CHECK: %[[#Scope1:]] = OpAliasScopeDeclINTEL %[[#Domain1]]
; CHECK: %[[#Scope2:]] = OpAliasScopeDeclINTEL %[[#Domain2]]
; CHECK: %[[#List1:]] = OpAliasScopeListDeclINTEL %[[#Scope1]]
; CHECK: %[[#List2:]] = OpAliasScopeListDeclINTEL %[[#Scope2]]
; CHECK: OpDecorateId %[[#Call:]] AliasScopeINTEL %[[#List2]]

; CHECK-LABEL: Begin function foo
; CHECK-DAG: OpStore %[[#]] %[[#]] Aligned|AliasScopeINTELMask 4 %[[#List1]]
; CHECK-DAG: %[[#]] = OpLoad %[[#]] %[[#]] Aligned|NoAliasINTELMask 4 %[[#List1]]

; CHECK-LABEL: Begin function bar
; CHECK-DAG: %[[#]] = OpLoad %[[#]] %[[#]] Aligned|NoAliasINTELMask 4 %[[#List2]]
; CHECK-DAG: %[[#Call]] = OpFunctionCall

define spir_kernel void @foo(ptr addrspace(1) %p, ptr addrspace(1) %q, i1 %c) {
entry:
  br i1 %c, label %then, label %else

then:
  store i32 0, ptr addrspace(1) %p, align 4, !alias.scope !0
  br label %exit

else:
  %v = load i32, ptr addrspace(1) %q, align 4, !noalias !0
  store i32 %v, ptr addrspace(1) %p, align 4
  br label %exit

exit:
  ret void
}

define spir_kernel void @bar(ptr addrspace(1) %p, ptr addrspace(1) %q, i1 %c) {
entry:
  br i1 %c, label %then, label %else

then:
  %r = call spir_func i32 @f(ptr addrspace(1) %p), !alias.scope !3
  br label %exit

else:
  %v = load i32, ptr addrspace(1) %q, align 4, !noalias !3
  store i32 %v, ptr addrspace(1) %p, align 4
  br label %exit

exit:
  ret void
}

declare spir_func i32 @f(ptr addrspace(1))

!0 = !{!1}
!1 = distinct !{!1, !2, !"scope"}
!2 = distinct !{!2, !"domain"}
!3 = !{!4}
!4 = distinct !{!4, !5, !"call scope"}
!5 = distinct !{!5, !"call domain"}
