; RUN: llc -verify-machineinstrs -O2 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; MachineCSE hoists the `add` into the entry, but not past the OpSelectionMerge.

; CHECK:      OpFunction
; CHECK-NEXT: OpLabel
; CHECK-NOT:  OpLabel
; CHECK:      OpIAdd
; CHECK-NOT:  OpLabel
; CHECK:      OpSelectionMerge %[[#]] None
; CHECK-NEXT: OpBranchConditional

@gs = internal addrspace(3) global i32 poison, align 4

define void @main() #0 {
entry:
  %i = load volatile i32, ptr addrspace(3) @gs
  %c = icmp ne i32 %i, 1
  br i1 %c, label %first, label %middle

first:
  %a = add i32 %i, 4
  store volatile i32 %a, ptr addrspace(3) @gs
  br label %middle

middle:
  store volatile i32 %i, ptr addrspace(3) @gs
  br i1 %c, label %second, label %end

second:
  %b = add i32 %i, 4
  store volatile i32 %b, ptr addrspace(3) @gs
  br label %end

end:
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
