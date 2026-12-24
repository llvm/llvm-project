; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -verify-machineinstrs -filetype=null %s
; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -stop-after=si-lower-sgpr-spills -o - %s | FileCheck %s

; CHECK:      sgprForEXECCopy: ''
; CHECK:      bb.{{[0-9]+}}.then:
; CHECK-NEXT:   liveins: $sgpr13
; CHECK:        COPY $sgpr13

; %d is preloaded in s13, which is also reserved for the EXEC copy. Its use
; can sink into the successor while s13 is reserved. Once the reservation is
; dropped, s13 must still be live into that successor.
define amdgpu_kernel void @preloaded_input_used_in_successor(i64 inreg %a, i64 inreg %b, i32 inreg %c, i32 inreg %d) #0 {
entry:
  %stk = alloca i32, align 4, addrspace(5)
  %p = icmp eq i32 %c, 0
  br i1 %p, label %then, label %else

then:
  store volatile i32 %d, ptr addrspace(5) %stk, align 4
  ret void

else:
  call void asm sideeffect "s_nop 1", ""()
  ret void
}

attributes #0 = { "amdgpu-num-sgpr"="16" }
