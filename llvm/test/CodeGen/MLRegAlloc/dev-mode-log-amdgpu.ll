; REQUIRES: have_tflite
; REQUIRES: x86_64-linux
; REQUIRES: amdgpu-registered-target
;
; AMDGPU runs the register allocator more than once per function. Check that
; each function gets a single context record.
;
; RUN: llc -o /dev/null -mtriple=amdgpu9.0a-amd-amdhsa \
; RUN:   -regalloc-enable-advisor=development -mlregalloc-num-allocatable-regs=256 \
; RUN:   -regalloc-training-log=%t1 < %s
; RUN: FileCheck --input-file %t1 %s --check-prefix=EVICT --match-full-lines \
; RUN:   --implicit-check-not='{{^[{]"(context|observation|outcome)"}}'

; RUN: llc -o /dev/null -mtriple=amdgpu9.0a-amd-amdhsa \
; RUN:   -regalloc-enable-priority-advisor=development \
; RUN:   -regalloc-priority-training-log=%t2 < %s
; RUN: FileCheck --input-file %t2 %s --check-prefix=PRIO --match-full-lines \
; RUN:   --implicit-check-not='{{^[{]"(context|observation|outcome)"}}'

; EVICT: {"context":"{__unnamed_0}"}
; PRIO: {"context":"{__unnamed_0}"}
; PRIO: {"observation":0}
; PRIO: {"outcome":0}
; PRIO: {"observation":1}
; PRIO: {"outcome":1}
; PRIO: {"observation":2}
; PRIO: {"outcome":2}
; PRIO: {"observation":3}
; PRIO: {"outcome":3}
define amdgpu_kernel void @0(ptr addrspace(1) %p) {
  %v = load volatile i32, ptr addrspace(1) %p
  store volatile i32 %v, ptr addrspace(1) %p
  ret void
}

; EVICT: {"context":"{__unnamed_1}"}
; PRIO: {"context":"{__unnamed_1}"}
; PRIO: {"observation":0}
; PRIO: {"outcome":0}
; PRIO: {"observation":1}
; PRIO: {"outcome":1}
; PRIO: {"observation":2}
; PRIO: {"outcome":2}
; PRIO: {"observation":3}
; PRIO: {"outcome":3}
define amdgpu_kernel void @1(ptr addrspace(1) %p) {
  %v = load volatile i32, ptr addrspace(1) %p
  store volatile i32 %v, ptr addrspace(1) %p
  ret void
}

; EVICT: {"context":"f"}
; PRIO: {"context":"f"}
; PRIO: {"observation":0}
; PRIO: {"outcome":0}
; PRIO: {"observation":1}
; PRIO: {"outcome":1}
; PRIO: {"observation":2}
; PRIO: {"outcome":2}
; PRIO: {"observation":3}
; PRIO: {"outcome":3}
define amdgpu_kernel void @f(ptr addrspace(1) %p) {
  %v = load volatile i32, ptr addrspace(1) %p
  store volatile i32 %v, ptr addrspace(1) %p
  ret void
}
