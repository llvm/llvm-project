; RUN: split-file %s %t
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -asm-verbose=0 < %t/comdat.ll | FileCheck --check-prefix=COMDAT %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -filetype=obj < %t/comdat.ll | llvm-objdump --triple=amdgpu11.00 -d - | FileCheck --check-prefix=COMDAT-OBJ %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -function-sections -asm-verbose=0 < %t/explicit-text.ll | FileCheck --check-prefix=EXPLICIT-TEXT %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -function-sections -asm-verbose=0 < %t/no-code-last.ll | FileCheck --check-prefix=NO-CODE-LAST %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -asm-verbose=0 < %t/no-code.ll | FileCheck --check-prefix=NO-CODE %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -function-sections -asm-verbose=0 < %t/no-code.ll | FileCheck --check-prefix=NO-CODE %s

; A COMDAT function gets its own section, which is the last code in the object.
; .text is padded too, since the linker may discard the COMDAT.
; COMDAT:      .size tkern, .Lfunc_end1-tkern
; COMDAT:      .text{{$}}
; COMDAT-NEXT: .p2alignl 7, 3214868480
; COMDAT-NEXT: .fill 96, 4, 3214868480
; COMDAT-NEXT: .section .text.tkern,"axG",@progbits,tkern,comdat
; COMDAT-NEXT: .p2alignl 7, 3214868480
; COMDAT-NEXT: .fill 96, 4, 3214868480

; COMDAT-OBJ-LABEL: Disassembly of section .text:
; COMDAT-OBJ:       s_endpgm
; COMDAT-OBJ-NEXT:  s_code_end
; COMDAT-OBJ-LABEL: Disassembly of section .text.tkern:
; COMDAT-OBJ:       s_endpgm
; COMDAT-OBJ-NEXT:  s_code_end

; .text is the first section in the object, so a function explicitly placed in
; .text does not end the code even if it is emitted last.
; EXPLICIT-TEXT:      .text{{$}}
; EXPLICIT-TEXT:      .size f2, .Lfunc_end1-f2
; EXPLICIT-TEXT-NOT:  .section
; EXPLICIT-TEXT:      .p2alignl 7, 3214868480
; EXPLICIT-TEXT-NEXT: .fill 96, 4, 3214868480
; EXPLICIT-TEXT-NEXT: .section .text.f1,"ax",@progbits
; EXPLICIT-TEXT-NEXT: .p2alignl 7, 3214868480
; EXPLICIT-TEXT-NEXT: .fill 96, 4, 3214868480

; The last function has no instructions, so the previous one is padded.
; NO-CODE-LAST:      .section .text.k,"ax",@progbits
; NO-CODE-LAST:      .size k, .Lfunc_end1-k
; NO-CODE-LAST-NOT:  .fill
; NO-CODE-LAST:      .section .text.f,"ax",@progbits
; NO-CODE-LAST-NEXT: .p2alignl 7, 3214868480
; NO-CODE-LAST-NEXT: .fill 96, 4, 3214868480
; NO-CODE-LAST-NOT:  .fill

; No padding if no function has instructions.
; NO-CODE-NOT: .fill

;--- comdat.ll
$tkern = comdat any

define amdgpu_kernel void @k1(ptr addrspace(1) %p) {
  store i32 1, ptr addrspace(1) %p
  ret void
}

define weak_odr amdgpu_kernel void @tkern(ptr addrspace(1) %p) comdat {
  store i32 2, ptr addrspace(1) %p
  ret void
}

;--- explicit-text.ll
define void @f1(ptr addrspace(1) %p) {
  store i32 1, ptr addrspace(1) %p
  ret void
}

define void @f2(ptr addrspace(1) %p) section ".text" {
  store i32 2, ptr addrspace(1) %p
  ret void
}

;--- no-code-last.ll
define void @f(ptr addrspace(1) %p) {
  store i32 1, ptr addrspace(1) %p
  ret void
}

define amdgpu_kernel void @k() {
  unreachable
}

;--- no-code.ll
define amdgpu_kernel void @k() {
  unreachable
}
