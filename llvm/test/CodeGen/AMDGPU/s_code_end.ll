; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -asm-verbose=0 < %s | FileCheck -check-prefixes=GCN,GCN-ASM,GFX10END-ASM %s
; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu10.10 -d - | FileCheck --check-prefixes=GCN,GCN-OBJ,GFX10END-OBJ %s
; RUN: llc -mtriple=amdgpu10.10-amd-amdpal -asm-verbose=0 < %s | FileCheck -check-prefixes=GCN,GCN-ASM,GFX10END-ASM %s
; RUN: llc -mtriple=amdgpu10.10-mesa-mesa3d -asm-verbose=0 < %s | FileCheck -check-prefixes=GCN,GCN-ASM,GFX10NOEND %s
; RUN: llc -mtriple=amdgpu10.10 -filetype=obj < %s | llvm-objdump --triple=amdgpu10.10 -d - | FileCheck --check-prefixes=GCN,GCN-OBJ,GFX10NOEND,GFX10NOEND-OBJ %s

; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -asm-verbose=0 < %s | FileCheck -check-prefixes=GCN,GCN-ASM,GFX11END-ASM %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu11.00 -d - | FileCheck --check-prefixes=GCN,GCN-OBJ,GFX11END-OBJ %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -function-sections -asm-verbose=0 < %s | FileCheck -check-prefixes=FUNCSECT-ASM %s
; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa -function-sections -filetype=obj < %s | llvm-objdump --triple=amdgpu11.00 -d - | FileCheck --check-prefixes=FUNCSECT-OBJ %s

; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa -asm-verbose=0 < %s | FileCheck -check-prefixes=GCN,GCN-ASM,GFX90AEND-ASM %s
; RUN: llc -mtriple=amdgpu9.0a-amd-amdhsa -filetype=obj < %s | llvm-objdump --triple=amdgpu9.0a --disassemble - | FileCheck -check-prefixes=GCN,GCN-OBJ,GFX90AEND-OBJ %s

; GCN:            a_kernel1{{>?}}:
; GCN:                    s_endpgm
; GCN-ASM:        [[END_LABEL1:\.Lfunc_end.*]]:
; GCN-ASM-NEXT:           .size   a_kernel1, [[END_LABEL1]]-a_kernel1

; GCN-OBJ-NEXT:           s_nop 0

define amdgpu_kernel void @a_kernel1() #0 {
  ret void
}

; GCN:            a_kernel2{{>?}}:
; GCN:                    s_endpgm
; GCN-ASM:        [[END_LABEL2:\.Lfunc_end.*]]:
; GCN-ASM-NEXT:           .size   a_kernel2, [[END_LABEL2]]-a_kernel2

; GCN-OBJ:   {{^$}}

define amdgpu_kernel void @a_kernel2() #0 {
  ret void
}

; GCN-ASM:                .globl  a_function
; GCN-ASM-NEXT:           .p2align        {{[67]}}
; GCN-ASM-NEXT:           .type   a_function,@function

; GCN-NEXT:       a_function{{>?}}:
; GCN:                    s_setpc_b64
; GCN-ASM-NEXT:   [[END_LABEL3:\.Lfunc_end.*]]:
; GCN-ASM-NEXT:           .size   a_function, [[END_LABEL3]]-a_function
; GFX10END-ASM:           .p2alignl 6, 3214868480
; GFX11END-ASM:           .p2alignl 7, 3214868480
; GFX90AEND-ASM:          .p2alignl 6, 3212836864
; GFX10END-ASM-NEXT:      .fill 48, 4, 3214868480
; GFX11END-ASM-NEXT:      .fill 96, 4, 3214868480
; GFX90AEND-ASM-NEXT:     .fill 256, 4, 3212836864
; GFX10NOEND-NOT:         .fill
; GFX11NOEND-NOT:         .fill

; GFX10NOEND-OBJ-NOT:     s_code_end
; GFX10END-OBJ-NEXT:      s_code_end
; GFX11NOEND-OBJ-NOT:     s_code_end
; GFX11END-OBJ-NEXT:      s_code_end
; GFX90AEND-OBJ-NEXT:     s_nop 0

; GFX10END-OBJ:           s_code_end // {{[0-9A-F]+}}:
; GFX10END-OBJ-COUNT-47:  s_code_end
; GFX11END-OBJ:           s_code_end // {{[0-9A-F]+}}:
; GFX11END-OBJ-COUNT-47:  s_code_end
; GFX90AEND-OBJ:           s_nop 0 // {{[0-9A-F]+}}:
; GFX90AEND-OBJ-COUNT-255: s_nop 0

; FUNCSECT-ASM:           .section .text.a_function,"ax",@progbits
; FUNCSECT-ASM:           .size a_function, .Lfunc_end2-a_function
; FUNCSECT-ASM:           .p2alignl 7, 3214868480
; FUNCSECT-ASM-NEXT:      .fill 96, 4, 3214868480

; FUNCSECT-OBJ:           Disassembly of section .text.a_function:
; FUNCSECT-OBJ:           s_setpc_b64
; FUNCSECT-OBJ-NEXT:      s_code_end

define void @a_function() #0 {
  ret void
}

attributes #0 = { "amdgpu-flat-work-group-size"="1,512" }
