; RUN: llc -mtriple=amdgpu9.50 -amdgpu-waitcnt-forcezero -filetype=obj -o %t.gfx950.o %s && llvm-objdump -dr --no-show-raw-insn %t.gfx950.o | FileCheck -check-prefix=GFX950 %s
; RUN: llc -mtriple=amdgpu12.00 -amdgpu-waitcnt-forcezero -filetype=obj -o %t.gfx1200.o %s && llvm-objdump -dr --no-show-raw-insn %t.gfx1200.o | FileCheck -check-prefix=GFX1200 %s
; RUN: llc -mtriple=amdgpu12.50 -amdgpu-waitcnt-forcezero -filetype=obj -o %t.gfx1250.o %s && llvm-objdump -dr --no-show-raw-insn %t.gfx1250.o | FileCheck -check-prefix=GFX1250 %s

; -amdgpu-waitcnt-forcezero inserts waits into the getpc bundle. Each
; relocation must still resolve to symbol - (getpc + 4), so its site is
; getpc + 4 + addend. The targets cover a GOTPCREL32 pair, one with the
; sign-extension fixup, and a 64-bit add.

@g = external addrspace(4) constant i32

; GFX950-LABEL: <f>:
; GFX950: s_getpc_b64 {{.*}}// [[#%.12X,PC:]]:
; GFX950: s_waitcnt
; GFX950: s_add_u32 {{.*}}lit(0x[[#%x,LO:]])
; GFX950-NEXT: [[#%.16x,PC+4+LO]]: R_AMDGPU_GOTPCREL32_LO g
; GFX950: s_waitcnt
; GFX950: s_addc_u32 {{.*}}lit(0x[[#%x,HI:]])
; GFX950-NEXT: [[#%.16x,PC+4+HI]]: R_AMDGPU_GOTPCREL32_HI g

; GFX1200-LABEL: <f>:
; GFX1200: s_getpc_b64 {{.*}}// [[#%.12X,PC:]]:
; GFX1200: s_wait_loadcnt_dscnt
; GFX1200: s_sext_i32_i16
; GFX1200: s_wait_loadcnt_dscnt
; GFX1200: s_add_co_u32 {{.*}}lit(0x[[#%x,LO:]])
; GFX1200-NEXT: [[#%.16x,PC+4+LO]]: R_AMDGPU_GOTPCREL32_LO g
; GFX1200: s_wait_loadcnt_dscnt
; GFX1200: s_add_co_ci_u32 {{.*}}0x[[#%x,HI:]]
; GFX1200-NEXT: [[#%.16x,PC+4+HI]]: R_AMDGPU_GOTPCREL32_HI g

; GFX1250-LABEL: <f>:
; GFX1250: s_get_pc_i64 {{.*}}// [[#%.12X,PC:]]:
; GFX1250: s_wait_loadcnt_dscnt
; GFX1250: s_add_nc_u64 {{.*}}lit64(0x[[#%x,ADDEND:]])
; GFX1250-NEXT: [[#%.16x,PC+4+ADDEND]]: R_AMDGPU_GOTPCREL g

define amdgpu_kernel void @f(ptr addrspace(1) %p) {
  store ptr addrspace(4) @g, ptr addrspace(1) %p
  ret void
}
