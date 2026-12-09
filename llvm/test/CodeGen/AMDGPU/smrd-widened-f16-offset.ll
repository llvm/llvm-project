; RUN: llc -mtriple=amdgpu9.00 -global-isel=0 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu9.00 -global-isel=1 -global-isel-abort=1 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu10.30 -global-isel=0 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu10.30 -global-isel=1 -global-isel-abort=1 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu11.00 -global-isel=0 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu11.00 -global-isel=1 -global-isel-abort=1 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu12.00 -global-isel=0 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,WIDE
; RUN: llc -mtriple=amdgpu12.00 -global-isel=1 -global-isel-abort=1 -disable-separate-const-offset-from-gep=1 -verify-machineinstrs < %s | FileCheck %s --check-prefixes=CHECK,NATIVE

; Model the f16 CTS case from #216269. The complete address can be dword
; aligned even with a 22-byte stride and a 2-byte component displacement
; (for example, a dword-aligned base and index 1). The alignment on the load
; describes that complete address. When the load is widened to i32, the
; displacement must not remain a misaligned SMEM immediate.
;
; CHECK-LABEL: widen_f16_load_with_unaligned_imm_offset:
; CHECK: s_add{{.*}}
; WIDE: s_load_{{dword|b32}} s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], 0x0{{$}}
; NATIVE: s_load_u16 s{{[0-9]+}}, s[{{[0-9]+:[0-9]+}}], 0x2{{$}}
; CHECK: global_store_{{short|b16}}
define amdgpu_kernel void @widen_f16_load_with_unaligned_imm_offset(
    ptr addrspace(1) inreg %out, ptr addrspace(4) inreg %base,
    i32 inreg %index) {
  %dynamic.offset = mul i32 %index, 22
  %vector.base = getelementptr i8, ptr addrspace(4) %base, i32 %dynamic.offset
  %component.ptr = getelementptr i8, ptr addrspace(4) %vector.base, i32 2
  %value = load half, ptr addrspace(4) %component.ptr, align 4
  %bits = bitcast half %value to i16
  store i16 %bits, ptr addrspace(1) %out, align 2
  ret void
}
