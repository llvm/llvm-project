; RUN: llc -mtriple=thumbv7-unknown-uefi -verify-machineinstrs -o - %s \
; RUN:   | FileCheck %s --check-prefixes=ASM,UEFI-SOFT
; RUN: llc -mtriple=thumbv7-unknown-uefi -mattr=+vfp3 -verify-machineinstrs -o - %s \
; RUN:   | FileCheck %s --check-prefixes=ASM,UEFI-SOFTABI
; RUN: llc -mtriple=thumbv7-pc-windows-msvc -verify-machineinstrs -o - %s \
; RUN:   | FileCheck %s --check-prefix=ASM
; RUN: llc -mtriple=thumbv7-unknown-uefi -filetype=obj -o - %s \
; RUN:   | llvm-readobj --file-headers --sections -r - | FileCheck %s --check-prefix=OBJ
; RUN: llc -mtriple=armeb-unknown-uefi -filetype=obj -o - %s \
; RUN:   | llvm-readobj --file-headers - | FileCheck %s --check-prefix=ELF-BE
; RUN: llc -mtriple=thumbv7-unknown-uefi-elf -filetype=obj -o - %s \
; RUN:   | llvm-readobj --file-headers - | FileCheck %s --check-prefix=ELF-LE

; Verify thumbv7-unknown-uefi uses Microsoft COFF MCAsmInfo (un-suffixed
; COMDAT sections, SEH directives), lowers non-leaf calls and global loads to
; PE/COFF ARMNT relocations, defaults to base AAPCS soft-float ABI without
; FP/SIMD instructions (UEFI 2.11 section 2.3.5) unless an FPU is explicitly
; requested, and leaves non-COFF UEFI triples (armeb / -elf) on ELF MCAsmInfo.

; ASM-LABEL: efi_entry:
; ASM: .seh_proc efi_entry
; ASM: .seh_stackalloc 64
; ASM: .seh_endprologue
; ASM: .seh_endproc

; ASM-LABEL: call_and_load:
; ASM: movw r0, :lower16:comdat_var
; ASM-NEXT: movt r0, :upper16:comdat_var
; ASM: ldr r0, [r0]
; ASM: bl ext_fn

; UEFI-SOFTABI-LABEL: add_f32:
; UEFI-SOFTABI: vmov s0, r1
; UEFI-SOFTABI: vmov s2, r0
; UEFI-SOFTABI: vadd.f32 s0, s2, s0
; UEFI-SOFTABI: vmov r0, s0

; UEFI-SOFT-LABEL: add_f32:
; UEFI-SOFT-NOT: vadd
; UEFI-SOFT-NOT: vmov
; UEFI-SOFT: bl __addsf3

; ASM: .section .data,"dw",discard,comdat_var

; OBJ: Machine: IMAGE_FILE_MACHINE_ARMNT
; OBJ: Name: .text
; OBJ: Name: .data
; OBJ: Name: .pdata
; OBJ: IMAGE_REL_ARM_MOV32T comdat_var
; OBJ: IMAGE_REL_ARM_BRANCH24T ext_fn

; ELF-BE: Format: elf32-bigarm
; ELF-LE: Format: elf32-littlearm

$comdat_var = comdat any
@comdat_var = dso_local global i32 42, comdat($comdat_var)

declare dso_local void @ext_fn(i32)

define dso_local void @efi_entry(i32 %x) uwtable {
entry:
  %buf = alloca [16 x i32], align 4
  store volatile i32 %x, ptr %buf, align 4
  ret void
}

define dso_local void @call_and_load() uwtable {
entry:
  %v = load i32, ptr @comdat_var, align 4
  call void @ext_fn(i32 %v)
  ret void
}

define dso_local float @add_f32(float %a, float %b) nounwind {
entry:
  %sum = fadd float %a, %b
  ret float %sum
}
